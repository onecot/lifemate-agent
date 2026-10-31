#!/usr/bin/env python3
"""Merge a LifeMate Qwen3.5 LoRA adapter into a standalone checkpoint.

Output layout (default):

    tanlm/checkpoints/llm/qwen3.5_sft_v1/
      adapter_config.json          # LoRA metadata
      adapter_model.safetensors    # LoRA weights (from training)
      merged/                      # full Qwen3.5-4B for vLLM / transformers
        config.json
        model-*.safetensors
        tokenizer.json
        chat_template.jinja
        ...

``merged/`` can be passed directly as ``llm.model_path`` or to vLLM.  The
adapter is kept separately so the merge is reproducible.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.progress import (  # noqa: E402
    ProgressBar,
    disable_transformers_progress,
    format_duration,
    get_logger,
    gpu_status,
    log_block,
    log_summary,
    quiet_hf_progress,
)

_TANLM = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(_TANLM / ".cache" / "huggingface"))
os.environ.setdefault("HF_HUB_CACHE", str(Path(os.environ["HF_HOME"]) / "hub"))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def default_model_path() -> str:
    env = os.environ.get("TANLM_QWEN35_MODEL")
    if env and Path(env).exists():
        return env
    local = _TANLM / "checkpoints" / "llm" / "Qwen3.5-4B"
    if (local / "config.json").is_file():
        return str(local)
    shared = _TANLM.parent / "env" / "hf_cache" / "hub"
    matches = sorted(shared.glob("models--Qwen--Qwen3.5-4B/snapshots/*/config.json"))
    if matches:
        return str(matches[-1].parent)
    return "Qwen/Qwen3.5-4B"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=default_model_path(), help="Qwen3.5-4B base checkpoint")
    parser.add_argument(
        "--adapter",
        type=Path,
        default=_TANLM / "checkpoints" / "llm" / "qwen3.5_sft_v1",
        help="directory containing adapter_config.json + adapter_model.safetensors",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="merged output directory (default: <adapter>/merged)",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    parser.add_argument("--max-shard-size", default="5GB")
    parser.add_argument("--check", action="store_true", help="reload the merged config after saving")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate inputs and print the merge plan without loading weights",
    )
    return parser.parse_args()


def _parse_size(value: str) -> int:
    """Parse ``5GB`` / ``512MB`` / plain bytes into bytes."""

    text = str(value).strip().upper().replace(" ", "")
    units = {"KB": 1024, "MB": 1024**2, "GB": 1024**3, "TB": 1024**4}
    for suffix, factor in units.items():
        if text.endswith(suffix):
            return int(float(text[: -len(suffix)]) * factor)
    return int(text)


def _base_shard_count(base: str) -> int | None:
    """Number of safetensors/bin shards in a local base checkpoint."""

    path = Path(base)
    if not path.is_dir():
        return None
    for index_name in (
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    ):
        index = path / index_name
        if index.is_file():
            try:
                data = json.loads(index.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            weight_map = data.get("weight_map") or {}
            if isinstance(weight_map, dict) and weight_map:
                return len(set(weight_map.values()))
    shards = list(path.glob("*.safetensors")) or list(path.glob("pytorch_model*.bin"))
    if not shards and (path / "config.json").is_file():
        return None  # remote or unusual layout: unknown, show progress without ETA
    return max(len(shards), 1)


def _install_safetensors_progress(
    load_bar: ProgressBar,
    save_bar: ProgressBar,
) -> Any:
    """Count shard reads/writes through ``safetensors``.

    ``transformers`` binds ``safe_open`` / ``save_file`` at import time, so this
    must run *before* transformers (or peft) is imported.  Returns a callable
    that restores the originals.  Any failure is non-fatal: the stage logs then
    carry the progress information instead.
    """

    patched: list[tuple[Any, str, Any]] = []
    try:
        import safetensors
        import safetensors.torch as safe_torch

        original_open = getattr(safetensors, "safe_open", None)
        if callable(original_open):

            def tracked_open(*args: Any, **kwargs: Any) -> Any:
                result = original_open(*args, **kwargs)
                load_bar.update(1)
                return result

            safetensors.safe_open = tracked_open  # type: ignore[assignment]
            patched.append((safetensors, "safe_open", original_open))

        original_save = getattr(safe_torch, "save_file", None)
        if callable(original_save):

            def tracked_save(*args: Any, **kwargs: Any) -> Any:
                result = original_save(*args, **kwargs)
                save_bar.update(1)
                return result

            safe_torch.save_file = tracked_save  # type: ignore[assignment]
            patched.append((safe_torch, "save_file", original_save))
    except ImportError:  # pragma: no cover - safetensors is a hard requirement
        patched = []

    def restore() -> None:
        for module, name, original in patched:
            setattr(module, name, original)

    return restore


def main() -> int:
    args = parse_args()
    adapter = args.adapter.resolve()
    output = (args.output or (adapter / "merged")).resolve()
    if not (adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(f"adapter_config.json not found in {adapter}")
    if not (adapter / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"adapter_model.safetensors not found in {adapter}")

    dtype = getattr(torch, args.dtype)
    started = time.perf_counter()
    logger = get_logger("export_model")

    load_shards = _base_shard_count(args.base)
    shard_bytes = _parse_size(args.max_shard_size)
    log_block(
        logger,
        f"LifeMate Qwen3.5 export | {time.strftime('%Y-%m-%d %H:%M:%S')}",
        [
            ("base", args.base),
            ("adapter", adapter),
            ("output", output),
            ("device", gpu_status(args.device)),
            ("dtype", args.dtype),
            ("load shards", load_shards if load_shards is not None else "unknown"),
            ("max shard", args.max_shard_size),
        ],
    )

    if args.dry_run:
        logger.info("dry-run: inputs exist; weights not loaded")
        log_summary(
            logger,
            "Export plan",
            [
                ("adapter", adapter),
                ("output", output),
                ("base shards", load_shards if load_shards is not None else "unknown"),
                ("max shard size", args.max_shard_size),
            ],
        )
        return 0

    output.mkdir(parents=True, exist_ok=True)

    # Progress bars for the three long stages.
    load_bar = ProgressBar(
        total=load_shards,
        desc="load base shards",
        logger=logger,
        log_every=1,
        unit="shard",
    )
    merge_bar = ProgressBar(
        total=1, desc="merge LoRA", logger=logger, log_every=1, unit="stage"
    )
    save_bar = ProgressBar(
        total=None,
        desc="save merged shards",
        logger=logger,
        log_every=1,
        unit="shard",
    )

    # transformers binds safe_open/save_file at import time: patch first.
    quiet_hf_progress()
    restore = _install_safetensors_progress(load_bar, save_bar)
    try:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        disable_transformers_progress()

        tokenizer = AutoTokenizer.from_pretrained(
            str(adapter) if (adapter / "tokenizer_config.json").is_file() else args.base,
            trust_remote_code=True,
            local_files_only=True,
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        load_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "attn_implementation": "sdpa",
            "dtype": dtype,
        }
        if args.device.startswith("cuda") and torch.cuda.is_available():
            load_kwargs["device_map"] = {
                "": int(args.device.split(":")[-1]) if ":" in args.device else 0
            }
        else:
            load_kwargs["device_map"] = {"": "cpu"}

        logger.info(
            "loading base: %s (%s shard(s), device %s)",
            args.base,
            load_shards if load_shards is not None else "unknown",
            gpu_status(args.device),
        )
        stage_started = time.perf_counter()
        base = AutoModelForCausalLM.from_pretrained(args.base, **load_kwargs)
        load_bar.close()
        logger.info(
            "loaded base in %s", format_duration(time.perf_counter() - stage_started)
        )

        logger.info("merging LoRA adapter (r/alpha from adapter_config.json)")
        stage_started = time.perf_counter()
        model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False)
        model = model.merge_and_unload()
        model.eval()
        merge_bar.update(1)
        merge_bar.close()
        logger.info(
            "merged in %s", format_duration(time.perf_counter() - stage_started)
        )

        total_bytes = sum(
            parameter.numel() * parameter.element_size()
            for parameter in model.parameters()
        )
        estimated_shards = max(1, math.ceil(total_bytes / max(shard_bytes, 1)))
        save_bar.total = estimated_shards
        save_bar.desc = f"save merged shards (~{total_bytes / 2**30:.1f} GB)"
        logger.info(
            "saving merged model: ~%.1f GB in ~%d shard(s)",
            total_bytes / 2**30,
            estimated_shards,
        )

        output.mkdir(parents=True, exist_ok=True)
        stage_started = time.perf_counter()
        model.save_pretrained(
            output,
            safe_serialization=True,
            max_shard_size=args.max_shard_size,
        )
        save_bar.close()
        logger.info(
            "saved weights in %s", format_duration(time.perf_counter() - stage_started)
        )
        tokenizer.save_pretrained(output)
    finally:
        restore()
    for item in [output, *output.rglob("*")]:
        try:
            item.chmod(0o755 if item.is_dir() else 0o644)
        except OSError:
            pass

    # Keep the original adapter next to the merged checkpoint for reproducibility.
    report = {
        "base": args.base,
        "adapter": str(adapter),
        "output": str(output),
        "dtype": args.dtype,
        "elapsed_sec": round(time.perf_counter() - started, 1),
        "merged_shards": sorted(path.name for path in output.glob("*.safetensors")),
    }
    (output / "export_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    if args.check:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(
            output, trust_remote_code=True, local_files_only=True
        )
        logger.info("check: config %s loaded OK", config.model_type)

    elapsed = time.perf_counter() - started
    shards = sorted(path.name for path in output.glob("*.safetensors"))
    merged_gb = sum(path.stat().st_size for path in output.rglob("*") if path.is_file()) / 2**30
    log_summary(
        logger,
        "Export summary",
        [
            ("Base shards read", load_bar.count),
            ("Merged shards written", len(shards)),
            ("Merged size", f"{merged_gb:.2f} GB"),
            ("Total time", format_duration(elapsed)),
            ("Output", output),
            (
                "Next",
                "set llm.model_path to this directory "
                "(llm.options.merge_adapter=false)",
            ),
        ],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
