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
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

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
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    adapter = args.adapter.resolve()
    output = (args.output or (adapter / "merged")).resolve()
    if not (adapter / "adapter_config.json").is_file():
        raise FileNotFoundError(f"adapter_config.json not found in {adapter}")
    if not (adapter / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"adapter_model.safetensors not found in {adapter}")

    output.mkdir(parents=True, exist_ok=True)
    dtype = getattr(torch, args.dtype)
    started = time.perf_counter()

    print("=" * 78, flush=True)
    print("LifeMate Qwen3.5 export", flush=True)
    print(f"base    : {args.base}", flush=True)
    print(f"adapter : {adapter}", flush=True)
    print(f"output  : {output}", flush=True)
    print(f"device  : {args.device} | dtype {args.dtype}", flush=True)

    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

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

    base = AutoModelForCausalLM.from_pretrained(args.base, **load_kwargs)
    model = PeftModel.from_pretrained(base, str(adapter), is_trainable=False)
    print("merging LoRA into base weights...", flush=True)
    model = model.merge_and_unload()
    model.eval()

    output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(
        output,
        safe_serialization=True,
        max_shard_size=args.max_shard_size,
    )
    tokenizer.save_pretrained(output)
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

        config = AutoConfig.from_pretrained(output, trust_remote_code=True, local_files_only=True)
        print(f"check   : config {config.model_type} loaded OK", flush=True)

    print(f"done    : {output}", flush=True)
    print(
        f"next    : set llm.model_path to {output} and llm.options.merge_adapter=false "
        "(weights are already merged)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
