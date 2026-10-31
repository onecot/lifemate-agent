#!/usr/bin/env python3
"""Download the real ASR / LLM checkpoints into ``tanlm/checkpoints/``.

Examples::

    cd tanlm
    python scripts/download_models.py --config configs/experiment_real.yaml
    python scripts/download_models.py --only asr
    python scripts/download_models.py --check          # verify without network
    python scripts/download_models.py --dry-run        # print target paths only

The script only needs ``huggingface_hub``; it does not import torch.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Sequence

sys.dont_write_bytecode = True

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import AppConfig, load_config  # noqa: E402
from src.utils.checkpoints import (  # noqa: E402
    CheckpointError,
    checkpoint_ready,
    default_checkpoint_dir,
    looks_like_repo_id,
    resolve_checkpoint,
)
from src.utils.paths import (  # noqa: E402
    CHECKPOINTS_DIR,
    configure_hf_environment,
    resolve_project_path,
)
from src.utils.progress import (  # noqa: E402
    format_duration,
    get_logger,
    log_block,
    log_summary,
    quiet_hf_progress,
)

# Redirected ``nohup`` logs must not fill up with ``\r`` download bars.
quiet_hf_progress()

ASR_REQUIRED = ("jit_script.pt", "bpe.model")
LLM_REQUIRED = ("config.json", "tokenizer_config.json")
LLM_REQUIRED_ANY = ("*.safetensors", "pytorch_model*.bin", "*.bin")


def _resolve_config(path: Path) -> Path:
    if path.is_absolute() or path.is_file():
        return path
    candidate = PROJECT_ROOT / path
    return candidate if candidate.is_file() else path


def _human_size(path: Path) -> str:
    if path.is_file():
        total = path.stat().st_size
    elif path.is_dir():
        total = sum(item.stat().st_size for item in path.rglob("*") if item.is_file())
    else:
        return "missing"
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if total < 1024 or unit == "TiB":
            return f"{total:.1f} {unit}"
        total /= 1024.0
    return f"{total:.1f} TiB"


def _target(model_path: str, repo_id: str, kind: str) -> Path:
    if model_path:
        resolved = resolve_project_path(model_path)
        if not resolved.exists() and looks_like_repo_id(model_path):
            return default_checkpoint_dir(kind, model_path)
        return resolved
    if repo_id:
        return default_checkpoint_dir(kind, repo_id)
    raise CheckpointError(f"No model_path or repo_id configured for {kind}")


def _process(
    label: str,
    repo_id: str,
    model_path: str,
    kind: str,
    required_files: Sequence[str],
    required_any: Sequence[str],
    *,
    revision: str | None,
    token: str | None,
    local_only: bool,
    dry_run: bool,
    hf_home: str,
) -> bool:
    target = _target(model_path, repo_id, kind)
    print(f"\n[{label}] repo_id={repo_id or '(none)'}")
    print(f"[{label}] target={target}")

    ready = checkpoint_ready(
        target, required_files=required_files, required_any=required_any
    )
    print(f"[{label}] local checkpoint ready={ready} size={_human_size(target)}")

    if dry_run:
        return ready
    if local_only:
        if not ready:
            print(
                f"[{label}] incomplete; run without --check/--local-only to download.",
                file=sys.stderr,
            )
        return ready

    path = resolve_checkpoint(
        model_path or None,
        target_dir=target,
        repo_id=repo_id,
        kind=kind,
        revision=revision or None,
        token=token,
        local_files_only=False,
        download=True,
        required_files=required_files,
        required_any=required_any,
        hf_home=hf_home,
    )
    print(f"[{label}] ready at {path} ({_human_size(path)})")
    return True


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download ZipFormer / Qwen checkpoints into tanlm/checkpoints",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "experiment_real.yaml",
        help="YAML configuration with model_path / repo_id",
    )
    parser.add_argument(
        "--only",
        choices=("all", "asr", "llm"),
        default="all",
        help="Download only one model family (default: all)",
    )
    parser.add_argument("--asr-repo", default=None, help="Override asr.repo_id")
    parser.add_argument("--asr-dir", default=None, help="Override asr.model_path")
    parser.add_argument("--llm-repo", default=None, help="Override llm.repo_id")
    parser.add_argument("--llm-dir", default=None, help="Override llm.model_path")
    parser.add_argument("--revision", default=None, help="Hub revision for both models")
    parser.add_argument("--token", default=None, help="Hub token (default: $HF_TOKEN)")
    parser.add_argument(
        "--hf-home",
        type=Path,
        default=None,
        help="Hugging Face cache root (default: runtime.hf_home)",
    )
    parser.add_argument(
        "--check",
        "--local-only",
        dest="local_only",
        action="store_true",
        help="Only verify local files; never contact the Hub",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print target paths and readiness without downloading",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:  # keep tail -f order sane when stdout is redirected
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):  # pragma: no cover
        pass
    config: AppConfig = load_config(_resolve_config(args.config))
    hf_home = configure_hf_environment(
        args.hf_home or config.runtime.hf_home,
        force=True,
    )

    logger = get_logger("download_models")
    started = time.perf_counter()
    log_block(
        logger,
        f"LifeMate model download | {time.strftime('%Y-%m-%d %H:%M:%S')}",
        [
            ("config", _resolve_config(args.config)),
            ("only", args.only),
            ("dry_run", args.dry_run),
            ("local_only", args.local_only),
            ("HF_HOME", hf_home),
            ("CHECKPOINTS_DIR", CHECKPOINTS_DIR),
        ],
    )

    results: dict[str, bool] = {}
    if args.only in {"all", "asr"}:
        results["asr"] = _process(
            "ASR",
            args.asr_repo if args.asr_repo is not None else config.asr.repo_id,
            args.asr_dir if args.asr_dir is not None else config.asr.model_path,
            "asr",
            ASR_REQUIRED,
            (),
            revision=args.revision or config.asr.revision,
            token=args.token,
            local_only=args.local_only,
            dry_run=args.dry_run,
            hf_home=str(hf_home),
        )
    if args.only in {"all", "llm"}:
        results["llm"] = _process(
            "LLM",
            args.llm_repo if args.llm_repo is not None else config.llm.repo_id,
            args.llm_dir if args.llm_dir is not None else config.llm.model_path,
            "llm",
            LLM_REQUIRED,
            LLM_REQUIRED_ANY,
            revision=args.revision or config.llm.revision,
            token=args.token,
            local_only=args.local_only,
            dry_run=args.dry_run,
            hf_home=str(hf_home),
        )

    elapsed = format_duration(time.perf_counter() - started)

    if args.dry_run:
        log_summary(
            logger,
            "Download plan (dry-run)",
            [("targets", ", ".join(results) or "none"), ("elapsed", elapsed)],
        )
        return 0

    failed = [name for name, ok in results.items() if not ok]
    log_summary(
        logger,
        "Download summary",
        [
            ("ready", ", ".join(name for name, ok in results.items() if ok) or "none"),
            ("failed", ", ".join(failed) or "none"),
            ("elapsed", elapsed),
        ],
    )
    if failed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
