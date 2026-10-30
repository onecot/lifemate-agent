#!/usr/bin/env python3
"""LifeMate inference entry point.

The script follows the BTC template:

* read ``<split>/<split>.jsonl``;
* create **one** ``ToolEnv`` session per sample;
* run ASR -> agent -> tools;
* write ``{"id", "tool_calls", "state_hash"}`` to JSONL.

Examples::

    # No model required: DummyASR + DummyAgent, 3 samples.
    python infer.py --dry-run

    # Real models from configs/default.yaml.
    python infer.py --split public_test

    # Quick smoke test with the real plug-ins on 5 samples.
    python infer.py --limit 5 --output /tmp/submission.jsonl
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Sequence

# The dataset package lives outside tanlm/ and must stay read-only.  This flag
# prevents Python from creating __pycache__ directories next to zaic_tools.
sys.dont_write_bytecode = True

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"

# Allow `python /path/to/tanlm/infer.py` from any working directory.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import AppConfig, load_config  # noqa: E402
from src.factory import build_pipeline  # noqa: E402
from src.utils.io import read_json, read_jsonl, resolve_path, write_jsonl  # noqa: E402

__all__ = ["main", "parse_args"]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Run the LifeMate modular pipeline and write submission.jsonl",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="YAML configuration (default: configs/default.yaml)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use DummyASR + DummyAgent and a small sample limit; no model is loaded",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=None,
        help="Dataset split (default: runtime.split from the config)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process at most N samples; 0 selects none (default: all, or dry_run_limit)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output JSONL path (default: submission.jsonl, or outputs/submission_dry_run.jsonl)",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Directory containing <split>/ (default: runtime.dataset_root from the config)",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop on the first per-sample exception instead of writing a fallback line",
    )
    return parser.parse_args(argv)


def _resolve_config_path(path: Path) -> Path:
    """Resolve a relative config path from the current directory or tanlm/."""

    if path.is_absolute() or path.is_file():
        return path
    candidate = PROJECT_ROOT / path
    return candidate if candidate.is_file() else path


def _load_catalog(path: Path) -> dict[str, Any] | None:
    """Load the split tool catalog when present."""

    if not path.is_file():
        print(f"Warning: tool catalog not found at {path}", file=sys.stderr)
        return None
    catalog = read_json(path)
    if not isinstance(catalog, dict):
        raise ValueError(f"{path}: catalog root must be a JSON object")
    return catalog


def _output_path(args: argparse.Namespace, config: AppConfig) -> Path:
    """Choose the output path, keeping dry-run output separate by default."""

    if args.output is not None:
        return args.output.expanduser()
    if args.dry_run:
        return PROJECT_ROOT / "outputs" / "submission_dry_run.jsonl"
    return resolve_path(config.runtime.output_path, PROJECT_ROOT)


def main(argv: Sequence[str] | None = None) -> int:
    """Run inference and return a process exit code."""

    args = parse_args(argv)
    config = load_config(_resolve_config_path(args.config))

    split = args.split or config.runtime.split
    dataset_root = (
        args.dataset_root
        if args.dataset_root is not None
        else resolve_path(config.runtime.dataset_root, PROJECT_ROOT)
    ).expanduser().resolve()
    split_root = dataset_root / split
    input_path = split_root / f"{split}.jsonl"
    catalog_path = split_root / f"{split}_tools_catalog.json"

    if not input_path.is_file():
        raise SystemExit(f"Input JSONL not found: {input_path}")

    catalog = _load_catalog(catalog_path)
    items = list(read_jsonl(input_path))

    limit = args.limit
    if limit is None and args.dry_run:
        limit = config.runtime.dry_run_limit
    if limit is not None:
        if limit < 0:
            raise SystemExit("--limit must be non-negative")
        items = items[:limit]
    if not items:
        raise SystemExit("No samples selected; check --limit and the input split.")

    pipeline = build_pipeline(config, catalog=catalog, dry_run=args.dry_run)
    output_path = _output_path(args, config)

    # Import only after split_root is known; the package lives in the dataset.
    if str(split_root) not in sys.path:
        sys.path.insert(0, str(split_root))
    try:
        from zaic_tools import ToolEnv as ToolEnvFactory  # noqa: E402
    except ImportError as exc:
        raise SystemExit(
            f"Cannot import zaic_tools from {split_root}: {exc}"
        ) from exc

    print(
        f"LifeMate | split={split} | samples={len(items)} | dry_run={args.dry_run}\n"
        f"ASR={type(pipeline.asr).__name__} | "
        f"Agent={type(pipeline.agent).__name__} | "
        f"dataset_root={dataset_root}"
    )
    if config.runtime.batch_size != 1:
        print(
            "Note: runtime.batch_size is reserved for a future batched loop; "
            "samples are processed sequentially so each keeps its own ToolEnv."
        )

    records: list[dict[str, Any]] = []
    failures = 0

    for index, item in enumerate(items, start=1):
        sample_id = str(item.get("id", "")).strip()
        if not sample_id:
            raise ValueError(f"Sample #{index} has no 'id' field")

        # One independent session per sample, exactly as in the BTC template.
        env = ToolEnvFactory(split, sample_id, root=dataset_root)
        audio_path = split_root / str(item.get("audio") or "")

        try:
            result = pipeline.run(item, audio_path, env)
            record = {
                "id": sample_id,
                "tool_calls": result.tool_calls,
                "state_hash": result.state_hash,
            }
            status = f"{len(result.tool_calls)} tool call(s)"
        except Exception as exc:  # noqa: BLE001 - keep the batch alive by default
            failures += 1
            print(
                f"[{index}/{len(items)}] {sample_id}: "
                f"ERROR {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            if args.fail_fast:
                raise
            record = {
                "id": sample_id,
                "tool_calls": env.get_tool_calls(),
                "state_hash": env.get_state_hash(),
            }
            status = f"FAILED ({type(exc).__name__})"

        records.append(record)
        print(f"[{index}/{len(items)}] {sample_id}: {status}")

    written = write_jsonl(output_path, records)
    print(f"\nWrote {written} line(s) to {output_path}")
    if failures:
        print(f"{failures} sample(s) failed; inspect stderr.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
