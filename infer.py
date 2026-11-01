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

    # Real ZipFormer + Qwen models from configs/experiment_real.yaml.
    python infer.py --config configs/experiment_real.yaml --limit 3

    # Full public test split.
    python infer.py --config configs/experiment_real.yaml
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from collections import Counter
from dataclasses import replace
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
from src.utils.paths import (  # noqa: E402
    CHECKPOINTS_DIR,
    configure_hf_environment,
)
from src.utils.progress import (  # noqa: E402
    ProgressReporter,
    format_duration,
    gpu_status,
    log_block,
    log_summary,
)

__all__ = ["main", "parse_args"]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description="Run the LifeMate modular pipeline and write a submission JSONL",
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
        help="Output JSONL path (default: runtime.output_path, or outputs/submission_dry_run.jsonl)",
    )
    parser.add_argument(
        "--trace-output",
        type=Path,
        default=None,
        help=(
            "Per-sample trace JSONL path (default: outputs/trace.jsonl; "
            "use this flag to keep dry-run traces separate)"
        ),
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=None,
        help="Directory containing <split>/ (default: runtime.dataset_root from the config)",
    )
    parser.add_argument(
        "--hf-home",
        type=Path,
        default=None,
        help="Hugging Face cache root (default: runtime.hf_home, i.e. tanlm/.cache/huggingface)",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Never download from the Hub; fail if a local checkpoint is incomplete",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=None,
        help="Override llm.max_turns (useful for a quick smoke test)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Override llm.max_new_tokens (useful for a quick smoke test)",
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop on the first per-sample exception instead of writing a fallback line",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Print per-sample ASR/LLM/total latency, transcript and executed tool calls",
    )
    parser.add_argument(
        "--latency-warn",
        type=float,
        default=25.0,
        help="Warn when a sample's total latency is >= this many seconds (default: 25)",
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


def _trace_output_path(args: argparse.Namespace) -> Path:
    """Choose the trace path (defaults to ``outputs/trace.jsonl``)."""

    if args.trace_output is not None:
        return resolve_path(args.trace_output.expanduser(), PROJECT_ROOT)
    return PROJECT_ROOT / "outputs" / "trace.jsonl"


def _percentile(values: Sequence[float], quantile: float) -> float:
    """Linear-interpolated percentile, safe for one or two samples."""

    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (quantile / 100.0)
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _verbose_line(result: Any) -> str:
    """Format the requested one-line per-sample verbose log."""

    call_names = ", ".join(str(call.get("name", "")) for call in result.tool_calls) or "(none)"
    return (
        f"[{result.sample_id}] - ASR Time (s): {result.asr_time:.3f} - "
        f"Transcript: {result.transcript!r} - "
        f"LLM Time (s): {result.llm_time:.3f} - "
        f"Tool Calls Executed: {len(result.tool_calls)} [{call_names}] - "
        f"Total Latency (s): {result.total_time:.3f}"
    )


def _print_latency_summary(
    timings: Sequence[tuple[str, float, float, float]],
    warn_threshold: float,
    failures: int = 0,
) -> None:
    """Print mean / median / p95 latency and slow-sample warnings.

    ``timings`` only contains successful samples, so ``failures`` is reported
    separately instead of being silently dropped from the mean.
    """

    if not timings:
        print("\nLatency summary: no successful samples.")
        if failures:
            print(f"  Failed samples:   {failures} (no latency recorded)")
        return

    totals = [item[3] for item in timings]
    asr_times = [item[1] for item in timings]
    llm_times = [item[2] for item in timings]

    print("\nLatency summary (seconds)")
    print(f"  Samples:          {len(timings)} (successful)")
    if failures:
        print(f"  Failed:           {failures} (excluded from latency stats)")
    print(f"  Mean:             {statistics.mean(totals):.3f}")
    print(f"  Median (p50):     {statistics.median(totals):.3f}")
    print(f"  p95:              {_percentile(totals, 95):.3f}")
    print(
        f"  ASR mean / LLM mean: "
        f"{statistics.mean(asr_times):.3f} / {statistics.mean(llm_times):.3f}"
    )

    slow = [(sample_id, total) for sample_id, _, _, total in timings if total >= warn_threshold]
    if slow:
        print(
            f"  WARNING: {len(slow)} sample(s) reached >= {warn_threshold:.1f}s:",
            file=sys.stderr,
        )
        for sample_id, total in slow:
            print(f"    - {sample_id}: {total:.3f}s", file=sys.stderr)


def _print_summary_block(
    *,
    records: Sequence[dict[str, Any]],
    timings: Sequence[tuple[str, float, float, float]],
    failures: int,
    elapsed: float,
    output_path: Path,
) -> None:
    """Print the end-of-run summary (total time, throughput, latencies)."""

    totals = [item[3] for item in timings]
    rows: list[tuple[str, str]] = [
        ("Samples written", f"{len(records)}"),
        ("Failed", f"{failures}"),
        ("Total time", format_duration(elapsed)),
    ]
    if elapsed > 0 and records:
        rows.append(("Throughput", f"{len(records) / elapsed:.2f} samples/s"))
    if totals:
        rows.extend(
            [
                ("Latency p50", f"{statistics.median(totals):.3f}s"),
                ("Latency mean", f"{statistics.mean(totals):.3f}s"),
                ("Latency p95", f"{_percentile(totals, 95):.3f}s"),
                ("Latency max", f"{max(totals):.3f}s"),
            ]
        )
    rows.append(("Output", str(output_path)))
    log_summary(None, "Inference summary", rows)


def main(argv: Sequence[str] | None = None) -> int:
    """Run inference and return a process exit code."""

    args = parse_args(argv)
    config = load_config(_resolve_config_path(args.config))

    try:  # line-buffered logs even when stdout is redirected to a file
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):  # pragma: no cover - exotic stdout
        pass

    if args.hf_home is not None:
        config = replace(
            config,
            runtime=replace(config.runtime, hf_home=str(args.hf_home)),
        )
    if args.local_files_only:
        config = replace(
            config,
            asr=replace(config.asr, local_files_only=True),
            llm=replace(config.llm, local_files_only=True),
        )
    if args.max_turns is not None or args.max_new_tokens is not None:
        llm_changes: dict[str, int] = {}
        runtime = config.runtime
        if args.max_turns is not None:
            if args.max_turns < 1:
                raise SystemExit("--max-turns must be at least 1")
            llm_changes["max_turns"] = args.max_turns
            # runtime.max_turns overrides llm.max_turns in the factory.
            runtime = replace(runtime, max_turns=args.max_turns)
        if args.max_new_tokens is not None:
            if args.max_new_tokens < 1:
                raise SystemExit("--max-new-tokens must be at least 1")
            llm_changes["max_new_tokens"] = args.max_new_tokens
        config = replace(
            config,
            llm=replace(config.llm, **llm_changes),
            runtime=runtime,
        )

    # Must run before transformers / huggingface_hub are imported.
    hf_home = configure_hf_environment(config.runtime.hf_home, force=True)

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
    trace_path = _trace_output_path(args)

    # Import only after split_root is known; the package lives in the dataset.
    if str(split_root) not in sys.path:
        sys.path.insert(0, str(split_root))
    try:
        from zaic_tools import ToolEnv as ToolEnvFactory  # noqa: E402
    except ImportError as exc:
        raise SystemExit(
            f"Cannot import zaic_tools from {split_root}: {exc}"
        ) from exc

    log_block(
        None,
        f"LifeMate inference | {time.strftime('%Y-%m-%d %H:%M:%S')}",
        [
            ("split", split),
            ("samples", len(items)),
            ("dry_run", args.dry_run),
            ("ASR", type(pipeline.asr).__name__),
            ("Agent", type(pipeline.agent).__name__),
            ("device", gpu_status(config.asr.device)),
            ("dataset", dataset_root),
            ("output", output_path),
            ("trace", trace_path),
            ("HF_HOME", hf_home),
            ("checkpoints", CHECKPOINTS_DIR),
        ],
    )
    if config.runtime.batch_size != 1:
        print(
            "Note: runtime.batch_size is reserved for a future batched loop; "
            "samples are processed sequentially so each keeps its own ToolEnv."
        )

    if not args.dry_run:
        # Load weights before timing any sample: the first sample must not lose
        # its LLM budget to a one-off model load (or hide a bad checkpoint).
        model_startup_started = time.perf_counter()
        for component in (pipeline.asr, pipeline.agent):
            load = getattr(component, "load", None)
            if not callable(load):
                continue
            print(f"Loading {type(component).__name__}...", flush=True)
            try:
                load()
            except Exception as exc:
                raise SystemExit(
                    f"Cannot load {type(component).__name__}: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
        model_startup_seconds = time.perf_counter() - model_startup_started
        print(f"Model startup / warm-up load: {model_startup_seconds:.3f}s", flush=True)
    else:
        model_startup_seconds = 0.0

    if not (args.latency_warn > 0):
        raise SystemExit("--latency-warn must be positive")

    records: list[dict[str, Any]] = []
    trace_records: list[dict[str, Any]] = []
    failures = 0
    timings: list[tuple[str, float, float, float]] = []

    progress = ProgressReporter(
        items,
        total=len(items),
        desc=f"LifeMate[{split}]",
        unit="sample",
        # One status line for very small runs, ~20 updates for a full run.
        log_every=max(1, min(50, len(items) // 20)),
    )
    rate_started = time.perf_counter()

    for index, item in enumerate(progress, start=1):
        sample_id = str(item.get("id", "")).strip()
        if not sample_id:
            raise ValueError(f"Sample #{index} has no 'id' field")
        progress.set_description(f"LifeMate[{split}] {sample_id}")

        # One independent session per sample, exactly as in the BTC template.
        env = ToolEnvFactory(split, sample_id, root=dataset_root)
        audio_path = split_root / str(item.get("audio") or "")
        result: Any = None
        sample_started = time.perf_counter()

        try:
            result = pipeline.run(item, audio_path, env)
            record = {
                "id": sample_id,
                "tool_calls": result.tool_calls,
                "state_hash": result.state_hash,
            }
            trace = dict(result.trace or {})
            trace.setdefault("id", sample_id)
            trace.setdefault("stop_reason", "final")
            trace["latency"] = {
                "asr_seconds": result.asr_time,
                "llm_seconds": result.llm_time,
                "total_seconds": result.total_time,
                "first_sample_warmup_candidate": index == 1,
            }
            trace["model_startup_seconds"] = model_startup_seconds
            trace_records.append(trace)
            status = f"{len(result.tool_calls)} tool call(s)"
            timings.append(
                (sample_id, result.asr_time, result.llm_time, result.total_time)
            )
            if args.verbose:
                print(_verbose_line(result))
            if result.total_time >= args.latency_warn:
                print(
                    f"WARNING: {sample_id} total latency "
                    f"{result.total_time:.3f}s >= {args.latency_warn:.1f}s",
                    file=sys.stderr,
                )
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
            agent_trace = getattr(pipeline.agent, "last_trace", None)
            trace = dict(agent_trace) if isinstance(agent_trace, dict) else {}
            trace.update(
                {
                    "id": sample_id,
                    "stop_reason": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "latency": {
                        "total_seconds": time.perf_counter() - sample_started,
                        "first_sample_warmup_candidate": index == 1,
                    },
                    "model_startup_seconds": model_startup_seconds,
                }
            )
            trace.setdefault("turns", 0)
            trace.setdefault("prompt_tokens", [])
            trace.setdefault("generated_tokens", [])
            trace.setdefault("rejected_calls", [])
            trace.setdefault("dropped_arguments", [])
            trace.setdefault("cache_hits", 0)
            trace.setdefault("context_trimmed", False)
            trace.setdefault("trimmed_history_turns", 0)
            trace.setdefault("trimmed_tool_groups", 0)
            trace["tool_calls"] = env.get_tool_calls()
            trace["state_hash"] = env.get_state_hash()
            trace_records.append(trace)
            status = f"FAILED ({type(exc).__name__})"

        records.append(record)
        postfix = f"{sample_id} | {status}"
        if result is not None:
            postfix += (
                f" | asr={result.asr_time:.2f}s"
                f" llm={result.llm_time:.2f}s"
                f" total={result.total_time:.2f}s"
            )
        if timings:
            totals_so_far = [item[3] for item in timings]
            postfix += (
                f" | p50={statistics.median(totals_so_far):.2f}s"
                f" mean={statistics.mean(totals_so_far):.2f}s"
            )
        progress.set_postfix_str(postfix)

    progress.close()
    total_elapsed = time.perf_counter() - rate_started

    written = write_jsonl(output_path, records)
    print(f"\nWrote {written} line(s) to {output_path}")
    trace_written = write_jsonl(trace_path, trace_records)
    print(f"Wrote {trace_written} trace line(s) to {trace_path}")
    if trace_records:
        stop_counts = Counter(
            str(trace.get("stop_reason") or "unknown") for trace in trace_records
        )
        rejected = sum(
            len(trace.get("rejected_calls") or []) for trace in trace_records
        )
        dropped = sum(
            len(trace.get("dropped_arguments") or []) for trace in trace_records
        )
        trimmed = sum(
            1 for trace in trace_records if trace.get("context_trimmed")
        )
        print(
            "Trace summary: "
            f"stop_reason={dict(stop_counts)} "
            f"rejected_calls={rejected} "
            f"dropped_arguments={dropped} "
            f"context_trimmed={trimmed}"
        )
    _print_latency_summary(timings, args.latency_warn, failures)
    asr_misses = getattr(pipeline.asr, "missing_count", 0)
    if asr_misses:
        print(
            f"ASR transcript misses: {asr_misses} "
            "(fallback used or sample failed)"
        )
    _print_summary_block(
        records=records,
        timings=timings,
        failures=failures,
        elapsed=total_elapsed,
        output_path=output_path,
    )
    if failures:
        print(f"{failures} sample(s) failed; inspect stderr.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
