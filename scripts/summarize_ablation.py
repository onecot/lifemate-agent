#!/usr/bin/env python3
"""Summarize completed ablation outputs without replaying simulator state."""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_local import calls_compatible, fuzzy_arguments  # noqa: E402


BASE = ROOT / "outputs" / "ablation"
CATALOG = ROOT / "outputs/dev_eval/dev/dev_tools_catalog.json"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * q / 100
    lo = int(rank)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


def categorize_calls(samples: list[dict], fuzzy: dict[str, set[str]]) -> dict:
    counts = Counter()
    for sample in samples:
        preds = sample.get("pred_calls") or []
        golds = sample.get("gold_calls") or []
        edges = [
            [j for j, gold in enumerate(golds) if calls_compatible(pred, gold, fuzzy)]
            for pred in preds
        ]
        assigned = [-1] * len(golds)

        def augment(i: int, seen: set[int]) -> bool:
            for j in edges[i]:
                if j in seen:
                    continue
                seen.add(j)
                if assigned[j] < 0 or augment(assigned[j], seen):
                    assigned[j] = i
                    return True
            return False

        for i in range(len(preds)):
            augment(i, set())
        matched_pred = {i for i in assigned if i >= 0}
        matched_gold = {j for j, i in enumerate(assigned) if i >= 0}
        left_pred = set(range(len(preds))) - matched_pred
        left_gold = set(range(len(golds))) - matched_gold
        wrong = 0
        for i in list(left_pred):
            j = next(
                (j for j in left_gold if preds[i].get("name") == golds[j].get("name")),
                None,
            )
            if j is not None:
                left_pred.remove(i)
                left_gold.remove(j)
                wrong += 1
        if left_gold:
            counts["samples_with_missing"] += 1
        if left_pred:
            counts["samples_with_extra"] += 1
        if wrong:
            counts["samples_with_wrong_arguments"] += 1
        counts["missing_calls"] += len(left_gold)
        counts["extra_calls"] += len(left_pred)
        counts["wrong_argument_calls"] += wrong
    return dict(counts)


def resolve_run_dir(run: str) -> Path | None:
    """Return the artifact dir for an arm.

    Retries write to ``<arm>_<tag>`` (for example ``C_vllm_v4_retry2``), so a
    missing exact directory falls back to the newest completed sibling.
    """

    exact = BASE / run
    if (exact / "eval.json").is_file() and (exact / "trace.jsonl").is_file():
        return exact
    candidates = [
        path
        for path in BASE.glob(f"{run}*")
        if (path / "eval.json").is_file() and (path / "trace.jsonl").is_file()
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda path: (path / "eval.json").stat().st_mtime)


def summarize(run: str, fuzzy: dict[str, set[str]]) -> dict:
    folder = resolve_run_dir(run)
    if folder is None:
        return {"run": run, "status": "no completed eval/trace"}
    eval_path = folder / "eval.json"
    trace_path = folder / "trace.jsonl"
    report = load_json(eval_path)
    traces = [
        json.loads(line)
        for line in trace_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    latency_rows = [t.get("latency") or {} for t in traces]
    all_latency = [float(x["total_seconds"]) for x in latency_rows if "total_seconds" in x]
    steady = [
        float(x["total_seconds"])
        for x in latency_rows
        if "total_seconds" in x and not x.get("first_sample_warmup_candidate")
    ]
    stops = Counter(str(t.get("stop_reason") or "unknown") for t in traces)
    return {
        "run": run,
        "artifact": str(folder.relative_to(ROOT)),
        "evaluation": report["summary"],
        "latency": {
            "model_startup_seconds": next(
                (t.get("model_startup_seconds") for t in traces if t.get("model_startup_seconds") is not None),
                None,
            ),
            "first_sample_seconds": all_latency[0] if all_latency else None,
            "all_sample_p50_seconds": percentile(all_latency, 50),
            "all_sample_p95_seconds": percentile(all_latency, 95),
            "steady_p50_seconds": percentile(steady, 50),
            "steady_p95_seconds": percentile(steady, 95),
        },
        "samples_with_guard_rejection": sum(bool(t.get("rejected_calls")) for t in traces),
        "guard_rejection_calls": sum(len(t.get("rejected_calls") or []) for t in traces),
        "dropped_arguments": sum(len(t.get("dropped_arguments") or []) for t in traces),
        "stop_reasons": dict(stops),
        "runtime_error_samples": sum(bool(t.get("error")) for t in traces),
        "calls": categorize_calls(report.get("samples") or [], fuzzy),
    }


def main() -> None:
    catalog = load_json(CATALOG)
    fuzzy = fuzzy_arguments(catalog)
    for run in (
        "A_transformers_v3",
        "B_transformers_v4",
        "C_vllm_v4",
        "D_vllm_v3",
    ):
        print(json.dumps(summarize(run, fuzzy), ensure_ascii=False))


if __name__ == "__main__":
    main()
