#!/usr/bin/env python3
"""Lightweight Streamlit inspector for LifeMate trace / evaluation artifacts.

The app auto-discovers runs under ``tanlm/outputs`` (including
``outputs/ablation/*/`` and top-level ``outputs/trace*.jsonl``), joins
``trace.jsonl``, ``submission.jsonl``, ``eval.json`` and the labelled dataset
by ``sample_id``, and renders one sample at a time.

Run it from ``tanlm/``::

    streamlit run scripts/inspect_ui.py --server.port 8501

Notes:

* Public-test runs have no gold labels; the UI still shows transcripts,
  predictions, latency and guard decisions, but match filters need a labelled
  run (for example the dev ablations).
* ``trace.jsonl`` currently stores parsed calls, guard decisions and token
  counts, not the raw model text or environment observations.  The trajectory
  view reconstructs the XML from the parsed calls and replays the tool calls
  with the split's read-only ``zaic_tools`` simulator when that toggle is on.
* Nothing under ``Dataset/`` or the pipeline modules is modified.
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
import statistics
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

# The dataset package is read-only; never create __pycache__ next to it.
sys.dont_write_bytecode = True

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DATASET_ROOT = PROJECT_ROOT.parent / "Dataset"
if not DATASET_ROOT.is_dir():
    DATASET_ROOT = PROJECT_ROOT / "Dataset"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import streamlit as st
except ImportError as exc:  # pragma: no cover - depends on the local env
    raise SystemExit(
        "Streamlit is not installed. Install it in a lightweight environment:\n"
        "  python -m pip install 'streamlit>=1.30'\n"
        "then run:\n"
        "  streamlit run scripts/inspect_ui.py --server.port 8501"
    ) from exc

__all__ = [
    "build_snapshot",
    "discover_runs",
    "main",
    "replay_observations",
]

ERROR_FILTERS = [
    "All",
    "State Mismatch",
    "Has Missing Calls",
    "Has Extra Calls",
    "Has Wrong Args",
    "Has Guard Rejections",
]
GOLD_DEPENDENT_FILTERS = {
    "State Mismatch",
    "Has Missing Calls",
    "Has Extra Calls",
    "Has Wrong Args",
}
FUZZY_THRESHOLD = 0.6


# =============================================================================
# Loading helpers (cached)
# =============================================================================
@st.cache_data(show_spinner=False, max_entries=64)
def load_jsonl(path: str) -> list[dict[str, Any]]:
    """Read a JSONL file, skipping blank/malformed lines."""

    if not path:
        return []
    rows: list[dict[str, Any]] = []
    try:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    row = json.loads(stripped)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    rows.append(row)
    except OSError:
        return []
    return rows


@st.cache_data(show_spinner=False, max_entries=64)
def load_json(path: str) -> dict[str, Any]:
    """Read a JSON object, returning ``{}`` on failure."""

    if not path:
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _project_path(value: Any) -> Path | None:
    """Resolve a path from an eval report, relative to ``tanlm/``."""

    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _existing_path(value: Path | None) -> str:
    if value is None:
        return ""
    try:
        if value.is_file():
            return str(value.resolve())
    except OSError:
        pass
    return ""


def _mtime(*paths: str) -> float:
    times: list[float] = []
    for path in paths:
        if not path:
            continue
        try:
            times.append(os.path.getmtime(path))
        except OSError:
            continue
    return max(times) if times else 0.0


# =============================================================================
# Run discovery
# =============================================================================
@st.cache_data(show_spinner=False)
def discover_runs() -> list[dict[str, Any]]:
    """Find trace/submission/eval bundles under ``outputs/``.

    Returns dicts with absolute paths, a stable key and a display label.
    Directory artifacts (``outputs/ablation/<run>/...``) keep their relative
    directory as the key.  Top-level ``outputs/trace_<name>.jsonl`` and
    ``outputs/eval_<name>.json`` share the ``<name>`` key so they join into one
    run automatically.
    """

    if not OUTPUTS_DIR.is_dir():
        return []

    runs: dict[str, dict[str, Any]] = {}

    def add(
        key: str,
        *,
        trace: Path | None = None,
        submission: Path | None = None,
        eval_path: Path | None = None,
    ) -> None:
        run = runs.setdefault(
            key,
            {"key": key, "trace": "", "submission": "", "eval": "", "mtime": 0.0},
        )
        for field, path in (
            ("trace", trace),
            ("submission", submission),
            ("eval", eval_path),
        ):
            if field not in run:
                continue
            resolved = _existing_path(path)
            if resolved and not run[field]:
                run[field] = resolved

    # 1. Directory runs, e.g. outputs/ablation/C_vllm_v4_retry2/.
    for trace in sorted(OUTPUTS_DIR.rglob("trace*.jsonl")):
        if trace.parent == OUTPUTS_DIR:
            continue  # top-level traces are handled below
        relative = trace.parent.relative_to(OUTPUTS_DIR).as_posix()
        if trace.name == "trace.jsonl":
            key = relative
            submission = trace.parent / "submission.jsonl"
            eval_path = trace.parent / "eval.json"
        else:
            suffix = trace.stem[len("trace") :].lstrip("_") or trace.stem
            key = f"{relative}/{suffix}"
            submission = trace.parent / f"submission_{suffix}.jsonl"
            if not submission.is_file():
                submission = trace.parent / "submission.jsonl"
            eval_path = trace.parent / f"eval_{suffix}.json"
            if not eval_path.is_file():
                eval_path = trace.parent / "eval.json"
        add(key, trace=trace, submission=submission, eval_path=eval_path)

    # 2. Top-level traces, e.g. outputs/trace_public_v4_vllm.jsonl.
    for trace in sorted(OUTPUTS_DIR.glob("trace*.jsonl")):
        suffix = trace.stem[len("trace") :].lstrip("_")
        key = suffix or "trace"
        submission_candidates = (
            [
                OUTPUTS_DIR / f"submission_{suffix}.jsonl",
                PROJECT_ROOT / f"submission_{suffix}.jsonl",
            ]
            if suffix
            else [OUTPUTS_DIR / "submission.jsonl"]
        )
        submission = next(
            (path for path in submission_candidates if path.is_file()), None
        )
        eval_path = OUTPUTS_DIR / f"eval_{suffix}.json" if suffix else None
        add(key, trace=trace, submission=submission, eval_path=eval_path)

    # 3. Directory eval files that may not share a trace name.
    for eval_path in sorted(OUTPUTS_DIR.rglob("eval*.json")):
        if eval_path.parent == OUTPUTS_DIR:
            continue
        relative = eval_path.parent.relative_to(OUTPUTS_DIR).as_posix()
        stem = eval_path.stem
        suffix = stem[5:] if stem.startswith("eval_") else stem[4:]
        key = relative if eval_path.name == "eval.json" else f"{relative}/{suffix}"
        submission = eval_path.parent / "submission.jsonl"
        if not submission.is_file() and suffix:
            submission = eval_path.parent / f"submission_{suffix}.jsonl"
        trace = eval_path.parent / "trace.jsonl"
        add(
            key,
            trace=trace if trace.is_file() else None,
            submission=submission if submission.is_file() else None,
            eval_path=eval_path,
        )

    # 4. Top-level eval reports, including eval_<name>.json with a submission
    # path stored in summary.submission.
    for eval_path in sorted(OUTPUTS_DIR.glob("eval_*.json")):
        suffix = eval_path.stem[len("eval_") :] or "eval"
        key = suffix
        submission_candidates = [
            OUTPUTS_DIR / f"submission_{suffix}.jsonl",
            PROJECT_ROOT / f"submission_{suffix}.jsonl",
        ]
        submission = next(
            (path for path in submission_candidates if path.is_file()), None
        )
        if submission is None:
            report = load_json(str(eval_path))
            summary = report.get("summary") if isinstance(report, dict) else {}
            submitted = (
                summary.get("submission") if isinstance(summary, Mapping) else None
            )
            submission = _project_path(submitted)
        trace = OUTPUTS_DIR / f"trace_{suffix}.jsonl"
        add(
            key,
            trace=trace if trace.is_file() else None,
            submission=submission if submission.is_file() else None,
            eval_path=eval_path,
        )

    result: list[dict[str, Any]] = []
    for run in runs.values():
        if not any(run[field] for field in ("trace", "submission", "eval")):
            continue
        run["mtime"] = _mtime(run["trace"], run["submission"], run["eval"])
        sources = [
            name
            for name, field in (
                ("trace", "trace"),
                ("submission", "submission"),
                ("eval", "eval"),
            )
            if run[field]
        ]
        run["sources"] = " + ".join(sources)
        run["label"] = f"{run['key']}  ·  {run['sources']}"
        result.append(run)

    def priority(run: Mapping[str, Any]) -> tuple[int, float, str]:
        has_trace = bool(run["trace"])
        has_sub = bool(run["submission"])
        has_eval = bool(run["eval"])
        if has_trace and has_eval:
            group = 0
        elif has_trace and has_sub:
            group = 1
        elif has_eval:
            group = 2
        else:
            group = 3
        return (group, -float(run["mtime"]), str(run["key"]).lower())

    result.sort(key=priority)
    return result


# =============================================================================
# Labels / split / catalog resolution
# =============================================================================
def _resolve_labels_path(
    summary: Mapping[str, Any],
    sample_ids: Sequence[str],
    run_key: str,
) -> Path | None:
    reported = _project_path(summary.get("labels"))
    if reported is not None and reported.is_file():
        return reported

    if not sample_ids:
        return None
    first = str(sample_ids[0])
    if first.startswith("public_"):
        candidates = [DATASET_ROOT / "public_test" / "public_test.jsonl"]
    elif first.startswith("dev_"):
        candidates = [OUTPUTS_DIR / "dev_eval" / "dev" / "dev.jsonl"]
    elif first.startswith("train_"):
        dev_labels = OUTPUTS_DIR / "dev_eval" / "dev" / "dev.jsonl"
        train_dev_labels = PROJECT_ROOT / "train" / "dev.jsonl"
        train_labels = DATASET_ROOT / "train" / "train.jsonl"
        if any(token in run_key.lower() for token in ("dev", "ablation", "smoke")):
            candidates = [dev_labels, train_dev_labels, train_labels]
        else:
            candidates = [train_labels, train_dev_labels, dev_labels]
    else:
        candidates = [
            DATASET_ROOT / "train" / "train.jsonl",
            DATASET_ROOT / "public_test" / "public_test.jsonl",
        ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _infer_split(
    summary: Mapping[str, Any],
    labels_path: Path | None,
    sample_ids: Sequence[str],
) -> str:
    reported = summary.get("split")
    if isinstance(reported, str) and reported:
        return reported
    if labels_path is not None:
        parent = labels_path.parent.name
        if parent in {"train", "public_test", "dev"}:
            return parent
    if sample_ids:
        first = str(sample_ids[0])
        if first.startswith("public_"):
            return "public_test"
        if first.startswith("dev_"):
            return "dev"
    return "train"


def _infer_dataset_root(labels_path: Path | None, split: str) -> Path:
    if labels_path is not None and labels_path.parent.name == split:
        return labels_path.parent.parent
    return DATASET_ROOT


def _resolve_catalog(
    labels_path: Path | None,
    dataset_root: Path,
    split: str,
) -> Path | None:
    candidates: list[Path] = []
    if labels_path is not None:
        candidates.append(labels_path.parent / f"{split}_tools_catalog.json")
    candidates.append(dataset_root / split / f"{split}_tools_catalog.json")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


# =============================================================================
# Call matching (kept in sync with scripts/eval_local.py)
# =============================================================================
def _row_id(row: Mapping[str, Any]) -> str:
    """Read ``id`` or the more explicit ``sample_id`` field."""

    value = row.get("id")
    if value is None:
        value = row.get("sample_id")
    return str(value).strip() if value is not None else ""


def _normalize_calls(value: Any) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    if not isinstance(value, (list, tuple)):
        return calls
    for item in value:
        if not isinstance(item, Mapping):
            continue
        name = item.get("name") or item.get("tool")
        if not isinstance(name, str) or not name.strip():
            continue
        arguments = item.get("arguments")
        if not isinstance(arguments, Mapping):
            arguments = {}
        calls.append({"name": name.strip(), "arguments": dict(arguments)})
    return calls


def _normalize_text(value: Any) -> str:
    return str(value or "").strip()


def _tokenize(text: Any) -> list[str]:
    normalized = unicodedata.normalize("NFC", _normalize_text(text)).lower()
    return [token for token in normalized.split() if token]


def _token_f1(pred: Any, gold: Any) -> float:
    pred_counts = Counter(_tokenize(pred))
    gold_counts = Counter(_tokenize(gold))
    if not pred_counts and not gold_counts:
        return 1.0
    if not pred_counts or not gold_counts:
        return 0.0
    overlap = sum((pred_counts & gold_counts).values())
    precision = overlap / sum(pred_counts.values())
    recall = overlap / sum(gold_counts.values())
    if precision + recall == 0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


def _fuzzy_arguments(catalog: Mapping[str, Any]) -> dict[str, set[str]]:
    mapping: dict[str, set[str]] = {}
    for app in catalog.get("apps") or []:
        if not isinstance(app, Mapping):
            continue
        for tool in app.get("tools") or []:
            if not isinstance(tool, Mapping):
                continue
            name = tool.get("name")
            if not isinstance(name, str) or not name:
                continue
            parameters = tool.get("parameters") or {}
            properties = parameters.get("properties") or {}
            keys = {
                key
                for key, spec in properties.items()
                if isinstance(spec, Mapping) and spec.get("x-match") == "fuzzy"
            }
            if keys:
                mapping[name] = keys
    return mapping


def _arguments_match(
    pred: Mapping[str, Any] | None,
    gold: Mapping[str, Any] | None,
    fuzzy_keys: set[str],
) -> bool:
    if not isinstance(pred, Mapping) or not isinstance(gold, Mapping):
        return False
    pred_args = dict(pred)
    gold_args = dict(gold)
    for key in set(pred_args) | set(gold_args):
        if key not in pred_args or key not in gold_args:
            return False
        left = pred_args[key]
        right = gold_args[key]
        if key in fuzzy_keys:
            if isinstance(left, str) and isinstance(right, str):
                if _token_f1(left, right) <= FUZZY_THRESHOLD:
                    return False
            elif left != right:
                return False
        elif left != right:
            return False
    return True


def _calls_compatible(
    pred: Mapping[str, Any],
    gold: Mapping[str, Any],
    fuzzy_map: Mapping[str, set[str]],
) -> bool:
    if pred.get("name") != gold.get("name"):
        return False
    name = str(pred.get("name") or "")
    return _arguments_match(
        pred.get("arguments") or {},
        gold.get("arguments") or {},
        set(fuzzy_map.get(name, set())),
    )


def _match_calls(
    pred_calls: Sequence[Mapping[str, Any]],
    gold_calls: Sequence[Mapping[str, Any]],
    fuzzy_map: Mapping[str, set[str]],
) -> dict[str, Any]:
    """Maximum one-to-one matching plus missing/extra/wrong-args details."""

    edges: list[list[int]] = [[] for _ in pred_calls]
    for pred_index, pred in enumerate(pred_calls):
        for gold_index, gold in enumerate(gold_calls):
            if _calls_compatible(pred, gold, fuzzy_map):
                edges[pred_index].append(gold_index)

    assigned_gold = [-1] * len(gold_calls)

    def augment(left: int, seen: list[bool]) -> bool:
        for right in edges[left]:
            if seen[right]:
                continue
            seen[right] = True
            if assigned_gold[right] == -1 or augment(assigned_gold[right], seen):
                assigned_gold[right] = left
                return True
        return False

    for left in range(len(pred_calls)):
        augment(left, [False] * len(gold_calls))

    matched: list[tuple[int, int]] = []
    pred_match: dict[int, int] = {}
    gold_match: dict[int, int] = {}
    for gold_index, pred_index in enumerate(assigned_gold):
        if pred_index >= 0:
            matched.append((pred_index, gold_index))
            pred_match[pred_index] = gold_index
            gold_match[gold_index] = pred_index

    unmatched_pred = [i for i in range(len(pred_calls)) if i not in pred_match]
    unmatched_gold = [i for i in range(len(gold_calls)) if i not in gold_match]

    wrong: list[tuple[int, int]] = []
    used_pred: set[int] = set()
    used_gold: set[int] = set()
    for pred_index in unmatched_pred:
        pred_name = pred_calls[pred_index].get("name")
        for gold_index in unmatched_gold:
            if gold_index in used_gold:
                continue
            if gold_calls[gold_index].get("name") != pred_name:
                continue
            wrong.append((pred_index, gold_index))
            used_pred.add(pred_index)
            used_gold.add(gold_index)
            break

    missing = [index for index in unmatched_gold if index not in used_gold]
    extra = [index for index in unmatched_pred if index not in used_pred]

    pred_status: dict[int, str] = {}
    gold_status: dict[int, str] = {}
    for pred_index, gold_index in matched:
        pred_status[pred_index] = "matched"
        gold_status[gold_index] = "matched"
    for pred_index, gold_index in wrong:
        pred_status[pred_index] = "wrong"
        gold_status[gold_index] = "wrong"
    for gold_index in missing:
        gold_status[gold_index] = "missing"
    for pred_index in extra:
        pred_status[pred_index] = "extra"

    return {
        "matched": matched,
        "wrong": wrong,
        "missing": missing,
        "extra": extra,
        "pred_status": pred_status,
        "gold_status": gold_status,
    }


# =============================================================================
# Snapshot builder
# =============================================================================
def _natural_key(value: str) -> list[Any]:
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", value)
    ]


def _numeric(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


@st.cache_data(
    show_spinner="Đang ghép trace / submission / eval / labels...",
    max_entries=16,
)
def build_snapshot(
    trace_path: str,
    submission_path: str,
    eval_path: str,
    run_key: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Join all artifacts of one run by ``sample_id``."""

    trace_rows = load_jsonl(trace_path)
    submission_rows = load_jsonl(submission_path)
    eval_data = load_json(eval_path)
    eval_samples_raw = eval_data.get("samples") or []
    if not isinstance(eval_samples_raw, list):
        eval_samples_raw = []
    eval_samples = {
        _row_id(row): row
        for row in eval_samples_raw
        if isinstance(row, Mapping) and _row_id(row)
    }
    summary = eval_data.get("summary") if isinstance(eval_data, dict) else {}
    summary = summary if isinstance(summary, Mapping) else {}

    ids: set[str] = set()
    for rows in (trace_rows, submission_rows):
        for row in rows:
            sample_id = _row_id(row)
            if sample_id:
                ids.add(sample_id)
    ids.update(eval_samples)

    labels_path = _resolve_labels_path(summary, sorted(ids, key=_natural_key), run_key)
    label_rows = load_jsonl(str(labels_path)) if labels_path else []
    split = _infer_split(summary, labels_path, sorted(ids, key=_natural_key))
    dataset_root = _infer_dataset_root(labels_path, split)
    catalog_path = _resolve_catalog(labels_path, dataset_root, split)
    catalog = load_json(str(catalog_path)) if catalog_path else {}
    fuzzy_map = _fuzzy_arguments(catalog)

    def index(rows: Iterable[Mapping[str, Any]]) -> tuple[dict[str, dict], int]:
        result: dict[str, dict[str, Any]] = {}
        duplicates = 0
        for row in rows:
            sample_id = _row_id(row)
            if not sample_id:
                continue
            if sample_id in result:
                duplicates += 1
                continue
            result[sample_id] = dict(row)
        return result, duplicates

    trace_by, trace_dupes = index(trace_rows)
    submission_by, submission_dupes = index(submission_rows)
    label_by, label_dupes = index(label_rows)

    records: list[dict[str, Any]] = []
    errors: list[str] = []
    compare_mismatches = 0

    for sample_id in sorted(ids, key=_natural_key):
        try:
            trace = trace_by.get(sample_id) or {}
            submission = submission_by.get(sample_id) or {}
            eval_sample = eval_samples.get(sample_id) or {}
            label = label_by.get(sample_id) or {}

            context = label.get("context")
            if not isinstance(context, Mapping):
                context = {}
            history = context.get("history") if "history" in context else label.get("history")
            if not isinstance(history, list):
                history = []

            audio_text = _normalize_text(
                label.get("audio_text") or label.get("text") or ""
            )
            transcript = _normalize_text(
                trace.get("transcript") or audio_text or ""
            )

            label_payload = label.get("label")
            label_has_gold = isinstance(label_payload, Mapping) and isinstance(
                label_payload.get("tool_calls"), list
            )
            gold_available = bool(eval_sample) or label_has_gold

            gold_calls = _normalize_calls(eval_sample.get("gold_calls"))
            if not gold_calls and isinstance(label_payload, Mapping):
                gold_calls = _normalize_calls(label_payload.get("tool_calls"))

            pred_source = ""
            pred_calls: list[dict[str, Any]] = []
            if isinstance(submission, Mapping) and "tool_calls" in submission:
                pred_source = "submission"
                pred_calls = _normalize_calls(submission.get("tool_calls"))
            elif isinstance(trace, Mapping) and "tool_calls" in trace:
                pred_source = "trace"
                pred_calls = _normalize_calls(trace.get("tool_calls"))
            elif isinstance(eval_sample, Mapping):
                pred_source = "eval"
                pred_calls = _normalize_calls(eval_sample.get("pred_calls"))

            pred_hash = (
                str(submission.get("state_hash") or "").strip()
                or str(trace.get("state_hash") or "").strip()
                or str(eval_sample.get("submitted_hash") or "").strip()
            )
            gold_hash = str(eval_sample.get("gold_hash") or "").strip()

            hash_match: bool | None = None
            evaluated_hash = eval_sample.get("hash_match")
            if isinstance(evaluated_hash, bool):
                hash_match = evaluated_hash
            elif gold_hash and pred_hash:
                hash_match = gold_hash == pred_hash

            score = _numeric(eval_sample.get("score"))
            matched_total = eval_sample.get("M")
            unmatched_total = eval_sample.get("U")
            gold_total = eval_sample.get("G")
            if not all(isinstance(value, int) for value in (matched_total, unmatched_total, gold_total)):
                matched_total = unmatched_total = gold_total = None

            if gold_available:
                compare = _match_calls(pred_calls, gold_calls, fuzzy_map)
                computed_m = len(compare["matched"])
                computed_u = len(compare["extra"]) + len(compare["wrong"])
                if (
                    isinstance(matched_total, int)
                    and isinstance(unmatched_total, int)
                    and (matched_total != computed_m or unmatched_total != computed_u)
                ):
                    compare_mismatches += 1

                if isinstance(matched_total, int) and isinstance(gold_total, int):
                    missing_count = max(0, int(gold_total) - int(matched_total))
                else:
                    missing_count = len(compare["missing"]) + len(compare["wrong"])
                if isinstance(unmatched_total, int):
                    extra_count = int(unmatched_total)
                else:
                    extra_count = len(compare["extra"]) + len(compare["wrong"])
                wrong_count = len(compare["wrong"])
            else:
                # Public/None-label run: do not count every prediction as an
                # "extra" call.  Match metrics are simply unavailable.
                compare = {
                    "matched": [],
                    "wrong": [],
                    "missing": [],
                    "extra": [],
                    "pred_status": {},
                    "gold_status": {},
                }
                matched_total = unmatched_total = gold_total = None
                missing_count = extra_count = wrong_count = 0

            rejected = [
                dict(item)
                for item in (trace.get("rejected_calls") or [])
                if isinstance(item, Mapping)
            ]
            dropped = [
                dict(item)
                for item in (trace.get("dropped_arguments") or [])
                if isinstance(item, Mapping)
            ]

            call_apps: set[str] = set()
            for call in [*gold_calls, *pred_calls]:
                app = str(call.get("name") or "").split(".", 1)[0]
                if app and app != "sys":
                    call_apps.add(app)
            installed = context.get("installed_apps")
            installed_apps = (
                sorted(str(key) for key in installed)
                if isinstance(installed, Mapping)
                else []
            )

            latency = _numeric(trace.get("total_time"))
            if latency is None:
                trace_latency = trace.get("latency")
                if isinstance(trace_latency, Mapping):
                    latency = _numeric(trace_latency.get("total_seconds"))
            llm_time = _numeric(trace.get("llm_time"))
            asr_time = _numeric(trace.get("asr_time"))

            errors_for_sample: list[str] = []
            if trace and submission and trace.get("tool_calls") != submission.get("tool_calls"):
                errors_for_sample.append(
                    "trace.tool_calls khác submission.tool_calls; UI ưu tiên submission."
                )

            records.append(
                {
                    "id": sample_id,
                    "split": split,
                    "context": dict(context),
                    "history": history,
                    "audio_text": audio_text,
                    "transcript": transcript,
                    "gold_calls": gold_calls,
                    "gold_available": gold_available,
                    "pred_calls": pred_calls,
                    "gold_hash": gold_hash,
                    "pred_hash": pred_hash,
                    "hash_match": hash_match,
                    "score": score,
                    "matched_total": matched_total,
                    "extra_count": extra_count,
                    "gold_total": gold_total,
                    "missing_count": missing_count,
                    "wrong_count": wrong_count,
                    "compare": compare,
                    "empty_gold": (
                        bool(eval_sample.get("empty_gold"))
                        if eval_sample
                        else bool(label_has_gold and not gold_calls)
                    ),
                    "gold_has_ask": bool(eval_sample.get("gold_has_ask")),
                    "ask_matched": bool(eval_sample.get("ask_matched")),
                    "call_apps": sorted(call_apps),
                    "installed_apps": installed_apps,
                    "is_out_of_scope": not pred_calls and not gold_calls,
                    "guard_rejections": rejected,
                    "dropped_arguments": dropped,
                    "stop_reason": str(trace.get("stop_reason") or ""),
                    "turns": trace.get("turns"),
                    "cache_hits": trace.get("cache_hits"),
                    "context_trimmed": trace.get("context_trimmed"),
                    "latency": latency,
                    "llm_time": llm_time,
                    "asr_time": asr_time,
                    "pred_source": pred_source,
                    "warnings": errors_for_sample,
                    "raw": {
                        "trace": trace,
                        "submission": submission,
                        "eval": eval_sample,
                        "label": label,
                    },
                }
            )
        except Exception as exc:  # noqa: BLE001 - keep the inspector alive
            errors.append(f"{sample_id}: {type(exc).__name__}: {exc}")

    meta: dict[str, Any] = {
        "run_key": run_key,
        "trace": trace_path,
        "submission": submission_path,
        "eval": eval_path,
        "labels": str(labels_path) if labels_path else "",
        "split": split,
        "dataset_root": str(dataset_root),
        "catalog": str(catalog_path) if catalog_path else "",
        "catalog_loaded": bool(catalog),
        "fuzzy_map": {name: sorted(keys) for name, keys in fuzzy_map.items()},
        "eval_summary": dict(summary),
        "eval_missing_ids": eval_data.get("missing_ids") or [],
        "eval_extra_ids": eval_data.get("extra_ids") or [],
        "duplicates": {
            "trace": trace_dupes,
            "submission": submission_dupes,
            "labels": label_dupes,
        },
        "n": len(records),
        "has_gold": any(record["gold_available"] for record in records),
        "compare_mismatches": compare_mismatches,
        "errors": errors,
        "trace_rows": len(trace_rows),
        "submission_rows": len(submission_rows),
        "label_rows": len(label_rows),
        "eval_rows": len(eval_samples),
    }
    return records, meta


# =============================================================================
# Read-only observation replay
# =============================================================================
@st.cache_data(show_spinner=False, max_entries=128)
def replay_observations(
    dataset_root: str,
    split: str,
    sample_id: str,
    calls_json: str,
) -> dict[str, Any]:
    """Replay executed calls on one fresh ``zaic_tools.ToolEnv`` session.

    The simulator is local and read-only with respect to the dataset.  Results
    are cached by sample/calls, so flipping between turns does not run them
    again.
    """

    try:
        calls = json.loads(calls_json)
    except json.JSONDecodeError as exc:
        return {"ok": False, "error": f"invalid calls JSON: {exc}"}
    if not isinstance(calls, list) or not calls:
        return {"ok": True, "results": [], "note": "no executed calls"}

    split_root = Path(dataset_root) / split
    if not split_root.is_dir():
        return {
            "ok": False,
            "error": f"Không tìm thấy split root: {split_root}",
        }

    old_path = list(sys.path)
    try:
        sys.path.insert(0, str(split_root))
        # Different splits ship separate copies of zaic_tools; evict any module
        # imported for a previous split before importing this one.
        for name in [
            key
            for key in sys.modules
            if key == "zaic_tools" or key.startswith("zaic_tools.")
        ]:
            del sys.modules[name]
        import zaic_tools  # type: ignore[import-not-found]

        env = zaic_tools.ToolEnv(split, sample_id, root=dataset_root)
        results: list[Any] = []
        for call in calls:
            if not isinstance(call, Mapping):
                results.append({"ok": False, "error": "invalid call"})
                continue
            name = str(call.get("name") or "")
            arguments = call.get("arguments")
            if not isinstance(arguments, Mapping):
                arguments = {}
            try:
                result = env.call(name, dict(arguments))
                result = json.loads(json.dumps(result, ensure_ascii=False, default=str))
            except Exception as exc:  # noqa: BLE001 - a bad call must not kill the UI
                result = {
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            results.append(result)
        return {"ok": True, "results": results, "split_root": str(split_root)}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        sys.path[:] = old_path


# =============================================================================
# HTML helpers
# =============================================================================
def _widget_token(*parts: Any) -> str:
    payload = "|".join(str(part) for part in parts)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def _h(value: Any) -> str:
    return html.escape(str(value if value is not None else ""), quote=True)


def _short_json(value: Any, limit: int = 220) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, ValueError):
        text = str(value)
    return text if len(text) <= limit else text[:limit] + "…"


def _badge(text: str, kind: str = "na") -> str:
    return f'<span class="lm-badge lm-badge-{_h(kind)}">{_h(text)}</span>'


def _html_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[str]],
    *,
    row_classes: Sequence[str] | None = None,
    empty_text: str = "∅",
) -> str:
    head = "".join(f"<th>{_h(header)}</th>" for header in headers)
    body_rows: list[str] = []
    if rows:
        for index, row in enumerate(rows):
            row_class = (
                row_classes[index]
                if row_classes is not None and index < len(row_classes)
                else ""
            )
            cells = "".join(f"<td>{cell}</td>" for cell in row)
            body_rows.append(f'<tr class="{_h(row_class)}">{cells}</tr>')
    else:
        body_rows.append(
            f'<tr><td colspan="{len(headers)}" class="lm-empty">{_h(empty_text)}</td></tr>'
        )
    return (
        '<div class="lm-table-wrap"><table class="lm-table">'
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(body_rows)}</tbody></table></div>"
    )


CSS = """
<style>
.block-container {padding-top: 1.1rem; padding-bottom: 2rem;}
.lm-table-wrap {overflow-x: auto; margin: 0.15rem 0 0.55rem 0;}
.lm-table {width: 100%; border-collapse: collapse; font-size: 0.84rem;}
.lm-table th {
  text-align: left; font-weight: 650; color: #374151;
  border-bottom: 2px solid #d1d5db; padding: 0.38rem 0.45rem;
  background: #f9fafb; white-space: nowrap;
}
.lm-table td {
  border-bottom: 1px solid #edf0f3; padding: 0.36rem 0.45rem;
  vertical-align: top; color: #1f2937; word-break: break-word;
}
.lm-table tr.lm-ok td {background: #eaf7ee;}
.lm-table tr.lm-wrong td {background: #fff4df;}
.lm-table tr.lm-bad td {background: #fdecec;}
.lm-table tr.lm-na td {background: #f8fafc;}
.lm-table td.lm-empty {text-align: center; color: #6b7280; font-style: italic;}
.lm-badge {
  display: inline-block; padding: 0.06rem 0.48rem; margin: 0 0.18rem 0.18rem 0;
  border-radius: 999px; font-size: 0.74rem; font-weight: 650;
  white-space: nowrap; color: #fff;
}
.lm-badge-ok {background: #15803d;}
.lm-badge-bad {background: #b91c1c;}
.lm-badge-wrong {background: #c2410c;}
.lm-badge-na {background: #6b7280;}
.lm-badge-info {background: #1d4ed8;}
.lm-hash {
  border-radius: 0.45rem; padding: 0.55rem 0.7rem; margin-top: 0.4rem;
  font-size: 0.82rem; color: #1f2937; border-left: 5px solid #9ca3af;
  background: #f8fafc;
}
.lm-hash code {font-size: 0.76rem; word-break: break-all;}
.lm-hash.lm-ok {border-left-color: #15803d; background: #eaf7ee;}
.lm-hash.lm-bad {border-left-color: #b91c1c; background: #fdecec;}
.lm-kicker {color: #4b5563; font-size: 0.86rem;}
.lm-small {font-size: 0.8rem; color: #4b5563;}
</style>
"""


# =============================================================================
# Summary / sample table
# =============================================================================
def _summary_values(
    records: Sequence[Mapping[str, Any]],
    meta: Mapping[str, Any],
) -> dict[str, Any]:
    summary = meta.get("eval_summary") or {}
    summary = summary if isinstance(summary, Mapping) else {}
    gold_records = [record for record in records if record.get("gold_available")]

    if summary:
        score = _numeric(summary.get("official_mean_score"))
        f1 = _numeric(summary.get("f1"))
        state_rate = _numeric(summary.get("state_hash_match_rate"))
        matched = summary.get("M")
        unmatched = summary.get("U")
        gold = summary.get("G")
        if all(isinstance(value, int) for value in (matched, unmatched, gold)):
            total_missing = max(0, int(gold) - int(matched))
            total_extra = int(unmatched)
        else:
            total_missing = sum(int(record["missing_count"]) for record in records)
            total_extra = sum(int(record["extra_count"]) for record in records)
    else:
        score = state_rate = None
        if gold_records:
            total_missing = sum(int(record["missing_count"]) for record in gold_records)
            total_extra = sum(int(record["extra_count"]) for record in gold_records)
            matched_calls = sum(
                len(record.get("compare", {}).get("matched", []))
                for record in gold_records
            )
            gold_calls = sum(len(record.get("gold_calls") or []) for record in gold_records)
            denominator = matched_calls + total_extra
            precision = matched_calls / denominator if denominator else 0.0
            recall = matched_calls / gold_calls if gold_calls else 0.0
            f1 = (
                100.0 * 2.0 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            )
        else:
            total_missing = total_extra = None
            f1 = None

    hash_known = [record for record in records if record["hash_match"] is not None]
    hash_matches = sum(1 for record in hash_known if record["hash_match"])
    if state_rate is None and hash_known:
        state_rate = 100.0 * hash_matches / len(hash_known)

    latencies = [
        float(record["latency"])
        for record in records
        if isinstance(record.get("latency"), (int, float))
    ]
    median_latency = statistics.median(latencies) if latencies else None

    return {
        "score": score,
        "state_rate": state_rate,
        "f1": f1,
        "total_missing": total_missing,
        "total_extra": total_extra,
        "total_wrong": (
            sum(int(record["wrong_count"]) for record in gold_records)
            if gold_records
            else None
        ),
        "median_latency": median_latency,
        "hash_matches": hash_matches,
        "hash_known": len(hash_known),
        "guard_rejections": sum(len(record["guard_rejections"]) for record in records),
        "dropped_arguments": sum(len(record["dropped_arguments"]) for record in records),
    }


def _render_summary(records: Sequence[Mapping[str, Any]], meta: Mapping[str, Any]) -> None:
    values = _summary_values(records, meta)
    score = values["score"]
    f1 = values["f1"]
    state_rate = values["state_rate"]

    score_text = f"{score:.2f} / 100" if score is not None else "n/a"
    f1_text = f"{f1:.2f}%" if f1 is not None else "n/a"
    if state_rate is None:
        state_text = "n/a"
    else:
        state_text = f"{state_rate:.2f}%"
        if values["hash_known"]:
            state_text += f" ({values['hash_matches']}/{values['hash_known']})"
    latency = values["median_latency"]
    latency_text = f"{latency:.3f}s" if latency is not None else "n/a"

    def count_text(value: Any) -> str:
        return "n/a" if value is None else str(value)

    rows = [
        [
            "<b>Local Score</b>",
            _h(score_text),
            "<b>State Match Rate</b>",
            _h(state_text),
        ],
        [
            "<b>Tool-call F1</b>",
            _h(f1_text),
            "<b>Median Latency</b>",
            _h(latency_text),
        ],
        [
            "<b>Total Missing</b>",
            _h(count_text(values["total_missing"])),
            "<b>Total Extra</b>",
            _h(count_text(values["total_extra"])),
        ],
        [
            "<b>Total Wrong Args</b>",
            _h(count_text(values["total_wrong"])),
            "<b>Samples</b>",
            _h(len(records)),
        ],
        [
            "<b>Guard Rejections</b>",
            _h(values["guard_rejections"]),
            "<b>DROP_ARGS</b>",
            _h(values["dropped_arguments"]),
        ],
    ]
    st.markdown(
        _html_table(["Metric", "Value", "Metric", "Value"], rows),
        unsafe_allow_html=True,
    )
    if not meta.get("has_gold"):
        st.caption(
            "Run không có nhãn gold (public test / eval-only): Local Score, F1, "
            "Missing/Extra/Wrong Args để n/a; vẫn xem được transcript, tool calls, "
            "guard và latency."
        )
    elif meta.get("eval_summary"):
        st.caption(
            "Local Score / F1 / State Match Rate lấy từ `eval.json`; "
            "Missing = G−M, Extra = U (call chưa match, gồm cả wrong-args). "
            "Wrong Args là cặp cùng tool nhưng khác argument."
        )
    else:
        st.caption(
            "Chưa có `eval.json`: các chỉ số match được tính trực tiếp từ labels; "
            "Local Score và State Match Rate có thể là n/a."
        )


def _render_sample_list(records: Sequence[Mapping[str, Any]]) -> None:
    rows: list[list[str]] = []
    classes: list[str] = []
    for record in records:
        if record["hash_match"] is True:
            hash_text = _badge("✓", "ok")
            row_class = "lm-ok"
        elif record["hash_match"] is False:
            hash_text = _badge("✗", "bad")
            row_class = "lm-bad"
        else:
            hash_text = _badge("—", "na")
            row_class = "lm-na"
        has_gold = bool(record.get("gold_available"))
        if has_gold and (record["missing_count"] or record["extra_count"]):
            row_class = "lm-bad"
        elif has_gold and record["wrong_count"]:
            row_class = "lm-wrong"
        domain = ", ".join(record["call_apps"]) or "out_of_scope"
        score = record.get("score")
        latency = record.get("latency")
        rows.append(
            [
                f"<code>{_h(record['id'])}</code>",
                _h(domain),
                _h(f"{score:.2f}") if isinstance(score, (int, float)) else "—",
                hash_text,
                _h(record["missing_count"]) if has_gold else "—",
                _h(record["extra_count"]) if has_gold else "—",
                _h(record["wrong_count"]) if has_gold else "—",
                _h(len(record["guard_rejections"])),
                _h(f"{latency:.2f}s") if isinstance(latency, (int, float)) else "—",
            ]
        )
        classes.append(row_class)
    with st.expander(f"Danh sách sample sau lọc ({len(records)})", expanded=False):
        st.markdown(
            _html_table(
                [
                    "ID",
                    "Domain",
                    "Score",
                    "Hash",
                    "Missing",
                    "Extra",
                    "Wrong",
                    "Guard",
                    "Latency",
                ],
                rows,
                row_classes=classes,
            ),
            unsafe_allow_html=True,
        )


# =============================================================================
# Sample rendering
# =============================================================================
def _render_sample_header(record: Mapping[str, Any]) -> None:
    hash_match = record["hash_match"]
    if hash_match is True:
        hash_badge = _badge("hash ✓", "ok")
    elif hash_match is False:
        hash_badge = _badge("hash ✗", "bad")
    else:
        hash_badge = _badge("hash n/a", "na")

    badges = [
        hash_badge,
        _badge(record["stop_reason"] or "unknown", "info"),
        _badge(f"{record['turns'] or 0} turn", "na"),
        _badge(f"{len(record['pred_calls'])} call", "na"),
    ]
    if record["missing_count"]:
        badges.append(_badge(f"missing {record['missing_count']}", "bad"))
    if record["extra_count"]:
        badges.append(_badge(f"extra {record['extra_count']}", "bad"))
    if record["wrong_count"]:
        badges.append(_badge(f"wrong args {record['wrong_count']}", "wrong"))
    if record["guard_rejections"]:
        badges.append(_badge(f"guard {len(record['guard_rejections'])}", "wrong"))
    if record["dropped_arguments"]:
        badges.append(_badge(f"DROP_ARGS {len(record['dropped_arguments'])}", "wrong"))

    st.markdown(f"### `{_h(record['id'])}`", unsafe_allow_html=True)
    st.markdown(" ".join(badges), unsafe_allow_html=True)

    cols = st.columns(6)
    score = record.get("score")
    has_gold = bool(record.get("gold_available"))
    cols[0].metric("Score", f"{score:.2f}" if isinstance(score, (int, float)) else "n/a")
    cols[1].metric(
        "Hash",
        "✓" if hash_match is True else "✗" if hash_match is False else "—",
    )
    cols[2].metric("Missing", record["missing_count"] if has_gold else "n/a")
    cols[3].metric("Extra", record["extra_count"] if has_gold else "n/a")
    cols[4].metric("Wrong args", record["wrong_count"] if has_gold else "n/a")
    latency = record.get("latency")
    cols[5].metric(
        "Latency", f"{latency:.2f}s" if isinstance(latency, (int, float)) else "n/a"
    )

    source = record.get("pred_source") or "n/a"
    if isinstance(latency, (int, float)):
        st.caption(
            f"pred source: `{source}` · stop_reason `{record['stop_reason']}` · "
            f"asr {record.get('asr_time') or 0:.3f}s · "
            f"llm {record.get('llm_time') or 0:.3f}s · "
            f"total {latency:.3f}s"
        )
    else:
        st.caption(
            f"pred source: `{source}` · stop_reason `{record['stop_reason']}`"
        )
    for warning in record.get("warnings") or []:
        st.warning(warning)


def _render_history(history: Sequence[Mapping[str, Any]]) -> None:
    if not history:
        st.caption("Không có history trong context.")
        return
    st.markdown("#### History")
    for index, turn in enumerate(history):
        if not isinstance(turn, Mapping):
            continue
        role = str(turn.get("role") or "unknown")
        text = _normalize_text(
            turn.get("audio_text") or turn.get("text") or turn.get("content") or ""
        )
        st.markdown(
            f"**{index + 1}. {_h(role)}** — {_h(text) or '<i>(empty)</i>'}",
            unsafe_allow_html=True,
        )
        audio = turn.get("audio")
        if audio:
            st.caption(f"audio: `{audio}`")
        calls = _normalize_calls(turn.get("tool_calls"))
        results = turn.get("tool_results") or []
        if calls or results:
            st.caption(f"Tool calls / results · history #{index + 1}")
            st.json({"tool_calls": calls, "tool_results": results})


def _render_utterance_context(record: Mapping[str, Any], run_key: str) -> None:
    gold_text = record.get("audio_text") or ""
    asr_text = record.get("transcript") or ""
    token = _widget_token(run_key, record["id"])
    left, right = st.columns(2)
    with left:
        st.text_area(
            "Gold transcript / audio_text",
            value=gold_text,
            height=98,
            disabled=True,
            key=f"gold_text_{token}",
        )
    with right:
        st.text_area(
            "ASR transcript / trace.transcript",
            value=asr_text,
            height=98,
            disabled=True,
            key=f"asr_text_{token}",
        )
    if gold_text and asr_text:
        st.caption(f"Transcript token-F1: **{_token_f1(asr_text, gold_text):.3f}**")

    context = record.get("context") or {}
    history = record.get("history") or []
    with st.expander("Context & history", expanded=False):
        if context:
            profile = context.get("user_profile")
            if isinstance(profile, Mapping):
                st.markdown(
                    "**User profile:** "
                    + _h(
                        " · ".join(
                            f"{key}: {value}" for key, value in profile.items()
                        )
                    ),
                    unsafe_allow_html=True,
                )
            st.markdown(
                f"**Current time:** `{_h(context.get('current_time'))}`  "
                f"**Timezone:** `{_h(context.get('timezone'))}`"
            )
            installed = context.get("installed_apps")
            if isinstance(installed, Mapping):
                st.markdown(
                    "**Installed apps:** "
                    + _h(", ".join(str(key) for key in sorted(installed)))
                )
            st.json(context)
        else:
            st.caption("Không có context trong label.")
        _render_history(history)


def _call_status_html(
    status: str,
    pair_index: int | None,
    side: str,
) -> tuple[str, str]:
    if status == "matched":
        return _badge("✓ matched", "ok"), "lm-ok"
    if status == "wrong":
        target = f" → {'pred' if side == 'gold' else 'gold'} #{pair_index + 1}" if pair_index is not None else ""
        return _badge(f"≠ wrong args{target}", "wrong"), "lm-wrong"
    if status == "missing":
        return _badge("✗ missing", "bad"), "lm-bad"
    if status == "extra":
        return _badge("✗ extra", "bad"), "lm-bad"
    return _badge("— unscored", "na"), "lm-na"


def _call_table(
    calls: Sequence[Mapping[str, Any]],
    statuses: Mapping[int, str],
    pairs: Mapping[int, int],
    side: str,
) -> str:
    rows: list[str] = []
    classes: list[str] = []
    for index, call in enumerate(calls):
        status = statuses.get(index, "unscored")
        status_html, row_class = _call_status_html(status, pairs.get(index), side)
        rows.append(
            [
                str(index + 1),
                f"<code>{_h(call.get('name'))}</code>",
                f"<code>{_h(_short_json(call.get('arguments') or {}, 260))}</code>",
                status_html,
            ]
        )
        classes.append(row_class)
    return _html_table(
        ["#", "Tool", "Arguments", "Status"],
        rows,
        row_classes=classes,
        empty_text="∅ no calls",
    )


def _hash_block(
    label: str,
    value: str,
    match: bool | None,
) -> str:
    if not value:
        return (
            f'<div class="lm-hash lm-na"><b>{_h(label)}</b><br>'
            "<span class='lm-small'>n/a</span></div>"
        )
    if match is True:
        css = "lm-ok"
        note = "khớp"
    elif match is False:
        css = "lm-bad"
        note = "không khớp"
    else:
        css = "lm-na"
        note = "chưa có hash đối chiếu"
    return (
        f'<div class="lm-hash {css}"><b>{_h(label)}</b> · {_h(note)}<br>'
        f"<code>{_h(value)}</code></div>"
    )


def _render_diff(record: Mapping[str, Any]) -> None:
    gold_calls = record.get("gold_calls") or []
    pred_calls = record.get("pred_calls") or []
    compare = record.get("compare") or {}
    gold_status = compare.get("gold_status") or {}
    pred_status = compare.get("pred_status") or {}
    wrong_pred_to_gold = {pred: gold for pred, gold in compare.get("wrong") or []}
    wrong_gold_to_pred = {gold: pred for pred, gold in compare.get("wrong") or []}

    has_gold = bool(record.get("gold_available"))
    st.markdown("#### Gold vs Pred")
    if not has_gold:
        st.info(
            "Run này không có nhãn gold (public test hoặc thiếu labels); "
            "cột Gold để trống và các filter match không áp dụng."
        )
    elif not gold_calls:
        st.info("Gold là out-of-scope: 0 tool call.")
        if pred_calls:
            st.warning(
                f"Pred có {len(pred_calls)} call trên gold out-of-scope; "
                "các call này bị tính là extra."
            )
    elif record["hash_match"] is False:
        st.error("State hash không khớp giữa Gold và Pred.")
    elif record["hash_match"] is True:
        st.success("State hash khớp Gold.")

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Gold tool calls**")
        st.markdown(
            _call_table(gold_calls, gold_status, wrong_gold_to_pred, "gold"),
            unsafe_allow_html=True,
        )
        st.markdown(
            _hash_block("Gold state hash", record.get("gold_hash") or "", record["hash_match"]),
            unsafe_allow_html=True,
        )
        with st.expander("Full gold calls", expanded=False):
            st.json(gold_calls)

    with right:
        st.markdown("**Pred tool calls**")
        if has_gold:
            pred_render_status = pred_status
            pred_render_pairs = wrong_pred_to_gold
        else:
            pred_render_status = {index: "unscored" for index in range(len(pred_calls))}
            pred_render_pairs = {}
        st.markdown(
            _call_table(pred_calls, pred_render_status, pred_render_pairs, "pred"),
            unsafe_allow_html=True,
        )
        st.markdown(
            _hash_block("Pred state hash", record.get("pred_hash") or "", record["hash_match"]),
            unsafe_allow_html=True,
        )
        with st.expander("Full pred calls", expanded=False):
            st.json(pred_calls)

    matched = record.get("matched_total")
    extra = record.get("extra_count")
    gold_total = record.get("gold_total")
    score = record.get("score")
    score_text = f"{score:.2f}" if isinstance(score, (int, float)) else "n/a"
    st.caption(
        f"Eval per-sample: score={score_text} · "
        f"M={matched if matched is not None else '—'} · "
        f"U={extra if has_gold and extra is not None else '—'} · "
        f"G={gold_total if gold_total is not None else '—'} · "
        f"empty_gold={record.get('empty_gold')} · "
        f"gold_available={has_gold} · ask={record.get('gold_has_ask')}"
    )


# =============================================================================
# Trajectory
# =============================================================================
def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _turn_xml(turn: Mapping[str, Any]) -> str:
    for key in ("raw_response", "raw", "response"):
        raw = turn.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw

    parts: list[str] = []
    for call in turn.get("calls") or []:
        payload = {"name": call.get("name"), "arguments": call.get("arguments") or {}}
        parts.append(
            "<tool_call>\n"
            + json.dumps(payload, ensure_ascii=False, indent=2)
            + "\n</tool_call>"
        )
    if not parts:
        if turn.get("final"):
            parts.append(
                "<final>(final answer text is not stored in trace.jsonl)</final>"
            )
        else:
            parts.append("(trace không có tool call nào cho turn này)")
    return "\n".join(parts)


def _build_trajectory(trace: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if not isinstance(trace, Mapping):
        return []
    raw_turns = trace.get("turn_details") or []
    executed = [
        dict(call)
        for call in (trace.get("tool_calls") or [])
        if isinstance(call, Mapping)
    ]
    rejections = [
        dict(item)
        for item in (trace.get("rejected_calls") or [])
        if isinstance(item, Mapping)
    ]
    drops = [
        dict(item)
        for item in (trace.get("dropped_arguments") or [])
        if isinstance(item, Mapping)
    ]

    if not raw_turns:
        raw_turns = [
            {
                "turn": 1,
                "calls": [str(call.get("name") or "") for call in executed],
                "final": trace.get("stop_reason") == "final",
                "prompt_tokens": (trace.get("prompt_tokens") or [None])[0],
                "generated_tokens": (trace.get("generated_tokens") or [None])[0],
                "cache_hits": trace.get("cache_hits"),
            }
        ]

    trajectory: list[dict[str, Any]] = []
    cursor = 0
    for index, raw_turn in enumerate(raw_turns):
        if not isinstance(raw_turn, Mapping):
            continue
        turn_no = _as_int(raw_turn.get("turn"), index + 1)
        names = [
            str(name)
            for name in (raw_turn.get("calls") or [])
            if isinstance(name, str) and name
        ]
        turn_rejections = [
            item
            for item in rejections
            if _as_int(item.get("turn"), -1) == turn_no
        ]
        if not turn_rejections and isinstance(raw_turn.get("rejected"), list):
            turn_rejections = [
                dict(item)
                for item in raw_turn.get("rejected") or []
                if isinstance(item, Mapping)
            ]
        rejection_queue = list(turn_rejections)
        cache_hits = _as_int(raw_turn.get("cache_hits"), 0)
        executed_remaining = max(0, len(names) - len(turn_rejections) - cache_hits)

        calls: list[dict[str, Any]] = []
        executed_assigned = 0
        for name in names:
            rejection = next(
                (item for item in rejection_queue if item.get("tool") == name),
                None,
            )
            if rejection is not None:
                rejection_queue.remove(rejection)
                calls.append(
                    {
                        "name": name,
                        "arguments": rejection.get("arguments") or {},
                        "status": "rejected",
                        "rejection": rejection,
                    }
                )
                continue

            consume = (
                executed_assigned < executed_remaining
                and cursor < len(executed)
            )
            if consume and executed[cursor].get("name") == name:
                call = executed[cursor]
                calls.append(
                    {
                        "name": name,
                        "arguments": call.get("arguments") or {},
                        "status": "executed",
                        "exec_index": cursor,
                    }
                )
                cursor += 1
                executed_assigned += 1
                continue

            if cache_hits > 0:
                cache_hits -= 1
                calls.append(
                    {"name": name, "arguments": {}, "status": "cached"}
                )
                continue

            if consume:
                call = executed[cursor]
                calls.append(
                    {
                        "name": name,
                        "arguments": call.get("arguments") or {},
                        "status": "executed",
                        "exec_index": cursor,
                        "name_mismatch": call.get("name") != name,
                    }
                )
                cursor += 1
                executed_assigned += 1
                continue

            calls.append({"name": name, "arguments": {}, "status": "unknown"})

        turn_drops = [
            item for item in drops if _as_int(item.get("turn"), -1) == turn_no
        ]
        trajectory.append(
            {
                "turn": turn_no,
                "prompt_tokens": raw_turn.get("prompt_tokens"),
                "generated_tokens": raw_turn.get("generated_tokens"),
                "final": bool(raw_turn.get("final")),
                "cache_hits": _as_int(raw_turn.get("cache_hits"), 0),
                "context_trimmed": bool(raw_turn.get("context_trimmed")),
                "calls": calls,
                "dropped": turn_drops,
                "rejected": turn_rejections,
                "vllm_generate_seconds": raw_turn.get("vllm_generate_seconds"),
                "vllm_gpu_memory_utilization": raw_turn.get(
                    "vllm_gpu_memory_utilization"
                ),
                "vllm_max_model_len": raw_turn.get("vllm_max_model_len"),
                "raw_response": next(
                    (
                        str(raw_turn[key])
                        for key in ("raw_response", "raw", "response")
                        if isinstance(raw_turn.get(key), str)
                        and str(raw_turn.get(key)).strip()
                    ),
                    "",
                ),
            }
        )
    return trajectory


def _turn_calls_table(calls: Sequence[Mapping[str, Any]]) -> str:
    rows: list[list[str]] = []
    classes: list[str] = []
    for index, call in enumerate(calls):
        status = str(call.get("status") or "unknown")
        if status == "executed":
            status_html, row_class = _badge("✓ executed", "ok"), "lm-ok"
        elif status == "rejected":
            rejection = call.get("rejection") or {}
            stage = str(rejection.get("stage") or "validate")
            status_html, row_class = _badge(f"⛔ {stage}", "bad"), "lm-bad"
        elif status == "cached":
            status_html, row_class = _badge("↺ cache", "na"), "lm-na"
        else:
            status_html, row_class = _badge("? unknown", "na"), "lm-na"
        rows.append(
            [
                str(index + 1),
                f"<code>{_h(call.get('name'))}</code>",
                f"<code>{_h(_short_json(call.get('arguments') or {}, 260))}</code>",
                status_html,
            ]
        )
        classes.append(row_class)
    return _html_table(
        ["#", "Call", "Arguments", "Trace status"],
        rows,
        row_classes=classes,
        empty_text="∅ no call",
    )


def _gold_observation(
    record: Mapping[str, Any],
    call: Mapping[str, Any],
    fuzzy_map: Mapping[str, set[str]],
) -> dict[str, Any] | None:
    raw_label = (record.get("raw") or {}).get("label") or {}
    payload = raw_label.get("label") if isinstance(raw_label, Mapping) else {}
    if not isinstance(payload, Mapping):
        return None
    gold_calls = _normalize_calls(payload.get("tool_calls"))
    results = payload.get("tool_results") or []
    for index, gold_call in enumerate(gold_calls):
        if _calls_compatible(
            {
                "name": call.get("name"),
                "arguments": call.get("arguments") or {},
            },
            gold_call,
            fuzzy_map,
        ):
            if index < len(results):
                return {
                    "source": "gold label tool_results (không phải observation của pred)",
                    "result": results[index],
                }
    return None


def _render_trajectory(
    record: Mapping[str, Any],
    *,
    replay: Mapping[str, Any] | None,
    replay_enabled: bool,
    fuzzy_map: Mapping[str, set[str]],
) -> None:
    trace = (record.get("raw") or {}).get("trace") or {}
    st.markdown("#### ReAct trajectory")
    if not trace:
        st.info("Run không có trace.jsonl; chỉ xem được calls trong submission/eval.")
        return

    if replay_enabled:
        if replay is None:
            st.caption("Không có executed call nào để replay.")
        elif replay.get("ok"):
            st.caption(
                f"Tool observations: replay read-only bằng `zaic_tools` "
                f"({_h(replay.get('split_root'))})."
            )
        else:
            st.warning(f"Không replay được observation: {replay.get('error')}")
    else:
        st.caption(
            "Replay observation đang tắt; UI dùng `tool_results` trong nhãn gold "
            "nếu có, ngược lại báo không ghi nhận."
        )

    replay_results = (
        list(replay.get("results") or [])
        if isinstance(replay, Mapping) and replay.get("ok")
        else []
    )
    trajectory = _build_trajectory(trace)
    if not trajectory:
        st.info("Trace không có `turn_details`; không dựng được trajectory.")
        with st.expander("Trace JSON", expanded=False):
            st.json(trace)
        return

    obs_by_name: dict[str, Any] = {}
    for turn in trajectory:
        calls = turn.get("calls") or []
        has_guard = bool(turn.get("dropped")) or any(
            call.get("status") == "rejected" for call in calls
        )
        header = (
            f"Turn {turn['turn']} · {len(calls)} call(s) · "
            f"{turn.get('prompt_tokens') if turn.get('prompt_tokens') is not None else '?'} prompt tokens"
        )
        if turn.get("final"):
            header += " · final"
        if has_guard:
            header += " · guard event"
        with st.expander(header, expanded=(turn["turn"] == 1 or has_guard)):
            cols = st.columns(5)
            cols[0].metric(
                "Prompt tokens",
                turn.get("prompt_tokens")
                if turn.get("prompt_tokens") is not None
                else "—",
            )
            cols[1].metric(
                "Generated",
                turn.get("generated_tokens")
                if turn.get("generated_tokens") is not None
                else "—",
            )
            generate_seconds = turn.get("vllm_generate_seconds")
            cols[2].metric(
                "vLLM sec",
                f"{float(generate_seconds):.3f}"
                if isinstance(generate_seconds, (int, float))
                else "—",
            )
            cols[3].metric("Cache hits", turn.get("cache_hits") or 0)
            cols[4].metric(
                "Context trim", "yes" if turn.get("context_trimmed") else "no"
            )

            st.markdown("**LLM raw response (XML)**")
            st.code(_turn_xml(turn), language="xml")
            if not turn.get("raw_response"):
                st.caption(
                    "Trace hiện tại không lưu raw text; XML được dựng lại từ parsed "
                    "calls. Guard có thể đã bỏ argument trước khi execute (xem cảnh báo)."
                )

            st.markdown(_turn_calls_table(calls), unsafe_allow_html=True)

            for drop in turn.get("dropped") or []:
                st.warning(
                    "DROP_ARGS · "
                    f"`{drop.get('tool')}` · `{drop.get('key')}` = "
                    f"`{_short_json(drop.get('value'), 120)}` — "
                    f"{drop.get('reason') or 'optional argument removed'}"
                )
            for call in calls:
                if call.get("status") != "rejected":
                    continue
                rejection = call.get("rejection") or {}
                st.error(
                    f"Guard reject · `{call.get('name')}` · "
                    f"stage=`{rejection.get('stage') or 'validate'}` — "
                    f"{rejection.get('reason') or 'rejected before env.call()'}"
                )

            if calls:
                st.markdown("**Tool observations**")
            for index, call in enumerate(calls):
                status = call.get("status")
                name = str(call.get("name") or "")
                observation: dict[str, Any]
                if status == "rejected":
                    rejection = call.get("rejection") or {}
                    observation = {
                        "source": "guard (không execute)",
                        "executed": False,
                        "stage": rejection.get("stage"),
                        "reason": rejection.get("reason"),
                        "arguments": call.get("arguments"),
                    }
                elif status == "executed":
                    exec_index = call.get("exec_index")
                    if (
                        isinstance(exec_index, int)
                        and 0 <= exec_index < len(replay_results)
                    ):
                        observation = {
                            "source": "replay zaic_tools",
                            "result": replay_results[exec_index],
                        }
                        obs_by_name[name] = observation
                    else:
                        fallback = _gold_observation(record, call, fuzzy_map)
                        observation = fallback or {
                            "source": "not recorded",
                            "note": (
                                "trace.jsonl không lưu observation; bật "
                                "Replay tool observations hoặc dùng run có tool_results."
                            ),
                        }
                        if fallback is not None:
                            obs_by_name[name] = fallback
                elif status == "cached":
                    observation = {
                        "source": "cache",
                        "cached": True,
                        "note": "Call lặp được cache; trace không lưu payload.",
                        "previous_observation": obs_by_name.get(name),
                    }
                else:
                    observation = {
                        "source": "unknown",
                        "note": "Không khớp được call này với trace.tool_calls.",
                        "arguments": call.get("arguments"),
                    }
                st.markdown(
                    f"**Observation · #{index + 1}** `{_h(name)}` · {_h(status)}",
                    unsafe_allow_html=True,
                )
                st.json(observation)

    st.caption(
        f"Trace summary: stop_reason=`{trace.get('stop_reason')}` · "
        f"tool_calls={len(trace.get('tool_calls') or [])} · "
        f"rejected={len(trace.get('rejected_calls') or [])} · "
        f"dropped_args={len(trace.get('dropped_arguments') or [])} · "
        f"cache_hits={trace.get('cache_hits')} · "
        f"context_trimmed={trace.get('context_trimmed')}"
    )


def _render_raw_artifacts(record: Mapping[str, Any]) -> None:
    raw = record.get("raw") or {}
    with st.expander("Raw artifacts (JSON)", expanded=False):
        tabs = st.tabs(["Trace", "Submission", "Eval", "Label"])
        values = [
            raw.get("trace"),
            raw.get("submission"),
            raw.get("eval"),
            raw.get("label"),
        ]
        for tab, value in zip(tabs, values):
            with tab:
                if value:
                    st.json(value)
                else:
                    st.caption("Không có artifact này.")


# =============================================================================
# Main app
# =============================================================================
def _domain_counts(records: Sequence[Mapping[str, Any]]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for record in records:
        apps = record.get("call_apps") or record.get("installed_apps") or []
        for app in apps:
            counts[str(app)] += 1
    return counts


def _domain_matches(record: Mapping[str, Any], domain: str) -> bool:
    if domain == "all":
        return True
    if domain == "out_of_scope":
        return bool(record.get("is_out_of_scope"))
    if domain in (record.get("call_apps") or []):
        return True
    if not record.get("call_apps") and domain in (record.get("installed_apps") or []):
        return True
    return False


def _matches_error_filters(record: Mapping[str, Any], active: set[str]) -> bool:
    if not active:
        return True
    if "State Mismatch" in active and record.get("hash_match") is not False:
        return False
    if "Has Missing Calls" in active and int(record.get("missing_count") or 0) <= 0:
        return False
    if "Has Extra Calls" in active and int(record.get("extra_count") or 0) <= 0:
        return False
    if "Has Wrong Args" in active and int(record.get("wrong_count") or 0) <= 0:
        return False
    if "Has Guard Rejections" in active and not record.get("guard_rejections"):
        return False
    return True


def _sample_option(record: Mapping[str, Any]) -> str:
    text = _normalize_text(record.get("transcript"))
    if len(text) > 72:
        text = text[:69] + "…"
    flags: list[str] = []
    if record.get("hash_match") is False:
        flags.append("hash✗")
    if int(record.get("missing_count") or 0):
        flags.append("missing")
    if int(record.get("extra_count") or 0):
        flags.append("extra")
    if int(record.get("wrong_count") or 0):
        flags.append("wrong")
    if record.get("guard_rejections"):
        flags.append("guard")
    suffix = f" [{'/'.join(flags)}]" if flags else ""
    return f"{record['id']} · {text}{suffix}" if text else f"{record['id']}{suffix}"


def main() -> None:
    st.set_page_config(
        page_title="LifeMate Trace Inspector",
        page_icon="🔎",
        layout="wide",
    )
    st.markdown(CSS, unsafe_allow_html=True)

    runs = discover_runs()
    if not runs:
        st.title("🔎 LifeMate Trace Inspector")
        st.error(
            "Không tìm thấy artifact trong `outputs/`. Cần ít nhất một trong "
            "`trace*.jsonl`, `submission*.jsonl` hoặc `eval*.json`."
        )
        st.stop()

    st.sidebar.title("🔎 LifeMate Inspector")
    run_keys = [str(run["key"]) for run in runs]
    run_labels = {str(run["key"]): str(run["label"]) for run in runs}
    selected_key = st.sidebar.selectbox(
        "Run / Experiment",
        options=run_keys,
        format_func=lambda key: run_labels.get(str(key), str(key)),
        index=0,
    )
    if st.sidebar.button("🔄 Refresh artifacts", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    run = next(item for item in runs if str(item["key"]) == str(selected_key))

    records, meta = build_snapshot(
        str(run.get("trace") or ""),
        str(run.get("submission") or ""),
        str(run.get("eval") or ""),
        str(run.get("key") or ""),
    )

    if not records:
        st.title("🔎 LifeMate Trace Inspector")
        st.error(
            "Run đã chọn không có sample nào đọc được. Kiểm tra lại trace/eval "
            "hoặc chọn run khác."
        )
        with st.expander("Run metadata", expanded=True):
            st.json(meta)
        st.stop()

    has_gold = bool(meta.get("has_gold"))
    domain_counts = _domain_counts(records)
    domains = sorted(domain_counts)
    domain_options = ["all", "out_of_scope", *domains]

    st.sidebar.markdown("### Filters")
    selected_errors = st.sidebar.multiselect(
        "Lọc theo lỗi",
        options=ERROR_FILTERS,
        default=["All"],
        help=(
            "Missing/Extra dùng định nghĩa eval (G−M / U), gồm cả cặp wrong-args. "
            "Wrong Args là cặp cùng tool nhưng argument khác. Has Guard Rejections "
            "đếm rejected_calls; DROP_ARGS hiển thị riêng trong trajectory."
        ),
    )
    active_errors = {
        item for item in selected_errors if item and item != "All"
    }
    if "All" in selected_errors or not selected_errors:
        active_errors = set()

    domain = st.sidebar.selectbox(
        "App Domain",
        options=domain_options,
        format_func=lambda item: (
            item
            if item in {"all", "out_of_scope"}
            else f"{item} ({domain_counts.get(item, 0)})"
        ),
        key=f"domain_{_widget_token(run['key'])}",
    )
    query = st.sidebar.text_input("Tìm theo sample_id", value="", placeholder="public_0002")
    replay_enabled = st.sidebar.checkbox(
        "Replay tool observations",
        value=True,
        help=(
            "Chạy lại các call đã execute trên một ToolEnv read-only của split. "
            "Tắt nếu không cần observation hoặc không có zaic_tools."
        ),
    )
    if not has_gold and active_errors & GOLD_DEPENDENT_FILTERS:
        st.sidebar.warning(
            "Run này không có nhãn gold; các filter match (State/Missing/Extra/"
            "Wrong Args) sẽ không tìm thấy sample."
        )

    filtered: list[dict[str, Any]] = []
    for record in records:
        if query and query.strip().lower() not in str(record["id"]).lower():
            continue
        if not _domain_matches(record, domain):
            continue
        if not _matches_error_filters(record, active_errors):
            continue
        filtered.append(record)

    st.sidebar.caption(f"**{len(filtered)} / {len(records)}** sample khớp filter")
    with st.sidebar.expander("Run artifacts", expanded=False):
        st.code(
            "\n".join(
                [
                    f"trace      : {meta.get('trace') or '—'}",
                    f"submission : {meta.get('submission') or '—'}",
                    f"eval       : {meta.get('eval') or '—'}",
                    f"labels     : {meta.get('labels') or '—'}",
                    f"split      : {meta.get('split')}",
                    f"catalog    : {meta.get('catalog') or '—'}",
                ]
            ),
            language="text",
        )
        if meta.get("errors"):
            st.warning("Một số sample lỗi khi join: " + ", ".join(meta["errors"][:5]))
        if meta.get("compare_mismatches"):
            st.caption(
                f"{meta['compare_mismatches']} sample có matching UI khác eval "
                "(kiểm tra fuzzy/catalog)."
            )

    st.title("🔎 LifeMate Trace Inspector")
    st.markdown(
        f"<span class='lm-kicker'>Run <code>{_h(selected_key)}</code> · "
        f"split <code>{_h(meta.get('split'))}</code> · "
        f"{len(records)} sample · "
        f"{'gold labels' if has_gold else 'no gold (public/eval-only)'}</span>",
        unsafe_allow_html=True,
    )
    if meta.get("trace_rows") == 0:
        st.warning("Run không có trace.jsonl; trajectory sẽ trống.")
    if meta.get("eval_missing_ids"):
        st.warning(
            f"Eval report có {len(meta['eval_missing_ids'])} label ID không có "
            "prediction; các chỉ số chỉ tính phần overlap."
        )
    if meta.get("eval_extra_ids"):
        st.warning(
            f"Eval report có {len(meta['eval_extra_ids'])} prediction ID không "
            "có trong labels."
        )
    if meta.get("errors"):
        st.warning(
            f"{len(meta['errors'])} sample không join được. "
            + "; ".join(meta["errors"][:3])
        )

    _render_summary(records, meta)
    _render_sample_list(filtered)

    if not filtered:
        st.info("Không có sample nào khớp bộ lọc hiện tại.")
        st.stop()

    sample_ids = [str(record["id"]) for record in filtered]
    labels_by_id = {str(record["id"]): record for record in filtered}
    selected_id = st.selectbox(
        "Sample",
        options=sample_ids,
        format_func=lambda sample_id: _sample_option(labels_by_id[sample_id]),
        # Re-key when the filtered ID set changes; this avoids a stale widget
        # value when the user switches runs/filters.
        key=f"sample_{_widget_token(run['key'], *sample_ids)}",
    )
    record = labels_by_id[str(selected_id)]

    _render_sample_header(record)
    _render_utterance_context(record, str(run["key"]))
    _render_diff(record)

    trace_calls = (record.get("raw") or {}).get("trace", {}).get("tool_calls") or []
    if not trace_calls:
        trace_calls = record.get("pred_calls") or []
    replay = None
    if replay_enabled and trace_calls:
        dataset_root = str(meta.get("dataset_root") or "")
        split = str(meta.get("split") or "")
        if dataset_root and split:
            replay = replay_observations(
                dataset_root,
                split,
                str(record["id"]),
                json.dumps(trace_calls, ensure_ascii=False, sort_keys=True),
            )
        else:
            replay = {
                "ok": False,
                "error": "Không xác định được dataset_root/split.",
            }

    fuzzy_map = {
        str(name): set(keys)
        for name, keys in (meta.get("fuzzy_map") or {}).items()
    }
    _render_trajectory(
        record,
        replay=replay,
        replay_enabled=replay_enabled,
        fuzzy_map=fuzzy_map,
    )
    _render_raw_artifacts(record)


if __name__ == "__main__":
    main()
