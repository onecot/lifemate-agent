#!/usr/bin/env python3
"""Build a self-contained HTML inspector for LifeMate trace / evaluation runs.

The page follows the lightweight pattern used in ``hienpd``: Python joins the
artefacts and computes statistics, while a small vanilla-JS view renders cards,
filters and pagination.  Unlike the reference pages, the JSON payload is
embedded directly in the generated HTML, so the result opens with ``file://``
and needs no HTTP server.

Typical use::

    python scripts/make_ui.py \
        --trace outputs/trace_public_v4_vllm.jsonl \
        --submission submission_public_v4_vllm.jsonl \
        --split-file ../Dataset/public_test/public_test.jsonl \
        --out reports/ui/inspect.html

Only writes inside ``tanlm/`` (the output path is checked).  Inputs are read
only.  No third-party dependency is required.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence
from urllib.parse import quote

# ``scripts/make_ui.py`` -> ``tanlm/``.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_REL = "reports/ui/inspect.html"
DEFAULT_OUT = PROJECT_ROOT / DEFAULT_OUT_REL
PAGE_SIZE = 40

# Keep the three competition reasons first even when their count is zero.
STOP_ORDER = ("final", "repeated", "max_turns")


# ---------------------------------------------------------------------------
# Input helpers
# ---------------------------------------------------------------------------
def _resolve_input(value: str | Path) -> Path:
    """Resolve an input path from cwd first, then from ``tanlm/``.

    This makes both ``python scripts/make_ui.py --trace outputs/...`` (run from
    ``tanlm/``) and the same command run from the repository root work.
    """

    path = Path(value).expanduser()
    if path.is_absolute():
        return Path(os.path.abspath(path))
    cwd_path = Path.cwd() / path
    if cwd_path.exists():
        return Path(os.path.abspath(cwd_path))
    return Path(os.path.abspath(PROJECT_ROOT / path))


def _resolve_output(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    return Path(os.path.abspath(path))


def _ensure_inside_project(path: Path) -> None:
    """Refuse to write outside ``tanlm/`` (the task's safety boundary)."""

    try:
        path.resolve().relative_to(PROJECT_ROOT.resolve())
    except ValueError as exc:
        raise SystemExit(
            f"Refusing to write outside {PROJECT_ROOT}: {path}\n"
            "Choose an --out path under tanlm/reports/ui/."
        ) from exc


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                item = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise SystemExit(
                    f"{path}:{line_number}: invalid JSON ({exc.msg})"
                ) from exc
            if not isinstance(item, dict):
                raise SystemExit(
                    f"{path}:{line_number}: expected a JSON object, got "
                    f"{type(item).__name__}"
                )
            rows.append(item)
    return rows


def _read_records(path: Path) -> list[dict[str, Any]]:
    """Read JSONL, or a JSON array/object for convenience."""

    if path.suffix.lower() == ".json":
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path}: invalid JSON ({exc.msg})") from exc
        if isinstance(value, list):
            if not all(isinstance(item, dict) for item in value):
                raise SystemExit(f"{path}: expected a JSON array of objects")
            return list(value)
        if isinstance(value, dict):
            for key in ("rows", "samples", "data"):
                rows = value.get(key)
                if isinstance(rows, list) and all(isinstance(item, dict) for item in rows):
                    return list(rows)
        raise SystemExit(
            f"{path}: expected a JSON array, or an object with rows/samples/data"
        )
    return _read_jsonl(path)


def _load_eval(path: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Load ``eval.json`` (summary + per-sample score/hash/gold calls)."""

    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{path}: invalid JSON ({exc.msg})") from exc
    if not isinstance(value, dict):
        raise SystemExit(f"{path}: expected a JSON object")
    samples = value.get("samples")
    if not isinstance(samples, list):
        raise SystemExit(f"{path}: missing 'samples' list")
    summary = value.get("summary")
    if not isinstance(summary, dict):
        summary = {}
    index = _index_records(
        [row for row in samples if isinstance(row, dict)],
        label=str(path),
    )
    return index, summary


def _index_records(
    rows: Sequence[dict[str, Any]],
    *,
    label: str,
) -> dict[str, dict[str, Any]]:
    """Index rows by id; duplicate ids keep the last row and print a warning."""

    index: dict[str, dict[str, Any]] = {}
    duplicates = 0
    for row in rows:
        sample_id = str(row.get("id") or "").strip()
        if not sample_id:
            continue
        if sample_id in index:
            duplicates += 1
        index[sample_id] = row
    if duplicates:
        print(
            f"Warning: {label} contains {duplicates} duplicate id(s); "
            "the last row wins.",
            file=sys.stderr,
        )
    return index


# ---------------------------------------------------------------------------
# Normalisation
# ---------------------------------------------------------------------------
def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if number == number else default  # reject NaN


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _first_value(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping:
            value = mapping[key]
            if value is not None and value != "":
                return value
    return None


def _first_text(mapping: Mapping[str, Any], *keys: str) -> str:
    value = _first_value(mapping, *keys)
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _normalise_calls(value: Any) -> list[dict[str, Any]]:
    """Return ``[{name, arguments, ...}]`` from strings or dicts."""

    calls: list[dict[str, Any]] = []
    for item in _as_list(value):
        if isinstance(item, str):
            calls.append({"name": item, "arguments": {}})
            continue
        if not isinstance(item, dict):
            continue
        name = item.get("name") or item.get("tool") or item.get("function")
        if isinstance(name, dict):
            name = name.get("name")
        name = str(name or "").strip()
        if not name:
            continue
        call: dict[str, Any] = {
            "name": name,
            "arguments": item.get("arguments") or item.get("args") or {},
        }
        # Preserve optional result fields when a trace already carries them.
        for key in ("result", "res", "ok", "error"):
            if key in item:
                call[key] = item[key]
        calls.append(call)
    return calls


def _normalise_turn_calls(value: Any) -> list[dict[str, Any]]:
    """Turn-detail calls are usually only names; keep optional arguments."""

    calls = _normalise_calls(value)
    if calls:
        return calls
    # A few traces store calls as ``{"name": ..., "arguments": ...}`` under
    # ``proposed_calls``; handled by _normalise_calls above.  Fall back to
    # plain names if a caller passed a comma-separated string.
    if isinstance(value, str) and value.strip():
        return [{"name": part.strip(), "arguments": {}} for part in value.split(",") if part.strip()]
    return []


def _transcript(row: Mapping[str, Any], split: Mapping[str, Any] | None) -> tuple[str, str]:
    value = row.get("transcript")
    if value is None:
        value = row.get("text")
    if isinstance(value, list):
        text = "\n".join(str(item) for item in value if item is not None)
    elif value is None:
        text = ""
    else:
        text = str(value)
    if text.strip():
        return text.strip(), "trace"
    if split:
        audio_text = split.get("audio_text")
        if isinstance(audio_text, str) and audio_text.strip():
            return audio_text.strip(), "split.audio_text"
        for item in _as_list(split.get("history")):
            if isinstance(item, dict) and item.get("role") == "user":
                for key in ("text", "audio_text"):
                    candidate = item.get(key)
                    if isinstance(candidate, str) and candidate.strip():
                        return candidate.strip(), "split.history"
    return "", ""


def _context_apps(context: Mapping[str, Any] | None) -> list[str]:
    if not isinstance(context, dict):
        return []
    installed = context.get("installed_apps")
    if isinstance(installed, dict):
        return [str(key) for key in installed]
    if isinstance(installed, list):
        apps: list[str] = []
        for item in installed:
            if isinstance(item, str):
                apps.append(item)
            elif isinstance(item, dict):
                name = item.get("name") or item.get("app") or item.get("id")
                if name:
                    apps.append(str(name))
        return apps
    return []


def _tool_domain(name: str) -> str:
    return name.split(".", 1)[0] if "." in name else name


def _audio_path(
    audio_value: Any,
    split_path: Path | None,
    sample_id: str,
) -> Path | None:
    """Return the expected audio path; do not stat it.

    The dataset lives on NFS, where one ``is_file()`` call can cost ~0.1–0.3 s;
    checking every clip would add minutes to page generation.  Audio URLs are
    therefore built lexically.  If a file is absent, the browser player simply
    shows an error and the card still displays the path.
    """

    if not audio_value:
        return None
    relative = Path(str(audio_value))
    if split_path is not None:
        return split_path.parent / relative
    dataset_root = PROJECT_ROOT.parent / "Dataset"
    split_name = "public_test" if str(sample_id).startswith("public_") else "train"
    return dataset_root / split_name / relative


def _audio_url(audio_path: Path | None, out_dir: Path | None) -> str:
    """URL relative to the generated HTML, so file:// and repo-root HTTP work."""

    if audio_path is None or out_dir is None:
        return ""
    try:
        relative = os.path.relpath(audio_path, out_dir)
    except ValueError:
        return ""
    return quote(relative.replace(os.sep, "/"), safe="/")


def _audio_entry(
    audio_value: Any,
    split_path: Path | None,
    sample_id: str,
    out_dir: Path | None,
) -> dict[str, Any]:
    path = _audio_path(audio_value, split_path, sample_id)
    return {
        "path": str(audio_value or ""),
        "url": _audio_url(path, out_dir),
        # Kept for the UI/data schema; it means "a path was supplied", not
        # "the file was stat'ed successfully".
        "exists": path is not None,
    }


def _enrich_history(
    history: Any,
    split_path: Path | None,
    sample_id: str,
    out_dir: Path | None,
) -> list[Any]:
    enriched: list[Any] = []
    for item in _as_list(history):
        if not isinstance(item, dict):
            enriched.append(item)
            continue
        copy = dict(item)
        audio = item.get("audio")
        if audio:
            audio_data = _audio_entry(audio, split_path, sample_id, out_dir)
            copy["audio_path"] = audio_data["path"]
            copy["audio_url"] = audio_data["url"]
            copy["audio_exists"] = audio_data["exists"]
        enriched.append(copy)
    return enriched


def _eval_payload(row: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(row, Mapping):
        return None
    gold_calls = _normalise_calls(row.get("gold_calls"))
    pred_calls = _normalise_calls(row.get("pred_calls"))
    submitted_hash = str(row.get("submitted_hash") or "")
    gold_hash = str(row.get("gold_hash") or "")
    hash_match = row.get("hash_match")
    if hash_match is None and submitted_hash and gold_hash:
        hash_match = submitted_hash == gold_hash
    return {
        "score": round(_as_float(row.get("score")), 4),
        "hash_match": bool(hash_match),
        "gold_hash": gold_hash,
        "submitted_hash": submitted_hash,
        "M": _as_int(row.get("M")),
        "U": _as_int(row.get("U")),
        "G": _as_int(row.get("G")),
        "P": row.get("P"),
        "R": row.get("R"),
        "empty_gold": bool(row.get("empty_gold")),
        "empty_correct": bool(row.get("empty_correct")),
        "gold_has_ask": bool(row.get("gold_has_ask")),
        "ask_matched": bool(row.get("ask_matched")),
        "pred_calls": pred_calls,
        "gold_calls": gold_calls,
        "error": str(row.get("error") or ""),
    }


def _turn_rows(
    row: Mapping[str, Any],
    prompt_tokens: Sequence[Any],
    generated_tokens: Sequence[Any],
) -> list[dict[str, Any]]:
    """Build the UI turn list from turn_details, raw turns, or token arrays."""

    raw_details = row.get("turn_details")
    details: list[dict[str, Any]] = []
    if isinstance(raw_details, list) and raw_details:
        for index, detail in enumerate(raw_details):
            if not isinstance(detail, dict):
                continue
            turn_prompt = _first_value(detail, "prompt_tokens", "in_tokens")
            turn_generated = _first_value(detail, "generated_tokens", "out_tokens")
            if turn_prompt is None and index < len(prompt_tokens):
                turn_prompt = prompt_tokens[index]
            if turn_generated is None and index < len(generated_tokens):
                turn_generated = generated_tokens[index]
            calls = _normalise_turn_calls(
                detail.get("calls")
                if detail.get("calls") is not None
                else detail.get("proposed_calls")
            )
            rejected = _as_list(detail.get("rejected"))
            raw = _first_text(
                detail,
                "raw",
                "out",
                "say",
                "text",
                "model_output",
                "response",
                "content",
            )
            seconds = _first_value(
                detail,
                "vllm_generate_seconds",
                "seconds",
                "gen_seconds",
                "latency",
            )
            details.append(
                {
                    "turn": _as_int(detail.get("turn"), index + 1),
                    "prompt_tokens": _as_int(turn_prompt) if turn_prompt is not None else None,
                    "generated_tokens": _as_int(turn_generated) if turn_generated is not None else None,
                    "raw": raw,
                    "calls": calls,
                    "rejected": [item for item in rejected if isinstance(item, dict)],
                    "final": bool(detail.get("final")),
                    "seconds": round(_as_float(seconds), 4) if seconds is not None else None,
                    "cache_hits": _as_int(detail.get("cache_hits")),
                }
            )

    # hienpd-style raw turns: [{in_tokens, out, stop}] -- useful when the
    # inspector is pointed at a trace produced by another pipeline.
    if not details:
        raw_turns = row.get("turns")
        if isinstance(raw_turns, list):
            for index, detail in enumerate(raw_turns):
                if not isinstance(detail, dict):
                    continue
                if "stop" in detail:
                    details.append(
                        {
                            "turn": index + 1,
                            "prompt_tokens": None,
                            "generated_tokens": None,
                            "raw": "",
                            "calls": [],
                            "rejected": [],
                            "final": False,
                            "seconds": None,
                            "cache_hits": 0,
                            "stop": detail.get("stop"),
                        }
                    )
                    continue
                calls = _normalise_turn_calls(detail.get("calls"))
                details.append(
                    {
                        "turn": index + 1,
                        "prompt_tokens": _as_int(detail.get("in_tokens")) if "in_tokens" in detail else None,
                        "generated_tokens": _as_int(detail.get("out_tokens")) if "out_tokens" in detail else None,
                        "raw": _first_text(detail, "raw", "out", "say", "text"),
                        "calls": calls,
                        "rejected": [],
                        "final": False,
                        "seconds": None,
                        "cache_hits": 0,
                    }
                )

    # Last resort: token arrays without per-turn metadata.
    if not details and (prompt_tokens or generated_tokens):
        count = max(len(prompt_tokens), len(generated_tokens))
        for index in range(count):
            details.append(
                {
                    "turn": index + 1,
                    "prompt_tokens": _as_int(prompt_tokens[index]) if index < len(prompt_tokens) else None,
                    "generated_tokens": _as_int(generated_tokens[index]) if index < len(generated_tokens) else None,
                    "raw": "",
                    "calls": [],
                    "rejected": [],
                    "final": False,
                    "seconds": None,
                    "cache_hits": 0,
                }
            )

    return details


def _submission_payload(
    submission: Mapping[str, Any] | None,
    trace_calls: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    if submission is None:
        return None
    calls = _normalise_calls(submission.get("tool_calls"))
    trace_key = json.dumps(trace_calls, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    sub_key = json.dumps(calls, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {
        "id": str(submission.get("id") or ""),
        "state_hash": str(submission.get("state_hash") or ""),
        "tool_calls": calls,
        "calls_equal": trace_key == sub_key,
    }


def _state_status(trace_hash: str, submission: Mapping[str, Any] | None) -> str:
    if submission is None:
        return "missing_submission"
    sub_hash = str(submission.get("state_hash") or "")
    if not trace_hash and not sub_hash:
        return "no_hash"
    if not trace_hash:
        return "missing_trace_hash"
    if not sub_hash:
        return "missing_submission_hash"
    return "match" if trace_hash == sub_hash else "mismatch"


# ---------------------------------------------------------------------------
# Row construction
# ---------------------------------------------------------------------------
def build_rows(
    trace_rows: Sequence[dict[str, Any]],
    submission_by_id: Mapping[str, dict[str, Any]],
    split_by_id: Mapping[str, dict[str, Any]],
    *,
    eval_by_id: Mapping[str, dict[str, Any]] | None = None,
    split_path: Path | None = None,
    out_dir: Path | None = None,
) -> list[dict[str, Any]]:
    eval_by_id = eval_by_id or {}
    rows: list[dict[str, Any]] = []
    for index, source in enumerate(trace_rows):
        sample_id = str(source.get("id") or f"sample_{index + 1}")
        split = split_by_id.get(sample_id)

        transcript, transcript_source = _transcript(source, split)
        prompt_tokens = _as_list(source.get("prompt_tokens"))
        generated_tokens = _as_list(source.get("generated_tokens"))
        turns = _turn_rows(source, prompt_tokens, generated_tokens)

        calls = _normalise_calls(
            source.get("tool_calls") or source.get("executed_calls")
        )
        rejected = [item for item in _as_list(source.get("rejected_calls")) if isinstance(item, dict)]
        dropped = [item for item in _as_list(source.get("dropped_arguments")) if isinstance(item, dict)]

        context = split.get("context") if isinstance(split, dict) else None
        history = _enrich_history(
            split.get("history") if isinstance(split, dict) else [],
            split_path,
            sample_id,
            out_dir,
        )
        label = split.get("label") if isinstance(split, dict) else None
        gold_calls: list[dict[str, Any]] = []
        has_label = False
        if isinstance(label, dict):
            has_label = True
            gold_calls = _normalise_calls(label.get("tool_calls"))
        elif isinstance(label, list):
            has_label = True
            gold_calls = _normalise_calls(label)
        # Evaluation JSON rows often expose gold_calls at the top level.
        if not has_label and isinstance(split, dict):
            split_gold = split.get("gold_calls") or split.get("gold")
            if split_gold:
                has_label = True
                gold_calls = _normalise_calls(split_gold)
        # hienpd-style traces can carry the gold calls directly.
        if not has_label:
            trace_gold = source.get("gold") or source.get("gold_calls")
            if trace_gold:
                has_label = True
                gold_calls = _normalise_calls(trace_gold)

        eval_data = _eval_payload(eval_by_id.get(sample_id))
        if eval_data is not None:
            has_label = True
            if eval_data["gold_calls"]:
                gold_calls = eval_data["gold_calls"]
        gold_status = "unavailable"
        if eval_data is not None:
            if not eval_data["gold_hash"]:
                gold_status = "unavailable"
            elif eval_data["hash_match"]:
                gold_status = "match"
            else:
                gold_status = "mismatch"

        trace_hash = str(source.get("state_hash") or "")
        submission = submission_by_id.get(sample_id)
        submission_data = _submission_payload(submission, calls)
        state_status = _state_status(trace_hash, submission)
        audio_data = _audio_entry(
            split.get("audio") if isinstance(split, dict) else "",
            split_path,
            sample_id,
            out_dir,
        )

        app_domains = set(_context_apps(context if isinstance(context, dict) else None))
        for key in ("app_domain", "app_domains", "apps"):
            for value in _as_list(source.get(key)):
                if isinstance(value, str) and value.strip():
                    app_domains.add(value.strip())
        for call in calls:
            app_domains.add(_tool_domain(call["name"]))
        for rejection in rejected:
            tool = rejection.get("tool") or rejection.get("name")
            if tool:
                app_domains.add(_tool_domain(str(tool)))
        for item in dropped:
            tool = item.get("tool") or item.get("name")
            if tool:
                app_domains.add(_tool_domain(str(tool)))
        if submission_data:
            for call in submission_data["tool_calls"]:
                app_domains.add(_tool_domain(call["name"]))

        tools = {call["name"] for call in calls}
        tools.update(str(item.get("tool") or "") for item in rejected if item.get("tool"))
        tools.update(str(item.get("tool") or "") for item in dropped if item.get("tool"))
        if submission_data:
            tools.update(call["name"] for call in submission_data["tool_calls"])
        for turn in turns:
            tools.update(call["name"] for call in turn["calls"])
        tools.discard("")

        total_time = _first_value(source, "total_time", "elapsed_seconds", "sec")
        if total_time is None and isinstance(source.get("latency"), dict):
            total_time = source["latency"].get("total_seconds")
        if total_time is None:
            total_time = _as_float(source.get("llm_time")) + _as_float(source.get("asr_time"))

        turns_count = _as_int(
            source.get("turns")
            if source.get("turns") is not None
            else source.get("turns_count"),
            0,
        )
        if isinstance(source.get("turns"), list):
            turns_count = len(source["turns"])
        turns_count = max(turns_count, len(turns))

        rows.append(
            {
                "id": sample_id,
                "transcript": transcript,
                "transcript_source": transcript_source,
                "total_time": round(_as_float(total_time), 4),
                "llm_time": round(_as_float(source.get("llm_time")), 4),
                "asr_time": round(_as_float(source.get("asr_time")), 4),
                "turns_count": turns_count,
                "turns": turns,
                "tool_calls": calls,
                "rejected_calls": rejected,
                "dropped_arguments": dropped,
                "has_rejected_calls": bool(rejected),
                "has_dropped_args": bool(dropped),
                "cache_hits": _as_int(source.get("cache_hits")),
                "context_trimmed": bool(source.get("context_trimmed")),
                "trimmed_history_turns": _as_int(source.get("trimmed_history_turns")),
                "trimmed_tool_groups": _as_int(source.get("trimmed_tool_groups")),
                "stop_reason": str(source.get("stop_reason") or "unknown"),
                "state_hash": trace_hash,
                "submission": submission_data,
                "trace_submission_status": state_status,
                "state_status": state_status,
                "gold_status": gold_status,
                "eval": eval_data,
                "context": context if isinstance(context, dict) else None,
                "history": history,
                "app_domain": sorted(app_domains)[0] if app_domains else "",
                "app_domains": sorted(app_domains),
                "apps": sorted(_context_apps(context if isinstance(context, dict) else None)),
                "audio": audio_data["path"],
                "audio_url": audio_data["url"],
                "audio_exists": audio_data["exists"],
                "audio_text": str(split.get("audio_text") or "") if isinstance(split, dict) else "",
                "has_label": has_label,
                "gold_calls": gold_calls,
                "tools": sorted(tools),
                "search_text": "\n".join(
                    [sample_id, transcript, " ".join(sorted(tools))]
                ).lower(),
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def _percentile(values: Sequence[float], quantile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * quantile
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = rank - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def compute_stats(
    rows: Sequence[Mapping[str, Any]],
    *,
    submission_rows: int = 0,
    submission_ids: Iterable[str] = (),
    submission_provided: bool = False,
    split_rows: int = 0,
    split_ids: Iterable[str] = (),
    split_provided: bool = False,
    eval_provided: bool = False,
    eval_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    latencies = [_as_float(row.get("total_time")) for row in rows]
    total_calls = sum(len(row.get("tool_calls") or []) for row in rows)
    empty_calls = sum(1 for row in rows if not row.get("tool_calls"))
    total_turns = sum(int(row.get("turns_count") or 0) for row in rows)
    raw_turns = sum(
        1
        for row in rows
        for turn in row.get("turns") or []
        if str(turn.get("raw") or "").strip()
    )

    stop_counts = Counter(str(row.get("stop_reason") or "unknown") for row in rows)
    stop_reasons: dict[str, int] = {key: stop_counts.get(key, 0) for key in STOP_ORDER}
    for key in sorted(stop_counts):
        if key not in stop_reasons:
            stop_reasons[key] = stop_counts[key]

    rejected_calls = sum(len(row.get("rejected_calls") or []) for row in rows)
    rejected_samples = sum(1 for row in rows if row.get("has_rejected_calls"))
    dropped_args = sum(len(row.get("dropped_arguments") or []) for row in rows)
    dropped_samples = sum(1 for row in rows if row.get("has_dropped_args"))
    cache_hits = sum(int(row.get("cache_hits") or 0) for row in rows)
    context_trimmed = sum(1 for row in rows if row.get("context_trimmed"))

    submission_ids = set(submission_ids)
    trace_ids = {str(row.get("id")) for row in rows}
    state_counts = Counter(
        str(row.get("trace_submission_status") or "missing_submission")
        for row in rows
    )
    calls_different = sum(
        1
        for row in rows
        if row.get("submission") is not None
        and row["submission"].get("calls_equal") is False
    )
    submission = {
        "provided": bool(submission_provided),
        "rows": submission_rows,
        "matched": len(trace_ids & submission_ids),
        "missing": len(trace_ids - submission_ids),
        "extra": len(submission_ids - trace_ids),
        "trace_match": state_counts.get("match", 0),
        "trace_mismatch": state_counts.get("mismatch", 0),
        "trace_missing": state_counts.get("missing_submission", 0),
        "trace_no_hash": state_counts.get("no_hash", 0)
        + state_counts.get("missing_trace_hash", 0)
        + state_counts.get("missing_submission_hash", 0),
        # Kept as aliases for older consumers of the JSON.
        "state_match": state_counts.get("match", 0),
        "state_mismatch": state_counts.get("mismatch", 0),
        "state_missing": state_counts.get("missing_submission", 0),
        "state_no_hash": state_counts.get("no_hash", 0)
        + state_counts.get("missing_trace_hash", 0)
        + state_counts.get("missing_submission_hash", 0),
        "calls_different": calls_different,
    }

    eval_rows = [row.get("eval") for row in rows if row.get("eval")]
    eval_scores = [_as_float(item.get("score")) for item in eval_rows]
    eval_hash_match = sum(1 for item in eval_rows if item.get("hash_match"))
    eval_hash_mismatch = len(eval_rows) - eval_hash_match
    summary = dict(eval_summary or {})
    eval_stats = {
        "provided": bool(eval_provided),
        "n": len(eval_rows),
        "mean_score": round(statistics.mean(eval_scores), 4) if eval_scores else 0.0,
        "official_mean_score": _as_float(summary.get("official_mean_score")),
        "hash_match": eval_hash_match,
        "hash_mismatch": eval_hash_mismatch,
        "hash_match_rate": round(
            100.0 * eval_hash_match / len(eval_rows), 2
        ) if eval_rows else 0.0,
        "f1": _as_float(summary.get("f1")),
        "M": _as_int(summary.get("M")),
        "U": _as_int(summary.get("U")),
        "G": _as_int(summary.get("G")),
        "summary": summary,
    }
    audio_available = sum(1 for row in rows if row.get("audio_exists"))
    audio_with_path = sum(1 for row in rows if row.get("audio"))

    split_ids = set(split_ids)
    split = {
        "provided": bool(split_provided),
        "rows": split_rows,
        "matched": len(trace_ids & split_ids),
        "missing": len(trace_ids - split_ids),
    }

    app_domains = sorted({domain for row in rows for domain in row.get("app_domains") or []})

    return {
        "n": len(rows),
        "latency": {
            "mean": round(statistics.mean(latencies), 4) if latencies else 0.0,
            "p50": round(_percentile(latencies, 0.50), 4),
            "p95": round(_percentile(latencies, 0.95), 4),
            "max": round(max(latencies), 4) if latencies else 0.0,
        },
        "turns_total": total_turns,
        "raw_turns": raw_turns,
        "tool_calls_total": total_calls,
        "tool_calls_mean": round(total_calls / len(rows), 4) if rows else 0.0,
        "empty_calls": empty_calls,
        "stop_reasons": stop_reasons,
        "guards": {
            "rejected_calls": rejected_calls,
            "rejected_samples": rejected_samples,
            "dropped_args": dropped_args,
            "dropped_samples": dropped_samples,
            "cache_hits": cache_hits,
            "context_trimmed": context_trimmed,
        },
        "submission": submission,
        "split": split,
        "eval": eval_stats,
        "audio": {
            "available": audio_available,
            "with_path": audio_with_path,
            "total": len(rows),
        },
        "app_domains": app_domains,
    }


# ---------------------------------------------------------------------------
# HTML template
# ---------------------------------------------------------------------------
TEMPLATE = r"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>@TITLE@</title>
<style>
:root{
  --bg:#f6f7f9; --panel:#fff; --ink:#1d2430; --muted:#667085; --line:#d9dee7;
  --soft:#eef1f6; --blue:#315c9e; --blue-soft:#e9f0fb; --green:#1d7a46;
  --green-soft:#e5f6eb; --amber:#8a5a00; --amber-soft:#fff3d6; --red:#a51d2d;
  --red-soft:#fde8eb; --shadow:0 1px 2px rgba(16,24,40,.06);
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,Arial,sans-serif}
.page-head{max-width:1500px;margin:0 auto;padding:22px 20px 10px}
h1{font-size:22px;line-height:1.2;margin:0 0 5px}
.sub{color:var(--muted);font-size:12px;margin:0;overflow-wrap:anywhere}
.summary{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px;margin:14px 0 4px}
.stat{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:10px 12px;box-shadow:var(--shadow)}
.stat-label{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.05em}
.stat-value{font-size:20px;font-weight:700;line-height:1.2;margin-top:2px}
.stat-sub{color:var(--muted);font-size:12px;margin-top:4px}
.chips{display:flex;gap:5px;flex-wrap:wrap;margin-top:2px}
.badge{display:inline-block;border-radius:4px;padding:1px 6px;font-size:11px;font-weight:650;white-space:nowrap}
.badge.ok{background:var(--green-soft);color:var(--green)}
.badge.warn{background:var(--amber-soft);color:var(--amber)}
.badge.bad{background:var(--red-soft);color:var(--red)}
.badge.info{background:var(--blue-soft);color:var(--blue)}
.badge.muted{background:var(--soft);color:var(--muted)}
.notice{max-width:1500px;margin:8px auto 0;padding:8px 12px;border:1px solid #e4c76b;background:#fff9e8;color:#6b4b00;border-radius:7px;font-size:12px}
.controls{position:sticky;top:0;z-index:30;background:rgba(246,247,249,.96);border-bottom:1px solid var(--line);backdrop-filter:blur(6px)}
.controls-inner{max-width:1500px;margin:0 auto;padding:9px 20px;display:flex;gap:9px;align-items:end;flex-wrap:wrap}
.field{display:flex;flex-direction:column;gap:2px;font-size:11px;color:var(--muted)}
.field[hidden]{display:none}
.field.search{flex:1 1 260px;min-width:210px}
input,select,button{font:inherit;color:var(--ink);background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:6px 8px;min-height:32px}
input:focus,select:focus,button:focus{outline:2px solid #9db8df;outline-offset:1px}
input::placeholder{color:#98a2b3}
button{cursor:pointer}
button:disabled{color:#aeb6c2;cursor:not-allowed}
.pager{display:flex;align-items:center;gap:6px;margin-left:auto;font-size:12px;color:var(--muted);white-space:nowrap}
.pager button{padding:4px 9px;min-height:30px}
.list{max-width:1500px;margin:14px auto 0;padding:0 20px 30px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:9px;padding:12px 14px;margin:0 0 13px;box-shadow:var(--shadow)}
.card-head{display:flex;gap:10px;justify-content:space-between;align-items:flex-start;flex-wrap:wrap}
.card-title{display:flex;gap:6px;align-items:center;flex-wrap:wrap;font-size:15px}
.sid{font-weight:750;font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.card-meta{color:var(--muted);font-size:12px;white-space:nowrap}
.transcript{margin:8px 0 7px;font-size:14px;white-space:pre-wrap;overflow-wrap:anywhere}
details{margin:5px 0}
summary{cursor:pointer;color:var(--blue);font-size:12px;font-weight:600}
summary:hover{text-decoration:underline}
pre{margin:4px 0 0;padding:7px 8px;background:#fbfcfe;border:1px solid #e7ebf2;border-radius:5px;white-space:pre-wrap;overflow-wrap:anywhere;font:12px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace;max-height:300px;overflow:auto}
.raw{max-height:180px}
.muted{color:var(--muted)}
.small{font-size:11px}
.audio-row{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:7px 0 3px;padding:6px 8px;border:1px solid #dbe5f3;border-radius:6px;background:#f7faff}
.audio-label{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:var(--blue);font-weight:700}
.audio-row audio{height:32px;max-width:360px}
.audio-path{font:11px ui-monospace,SFMono-Regular,Menlo,monospace;color:var(--muted);overflow-wrap:anywhere}
.audio-missing{color:var(--amber);font-size:11px}
.history{border:1px solid var(--line);border-radius:6px;padding:6px 8px;margin:7px 0;background:#fcfcfd}
.hist-item{display:flex;gap:6px;align-items:flex-start;flex-wrap:wrap;margin:4px 0;font-size:12px}
.hist-role{width:18px;flex:0 0 18px}
.hist-item audio{height:28px;max-width:260px}
.gold-grid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:7px}
.gold-grid > div{min-width:0}
.eval-metrics{display:flex;gap:8px;flex-wrap:wrap;margin:5px 0}
.section-title{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);font-weight:700;margin:12px 0 4px}
.table-wrap{overflow-x:auto;border:1px solid var(--line);border-radius:6px}
table{border-collapse:collapse;width:100%;font-size:12px}
th,td{border-bottom:1px solid var(--line);padding:5px 7px;text-align:left;vertical-align:top}
th{background:#f1f4f8;color:#475467;font-size:11px;text-transform:uppercase;letter-spacing:.04em;white-space:nowrap}
tr:last-child td{border-bottom:0}
td.num{white-space:nowrap;font-variant-numeric:tabular-nums}
td pre{max-height:160px;margin:0}
.chip{display:inline-block;background:var(--soft);border-radius:4px;padding:1px 6px;margin:1px 2px 1px 0;font:11px ui-monospace,SFMono-Regular,Menlo,monospace}
.guard-panel{border:1px solid var(--line);border-radius:7px;padding:8px 10px;margin:10px 0;background:#fcfcfd}
.guard-panel.has-events{border-color:#efc2c8;background:#fffafb}
.guard-head{display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-bottom:4px}
.guard-item{border-top:1px dashed #e6c7cc;padding:7px 0 2px;margin-top:5px}
.guard-item:first-of-type{border-top:0;margin-top:0;padding-top:2px}
.guard-line{display:flex;gap:6px;align-items:center;flex-wrap:wrap}
.reason{color:var(--red);font-size:11px;margin-top:3px;overflow-wrap:anywhere}
.clean{color:var(--green);font-size:12px}
.hash-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:8px;margin-top:7px}
.hash-box{background:#fbfcfe;border:1px solid #e7ebf2;border-radius:6px;padding:7px 8px;min-width:0}
.hash-label{color:var(--muted);font-size:11px;display:block;margin-bottom:2px}
.hash-box code{font-size:11px;overflow-wrap:anywhere;word-break:break-all}
.hash-ok{border-color:#b7e2c6;background:#f5fcf7}
.hash-bad{border-color:#efc2c8;background:#fff7f8}
.state-line{display:flex;gap:7px;align-items:center;flex-wrap:wrap;margin-top:4px}
.empty{color:var(--muted);text-align:center;padding:40px 10px;background:var(--panel);border:1px dashed var(--line);border-radius:8px}
.foot{max-width:1500px;margin:0 auto;padding:0 20px 25px;color:var(--muted);font-size:11px}
@media (max-width:700px){
  .hash-grid,.gold-grid{grid-template-columns:1fr}
  .audio-row audio{max-width:100%;width:100%}
  .card-meta{white-space:normal}
  .page-head,.controls-inner,.list,.foot{padding-left:12px;padding-right:12px}
  .pager{margin-left:0;width:100%;justify-content:flex-end}
}
</style>
</head>
<body>
<header class="page-head">
  <h1>@TITLE@</h1>
  <p class="sub" id="meta">Đang đọc dữ liệu…</p>
  <div class="summary" id="summary"></div>
  <div class="notice" id="raw-note" hidden></div>
  <div class="notice" id="audio-note" hidden></div>
</header>

<div class="controls">
  <div class="controls-inner">
    <label class="field search">Tìm kiếm (id / transcript / tool)
      <input id="q" type="search" placeholder="public_0002, banking.transfer, …" autocomplete="off">
    </label>
    <label class="field">Stop reason
      <select id="stop"></select>
    </label>
    <label class="field">Rejected calls
      <select id="rejected">
        <option value="all">Tất cả</option>
        <option value="yes">Có rejected</option>
        <option value="no">Không rejected</option>
      </select>
    </label>
    <label class="field">Dropped args
      <select id="dropped">
        <option value="all">Tất cả</option>
        <option value="yes">Có dropped</option>
        <option value="no">Không dropped</option>
      </select>
    </label>
    <label class="field">App domain
      <select id="app"></select>
    </label>
    <label class="field" id="eval-field" hidden>Gold / eval
      <select id="eval-filter">
        <option value="all">Tất cả</option>
        <option value="gold_mismatch">Gold hash mismatch</option>
        <option value="score0">Score 0</option>
        <option value="partial">0 &lt; score &lt; 1</option>
        <option value="score1">Score 1</option>
        <option value="empty">Out of scope</option>
      </select>
    </label>
    <label class="field">Sắp xếp
      <select id="sort">
        <option value="latency">Latency giảm dần</option>
        <option value="id">Sample id</option>
        <option value="calls">Số tool calls giảm dần</option>
      </select>
    </label>
    <div class="pager">
      <button id="prev" type="button" title="Trang trước">←</button>
      <span id="pageinfo">0 samples</span>
      <button id="next" type="button" title="Trang sau">→</button>
    </div>
  </div>
</div>

<main class="list" id="list"></main>
<footer class="foot">
  Self-contained inspector · dữ liệu nhúng inline · không CDN, không request ngoài ·
  tạo bởi <code>scripts/make_ui.py</code>
</footer>

<script id="data" type="application/json">@DATA_JSON@</script>
<script>
"use strict";
const DATA = JSON.parse(document.getElementById("data").textContent);
const ROWS = Array.isArray(DATA.rows) ? DATA.rows : [];
const S = DATA.stats || {};
const META = DATA.meta || {};
const PAGE_SIZE = 40;
const STOP_ORDER = ["final", "repeated", "max_turns"];
const state = {q:"", stop:"all", rejected:"all", dropped:"all", app:"all", eval:"all", sort:"latency", page:0};

const E = value => String(value ?? "").replace(/[&<>"']/g, ch => ({
  "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;", "'":"&#39;"
}[ch]));
const arr = value => Array.isArray(value) ? value : (value == null ? [] : [value]);
const num = value => Number.isFinite(Number(value)) ? Number(value) : 0;
const fmt = (value, digits=2) => Number.isFinite(Number(value)) ? Number(value).toFixed(digits) : "—";
const secs = value => value == null ? "—" : `${fmt(value)}s`;
const callName = call => typeof call === "string" ? call : (call && (call.name || call.tool)) || "";
const json = value => E(JSON.stringify(value == null ? null : value, null, 2));
const stopClass = value => value === "final" ? "ok" : value === "repeated" ? "warn" : (value === "max_turns" || value === "error") ? "bad" : "muted";
const statusClass = status => status === "match" ? "ok" : status === "mismatch" ? "bad" : "warn";
const traceStatusText = status => ({
  match: "trace ↔ submission: identical",
  mismatch: "trace ↔ submission: differ",
  missing_submission: "submission row missing",
  missing_trace_hash: "trace hash missing",
  missing_submission_hash: "submission hash missing",
  no_hash: "no state hash",
}[status] || status);
const goldStatusText = status => ({
  match: "gold state hash: match",
  mismatch: "gold state hash: mismatch",
  unavailable: "gold state hash: n/a",
}[status] || status);
const stageLabel = stage => stage === "id_guard" ? "IdGuard" : stage === "validate" ? "Validate" : (stage || "Rejected");
const stageClass = stage => stage === "id_guard" ? "bad" : stage === "validate" ? "warn" : "bad";

function statCard(label, value, sub, extraClass="") {
  return `<div class="stat ${extraClass}">
    <div class="stat-label">${E(label)}</div>
    <div class="stat-value">${value}</div>
    <div class="stat-sub">${sub || ""}</div>
  </div>`;
}

function renderSummary() {
  const latency = S.latency || {};
  const guards = S.guards || {};
  const submission = S.submission || {};
  const split = S.split || {};
  const evalStats = S.eval || {};
  const stopEntries = [];
  const seen = new Set();
  for (const key of STOP_ORDER) {
    stopEntries.push([key, num((S.stop_reasons || {})[key])]);
    seen.add(key);
  }
  for (const [key, value] of Object.entries(S.stop_reasons || {})) {
    if (!seen.has(key) && num(value) > 0) stopEntries.push([key, num(value)]);
  }
  const stopChips = stopEntries.map(([key, value]) =>
    `<span class="badge ${stopClass(key)}">${E(key)} ${value}</span>`
  ).join("");

  const cards = [
    statCard("Samples", String(num(S.n)), `${num(S.turns_total)} turns · ${num(S.raw_turns)} raw`),
    statCard("Latency", `${fmt(latency.mean)}s`, `p50 ${fmt(latency.p50)}s · p95 ${fmt(latency.p95)}s · max ${fmt(latency.max)}s`),
    statCard("Tool calls", String(num(S.tool_calls_total)), `mean ${fmt(S.tool_calls_mean)} · ${num(S.empty_calls)} empty`),
    statCard("Stop reasons", `${num(S.n)}`, `<div class="chips">${stopChips}</div>`),
    statCard("Guards", `${num(guards.rejected_calls)} rejected`, `${num(guards.rejected_samples)} samples · ${num(guards.dropped_args)} dropped args · ${num(guards.cache_hits)} cache hits`),
  ];
  if (submission.provided) {
    const cls = num(submission.trace_mismatch) ? "hash-bad" : "";
    cards.push(statCard(
      "Trace ↔ submission",
      `${num(submission.trace_match)}/${num(S.n)} identical`,
      `${num(submission.trace_mismatch)} differ · ${num(submission.trace_missing)} missing · ${num(submission.calls_different)} call diffs`,
      cls
    ));
  }
  if (evalStats.provided) {
    cards.push(statCard(
      "Gold eval",
      `${fmt(evalStats.official_mean_score)}/100`,
      `gold hash ${num(evalStats.hash_match)}/${num(evalStats.n)} · F1 ${fmt(evalStats.f1)} · n=${num(evalStats.n)}`
    ));
  } else {
    cards.push(statCard(
      "Gold state hash",
      "n/a",
      "public test không có nhãn; chỉ train/dev có --eval"
    ));
  }
  document.getElementById("summary").innerHTML = cards.join("");

  const metaParts = [
    META.generated_at ? `Tạo lúc ${META.generated_at}` : "",
    `trace: ${META.trace || "?"}`,
    META.submission ? `submission: ${META.submission}` : "submission: —",
    META.split_file ? `split: ${META.split_file}` : "split: —",
    META.eval ? `eval: ${META.eval}` : "eval: —",
    `${num(S.n)} samples`,
    split.provided ? `${num(split.matched)}/${num(S.n)} split matched` : "split not provided",
    `audio ${num((S.audio || {}).available)}/${num(S.n)}`,
  ].filter(Boolean);
  document.getElementById("meta").textContent = metaParts.join(" · ");
}

function renderRawNote() {
  const note = document.getElementById("raw-note");
  const total = num(S.turns_total);
  const raw = num(S.raw_turns);
  if (total > 0 && raw < total) {
    note.hidden = false;
    note.textContent = `Trace chỉ có raw model text cho ${raw}/${total} lượt. Cột “Model output” hiển thị raw nếu có, nếu không hiển thị các call đề xuất (tên tool); executed calls nằm ở bảng riêng bên dưới.`;
  } else {
    note.hidden = true;
  }
}

function renderAudioNote() {
  const note = document.getElementById("audio-note");
  const audio = S.audio || {};
  const total = num(audio.total) || num(S.n);
  if (!total) { note.hidden = true; return; }
  const available = num(audio.available);
  note.hidden = false;
  note.textContent = `Raw audio: ${available}/${total} sample có audio path/link. Audio không được nhúng vào file HTML; player tự thử các path tương đối ../../../, ../../, ../ để hợp cả layout Dataset nằm trong repo hoặc cạnh repo. Khi copy HTML sang máy khác, cần copy kèm audio hoặc dùng server.`;
}

function initControls() {
  const stop = document.getElementById("stop");
  const stopValues = [];
  for (const key of STOP_ORDER) stopValues.push(key);
  for (const key of Object.keys(S.stop_reasons || {})) {
    if (!stopValues.includes(key)) stopValues.push(key);
  }
  stop.innerHTML = `<option value="all">Tất cả</option>` + stopValues.map(key =>
    `<option value="${E(key)}">${E(key)} (${num((S.stop_reasons || {})[key])})</option>`
  ).join("");

  const app = document.getElementById("app");
  const domains = Array.isArray(S.app_domains) ? S.app_domains : [];
  app.innerHTML = `<option value="all">Tất cả</option>` + domains.map(domain =>
    `<option value="${E(domain)}">${E(domain)}</option>`
  ).join("");

  const evalField = document.getElementById("eval-field");
  evalField.hidden = !(S.eval && S.eval.provided);

  document.getElementById("q").addEventListener("input", event => {
    state.q = event.target.value;
    state.page = 0;
    render();
  });
  for (const [id, key] of [["stop", "stop"], ["rejected", "rejected"], ["dropped", "dropped"], ["app", "app"], ["eval-filter", "eval"], ["sort", "sort"]]) {
    document.getElementById(id).addEventListener("change", event => {
      state[key] = event.target.value;
      state.page = 0;
      render();
    });
  }
  document.getElementById("prev").addEventListener("click", () => {
    state.page -= 1;
    render();
    window.scrollTo({top: 0, behavior: "smooth"});
  });
  document.getElementById("next").addEventListener("click", () => {
    state.page += 1;
    render();
    window.scrollTo({top: 0, behavior: "smooth"});
  });
}

function matches(row) {
  if (state.stop !== "all" && row.stop_reason !== state.stop) return false;
  if (state.rejected === "yes" && !row.has_rejected_calls) return false;
  if (state.rejected === "no" && row.has_rejected_calls) return false;
  if (state.dropped === "yes" && !row.has_dropped_args) return false;
  if (state.dropped === "no" && row.has_dropped_args) return false;
  if (state.app !== "all" && !arr(row.app_domains).includes(state.app)) return false;
  if (state.eval !== "all") {
    const ev = row.eval;
    if (!ev) return false;
    if (state.eval === "gold_mismatch" && ev.hash_match) return false;
    if (state.eval === "score0" && num(ev.score) !== 0) return false;
    if (state.eval === "partial" && !(num(ev.score) > 0 && num(ev.score) < 1)) return false;
    if (state.eval === "score1" && num(ev.score) !== 1) return false;
    if (state.eval === "empty" && !ev.empty_gold) return false;
  }
  const query = state.q.trim().toLowerCase();
  if (query && !String(row.search_text || "").includes(query)) return false;
  return true;
}

const SORTERS = {
  latency: (a, b) => num(b.total_time) - num(a.total_time) || String(a.id).localeCompare(String(b.id)),
  id: (a, b) => String(a.id).localeCompare(String(b.id)),
  calls: (a, b) => arr(b.tool_calls).length - arr(a.tool_calls).length || String(a.id).localeCompare(String(b.id)),
};

function callsTable(calls, label="call") {
  calls = arr(calls);
  if (!calls.length) return `<p class="muted small">Không có ${E(label)}.</p>`;
  const hasResult = calls.some(call => call && (call.result !== undefined || call.res !== undefined));
  const rows = calls.map((call, index) => {
    const name = callName(call);
    const args = call && call.arguments !== undefined ? call.arguments : {};
    const result = call && call.result !== undefined ? call.result : (call ? call.res : undefined);
    const resultCell = hasResult ? `<td>${result === undefined ? "—" : `<details><summary>result</summary><pre>${json(result)}</pre></details>`}</td>` : "";
    return `<tr>
      <td class="num">${index + 1}</td>
      <td><b>${E(name)}</b></td>
      <td><pre>${json(args)}</pre></td>
      ${resultCell}
    </tr>`;
  }).join("");
  return `<div class="table-wrap"><table>
    <thead><tr><th>#</th><th>tool</th><th>arguments</th>${hasResult ? "<th>result</th>" : ""}</tr></thead>
    <tbody>${rows}</tbody>
  </table></div>`;
}

function turnTable(row) {
  const turns = arr(row.turns);
  if (!turns.length) {
    return `<p class="muted small">Trace không lưu per-turn details.</p>`;
  }
  const showTime = turns.some(turn => turn.seconds != null);
  const hasAnyRaw = turns.some(turn => String(turn.raw || "").trim());
  const body = turns.map(turn => {
    const raw = String(turn.raw || "");
    const calls = arr(turn.calls).map(call => {
      const name = callName(call);
      const args = call && call.arguments && Object.keys(call.arguments).length
        ? ` <span class="muted small">${E(JSON.stringify(call.arguments))}</span>` : "";
      return `<span class="chip">${E(name)}</span>${args}`;
    }).join(" ");
    let output;
    if (raw) {
      output = `<pre class="raw">${E(raw)}</pre>`;
    } else if (calls) {
      output = `<div>${calls}</div>`;
    } else if (turn.stop) {
      output = `<span class="badge bad">stopped: ${E(turn.stop)}</span>`;
    } else {
      output = `<span class="muted">${turn.final ? "final (text not stored)" : "—"}</span>`;
    }
    const rejected = arr(turn.rejected);
    const guard = rejected.length ? `<span class="badge bad">${rejected.length} rejected</span>` : "";
    const final = turn.final ? `<span class="badge ok">final</span>` : "";
    return `<tr>
      <td class="num">${E(turn.turn ?? "")}</td>
      <td class="num">${turn.prompt_tokens == null ? "—" : E(turn.prompt_tokens)}</td>
      <td class="num">${turn.generated_tokens == null ? "—" : E(turn.generated_tokens)}</td>
      <td>${output}</td>
      <td>${final}${guard}</td>
      ${showTime ? `<td class="num">${secs(turn.seconds)}</td>` : ""}
    </tr>`;
  }).join("");
  const note = hasAnyRaw
    ? ""
    : `<div class="muted small">Raw model text không có trong trace; bảng hiển thị các call đề xuất (tên tool). Executed calls ở bảng bên dưới.</div>`;
  return `<div class="table-wrap"><table>
    <thead><tr><th>turn</th><th>prompt</th><th>generated</th><th>model output / proposed calls</th><th>status</th>${showTime ? "<th>time</th>" : ""}</tr></thead>
    <tbody>${body}</tbody>
  </table></div>${note}`;
}

function guardPanel(row) {
  const rejected = arr(row.rejected_calls);
  const dropped = arr(row.dropped_arguments);
  const cache = num(row.cache_hits);
  const trimmed = row.context_trimmed;
  const hasEvents = rejected.length || dropped.length || cache || trimmed;
  const head = [
    `<b>Guards</b>`,
    `<span class="badge ${rejected.length ? "bad" : "muted"}">${rejected.length} rejected call(s)</span>`,
    `<span class="badge ${dropped.length ? "warn" : "muted"}">${dropped.length} dropped arg(s)</span>`,
    cache ? `<span class="badge info">${cache} cache hit(s)</span>` : "",
    trimmed ? `<span class="badge warn">context trimmed</span>` : "",
  ].filter(Boolean).join(" ");

  const rejectedHtml = rejected.map(item => {
    const stage = String(item.stage || "");
    return `<div class="guard-item">
      <div class="guard-line">
        <span class="badge ${stageClass(stage)}">${E(stageLabel(stage))}</span>
        <b>${E(item.tool || "unknown")}</b>
        <span class="muted small">turn ${E(item.turn ?? "—")}</span>
      </div>
      ${item.arguments !== undefined ? `<pre>${json(item.arguments)}</pre>` : ""}
      <div class="reason">${E(item.reason || "rejected")}</div>
    </div>`;
  }).join("");

  const droppedHtml = dropped.map(item => `<div class="guard-item">
    <div class="guard-line">
      <span class="badge warn">DROP_ARGS</span>
      <b>${E(item.tool || "unknown")}</b>
      <span class="muted small">turn ${E(item.turn ?? "—")}</span>
    </div>
    <div><code>${E(item.key || "?")}</code> = <code>${E(JSON.stringify(item.value))}</code></div>
    <div class="reason">${E(item.reason || "dropped optional argument")}</div>
  </div>`).join("");

  return `<div class="guard-panel ${hasEvents ? "has-events" : ""}">
    <div class="guard-head">${head}</div>
    ${rejectedHtml}${droppedHtml}
    ${!rejected.length && !dropped.length ? `<div class="clean">Không có rejected calls hoặc dropped arguments.</div>` : ""}
    ${trimmed ? `<div class="muted small">Trimmed history turns: ${num(row.trimmed_history_turns)} · tool groups: ${num(row.trimmed_tool_groups)}</div>` : ""}
  </div>`;
}

function audioCandidates(url) {
  const out = [];
  let current = String(url || "");
  while (current && !out.includes(current)) {
    out.push(current);
    if (current.startsWith("../")) current = current.slice(3);
    else break;
  }
  return out;
}

function wireAudio(root) {
  root.querySelectorAll("audio[data-srcs]").forEach(audio => {
    if (audio.dataset.wired) return;
    audio.dataset.wired = "1";
    let urls = [];
    try {
      urls = JSON.parse(audio.dataset.srcs || "[]");
    } catch (_) {
      urls = [];
    }
    let index = 0;
    const fail = () => {
      if (audio.dataset.failed) return;
      if (index >= urls.length) {
        audio.dataset.failed = "1";
        const note = document.createElement("span");
        note.className = "audio-missing";
        note.textContent = "không tìm thấy audio ở các path đã thử";
        audio.insertAdjacentElement("afterend", note);
        return;
      }
      audio.src = urls[index++];
    };
    audio.addEventListener("error", fail);
    fail();
  });
}

function audioPlayer(row) {
  const path = row.audio || "";
  if (!path) {
    return `<div class="audio-row"><span class="audio-label">Raw audio</span><span class="audio-missing">Không có audio path (cần --split-file có trường audio).</span></div>`;
  }
  if (!row.audio_url) {
    return `<div class="audio-row"><span class="audio-label">Raw audio</span><span class="audio-missing">Không có audio URL: ${E(path)}</span></div>`;
  }
  const goldText = row.audio_text
    ? `<div class="muted small">dataset audio_text: ${E(row.audio_text)}</div>`
    : "";
  const sources = audioCandidates(row.audio_url);
  return `<div class="audio-row">
    <span class="audio-label">Raw audio</span>
    <audio controls preload="none" data-srcs="${E(JSON.stringify(sources))}"></audio>
    <span class="audio-path">${E(path)}</span>
    ${goldText}
  </div>`;
}

function historyPanel(row) {
  const history = arr(row.history);
  if (!history.length) return "";
  const items = history.map(item => {
    if (!item || typeof item !== "object") return "";
    const text = item.text || item.audio_text || "";
    const calls = arr(item.tool_calls).map(call => callName(call)).filter(Boolean);
    const audio = item.audio
      ? (item.audio_url
        ? `<audio controls preload="none" data-srcs="${E(JSON.stringify(audioCandidates(item.audio_url)))}"></audio>`
        : `<span class="audio-missing">audio not found: ${E(item.audio)}</span>`)
      : "";
    const role = item.role === "user" ? "👤" : "🤖";
    return `<div class="hist-item">
      <span class="hist-role">${role}</span>
      <span>${E(text)}</span>
      ${calls.length ? `<span class="muted small">calls: ${E(calls.join(", "))}</span>` : ""}
      ${audio}
    </div>`;
  }).join("");
  return `<details class="history">
    <summary>Earlier turns (${history.length})</summary>
    ${items}
    <details><summary>Raw history JSON</summary><pre>${json(history)}</pre></details>
  </details>`;
}

function contextPanel(row) {
  const context = row.context;
  const apps = arr(row.apps);
  if (!context && !apps.length) {
    return `<p class="muted small">Không có context/profile (truyền --split-file để join).</p>`;
  }
  const contextJson = context ? `<pre>${json(context)}</pre>` : `<p class="muted small">Không có context.</p>`;
  return `<details class="context">
    <summary>Context / profile${apps.length ? ` · ${apps.length} app(s)` : ""}</summary>
    ${contextJson}
  </details>`;
}

function hashPanel(row) {
  const status = row.trace_submission_status || row.state_status || "missing_submission";
  const goldStatus = row.gold_status || "unavailable";
  const traceHash = row.state_hash || "";
  const submission = row.submission;
  const subHash = submission ? submission.state_hash : "";
  const evalData = row.eval;
  const traceBoxClass = status === "match" ? "hash-ok" : (status === "mismatch" ? "hash-bad" : "");
  const goldBoxClass = goldStatus === "match" ? "hash-ok" : (goldStatus === "mismatch" ? "hash-bad" : "");
  const traceBox = `<div class="hash-box ${traceBoxClass}">
    <span class="hash-label">trace state_hash</span>
    <code>${E(traceHash || "—")}</code>
  </div>`;
  const subBox = `<div class="hash-box ${traceBoxClass}">
    <span class="hash-label">submission state_hash</span>
    <code>${E(subHash || "—")}</code>
  </div>`;
  const goldBox = evalData
    ? `<div class="hash-box ${goldBoxClass}">
        <span class="hash-label">gold state_hash (${E(goldStatus)})</span>
        <code>${E(evalData.gold_hash || "—")}</code>
      </div>`
    : "";
  let detail = "";
  if (!submission) {
    detail = `<div class="muted small">Submission không có row cho sample này${META.submission ? "" : " (hoặc chưa truyền --submission)"}.</div>`;
  } else if (submission.calls_equal === false) {
    detail = `<details><summary>Submission calls khác trace (${arr(submission.tool_calls).length} calls)</summary>${callsTable(submission.tool_calls, "submission call")}</details>`;
  } else {
    detail = `<div class="muted small">Submission calls giống trace.</div>`;
  }
  const goldLine = evalData
    ? `<div class="state-line"><span class="badge ${statusClass(goldStatus)}">${E(goldStatusText(goldStatus))}</span>
         <span class="muted small">score ${fmt(evalData.score)} · M/U/G ${num(evalData.M)}/${num(evalData.U)}/${num(evalData.G)}</span></div>`
    : `<div class="muted small">Gold state_hash không có: public test không có nhãn; chỉ train/dev có <code>--eval</code>.</div>`;
  return `<div class="hash-grid">${traceBox}${subBox}${goldBox}</div>
    <div class="state-line"><span class="badge ${statusClass(status)}">${E(traceStatusText(status))}</span>${detail}</div>
    ${goldLine}`;
}

function goldPanel(row) {
  const evalData = row.eval;
  if (!evalData) {
    if (!row.has_label) return "";
    const gold = arr(row.gold_calls);
    return `<details class="gold">
      <summary>Gold / label calls (${gold.length}) — không có gold state_hash</summary>
      <div class="muted small">Split/label có gold calls, nhưng trang không có eval để đối chiếu gold state_hash. Truyền <code>--eval</code> cho train/dev nếu cần.</div>
      ${callsTable(gold, "gold call")}
    </details>`;
  }
  const gold = arr(evalData.gold_calls);
  const pred = arr(evalData.pred_calls).length ? arr(evalData.pred_calls) : arr(row.tool_calls);
  const goldStatus = row.gold_status || (evalData.hash_match ? "match" : "mismatch");
  return `<details class="gold">
    <summary>Gold evaluation — score ${fmt(evalData.score)} · gold hash ${E(goldStatus)}</summary>
    <div class="eval-metrics">
      <span class="badge ${statusClass(goldStatus)}">${E(goldStatusText(goldStatus))}</span>
      <span class="badge muted">M/U/G ${num(evalData.M)}/${num(evalData.U)}/${num(evalData.G)}</span>
      <span class="badge muted">P ${fmt(evalData.P)} · R ${fmt(evalData.R)}</span>
      ${evalData.empty_gold ? `<span class="badge info">out of scope${evalData.empty_correct ? " · correct" : ""}</span>` : ""}
    </div>
    <div class="gold-grid">
      <div><b>Gold calls (${gold.length})</b>${callsTable(gold, "gold call")}</div>
      <div><b>Pred calls (${pred.length})</b>${callsTable(pred, "pred call")}</div>
    </div>
  </details>`;
}

function card(row) {
  const calls = arr(row.tool_calls);
  const rejected = arr(row.rejected_calls);
  const dropped = arr(row.dropped_arguments);
  const traceStatus = row.trace_submission_status || row.state_status || "missing_submission";
  const evalData = row.eval;
  const traceBadgeText = traceStatus === "match"
    ? "trace=submission"
    : traceStatus === "mismatch"
      ? "trace≠submission"
      : traceStatusText(traceStatus);
  const headerBadges = [
    `<span class="badge ${stopClass(row.stop_reason)}">${E(row.stop_reason)}</span>`,
    rejected.length ? `<span class="badge bad">${rejected.length} rejected</span>` : "",
    dropped.length ? `<span class="badge warn">${dropped.length} dropped</span>` : "",
    num(row.cache_hits) ? `<span class="badge info">${num(row.cache_hits)} cache</span>` : "",
    row.context_trimmed ? `<span class="badge warn">trimmed</span>` : "",
    (traceStatus !== "missing_submission" || META.submission)
      ? `<span class="badge ${statusClass(traceStatus)}">${E(traceBadgeText)}</span>`
      : "",
    evalData
      ? `<span class="badge ${statusClass(row.gold_status || (evalData.hash_match ? "match" : "mismatch"))}">score ${fmt(evalData.score)} · gold ${row.gold_status === "match" ? "✓" : row.gold_status === "mismatch" ? "✗" : "n/a"}</span>`
      : "",
  ].filter(Boolean).join(" ");

  const sourceNote = row.transcript_source === "split.audio_text"
    ? `<div class="muted small">Transcript lấy từ split audio_text (trace không có transcript).</div>`
    : "";

  return `<article class="card" id="sample-${E(row.id)}">
    <div class="card-head">
      <div class="card-title">
        <span class="sid">${E(row.id)}</span>
        ${headerBadges}
      </div>
      <div class="card-meta">${secs(row.total_time)} · ${num(row.turns_count)} turns · ${calls.length} calls</div>
    </div>
    <p class="transcript">${E(row.transcript || "(không có transcript)")}</p>
    ${sourceNote}
    ${audioPlayer(row)}
    ${historyPanel(row)}
    ${contextPanel(row)}
    <div class="section-title">ReAct Turns</div>
    ${turnTable(row)}
    ${guardPanel(row)}
    <div class="section-title">Executed Calls &amp; State Hash</div>
    ${callsTable(calls, "executed call")}
    ${hashPanel(row)}
    ${goldPanel(row)}
  </article>`;
}

function render() {
  const filtered = ROWS.filter(matches).sort(SORTERS[state.sort] || SORTERS.latency);
  const pages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  state.page = Math.max(0, Math.min(state.page, pages - 1));
  const start = state.page * PAGE_SIZE;
  const view = filtered.slice(start, start + PAGE_SIZE);
  document.getElementById("list").innerHTML = view.length
    ? view.map(card).join("")
    : `<div class="empty">Không có sample nào khớp bộ lọc hiện tại.</div>`;
  wireAudio(document.getElementById("list"));
  document.getElementById("pageinfo").textContent =
    `${filtered.length} samples · page ${state.page + 1}/${pages}`;
  document.getElementById("prev").disabled = state.page <= 0;
  document.getElementById("next").disabled = state.page >= pages - 1;
}

renderSummary();
renderRawNote();
renderAudioNote();
initControls();
render();
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Build a self-contained HTML inspector for a LifeMate trace.jsonl "
            "(optionally joined with submission.jsonl and a split/label JSONL)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--trace", required=True, help="Path to trace.jsonl")
    parser.add_argument("--submission", default=None, help="Optional submission.jsonl")
    parser.add_argument(
        "--split-file",
        default=None,
        help="Optional dataset/labels JSONL (e.g. Dataset/public_test/public_test.jsonl)",
    )
    parser.add_argument(
        "--eval",
        default=None,
        help=(
            "Optional eval.json (summary + samples) for train/dev; provides "
            "gold state_hash and per-sample score. Public test has no eval."
        ),
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT_REL,
        help="Output HTML path (must stay inside tanlm/)",
    )
    parser.add_argument(
        "--title",
        default="LifeMate Trace Inspector",
        help="Page title",
    )
    return parser


def _write_html(
    out_path: Path,
    rows: Sequence[Mapping[str, Any]],
    stats: Mapping[str, Any],
    meta: Mapping[str, Any],
    *,
    title: str,
) -> None:
    data = {"meta": meta, "stats": stats, "rows": rows}
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    # Prevent the embedded JSON from closing the script element, and keep
    # U+2028/U+2029 from confusing a JS parser if the block is ever copied.
    payload = payload.replace("</", "<\\/")
    payload = payload.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    document = TEMPLATE.replace("@TITLE@", html.escape(title, quote=True)).replace(
        "@DATA_JSON@", payload
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(document, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)

    trace_path = _resolve_input(args.trace)
    if not trace_path.is_file():
        parser.error(f"trace file not found: {trace_path}")

    submission_path = _resolve_input(args.submission) if args.submission else None
    if submission_path is not None and not submission_path.is_file():
        parser.error(f"submission file not found: {submission_path}")

    split_path = _resolve_input(args.split_file) if args.split_file else None
    if split_path is not None and not split_path.is_file():
        parser.error(f"split file not found: {split_path}")

    eval_path = _resolve_input(args.eval) if args.eval else None
    if eval_path is None and submission_path is not None:
        # Ablation/dev runs keep eval.json next to submission.jsonl.  Use it
        # automatically so the gold state hash is available when it exists.
        candidate = submission_path.parent / "eval.json"
        if candidate.is_file():
            eval_path = candidate
    if eval_path is not None and not eval_path.is_file():
        parser.error(f"eval file not found: {eval_path}")

    out_path = (
        DEFAULT_OUT
        if args.out == DEFAULT_OUT_REL
        else _resolve_output(args.out)
    )
    _ensure_inside_project(out_path)

    trace_rows = _read_records(trace_path)
    trace_by_id = _index_records(trace_rows, label=str(trace_path))
    # Preserve trace order while dropping duplicate ids.
    unique_trace: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for row in trace_rows:
        sample_id = str(row.get("id") or "").strip()
        if sample_id:
            if sample_id in seen_ids:
                continue
            seen_ids.add(sample_id)
        unique_trace.append(trace_by_id.get(sample_id, row))

    submission_by_id: dict[str, dict[str, Any]] = {}
    submission_count = 0
    if submission_path is not None:
        submission_list = _read_records(submission_path)
        submission_count = len(submission_list)
        submission_by_id = _index_records(
            submission_list, label=str(submission_path)
        )

    split_by_id: dict[str, dict[str, Any]] = {}
    split_count = 0
    if split_path is not None:
        split_list = _read_records(split_path)
        split_count = len(split_list)
        split_by_id = _index_records(split_list, label=str(split_path))

    eval_by_id: dict[str, dict[str, Any]] = {}
    eval_summary: dict[str, Any] = {}
    if eval_path is not None:
        eval_by_id, eval_summary = _load_eval(eval_path)

    rows = build_rows(
        unique_trace,
        submission_by_id,
        split_by_id,
        eval_by_id=eval_by_id,
        split_path=split_path,
        out_dir=out_path.parent,
    )
    stats = compute_stats(
        rows,
        submission_rows=submission_count,
        submission_ids=submission_by_id.keys(),
        submission_provided=submission_path is not None,
        split_rows=split_count,
        split_ids=split_by_id.keys(),
        split_provided=split_path is not None,
        eval_provided=eval_path is not None,
        eval_summary=eval_summary,
    )

    meta = {
        "generated_at": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
        "trace": str(trace_path),
        "submission": str(submission_path) if submission_path else "",
        "split_file": str(split_path) if split_path else "",
        "eval": str(eval_path) if eval_path else "",
        "title": args.title,
    }
    _write_html(out_path, rows, stats, meta, title=args.title)

    size_kib = out_path.stat().st_size / 1024
    print(
        f"Wrote {out_path} · {len(rows)} samples · {size_kib:.0f} KiB · "
        f"{stats['tool_calls_total']} tool calls"
    )
    if submission_path is not None:
        sub = stats["submission"]
        print(
            f"  submission: {sub['matched']} matched, {sub['missing']} missing, "
            f"{sub['extra']} extra · trace/submission identical "
            f"{sub['trace_match']}, differ {sub['trace_mismatch']}"
        )
    if split_path is not None:
        split = stats["split"]
        print(
            f"  split: {split['matched']} matched, {split['missing']} missing "
            f"(rows: {split['rows']})"
        )
    if eval_path is not None:
        eval_stats = stats["eval"]
        print(
            f"  eval: {eval_stats['n']} samples · mean score "
            f"{eval_stats['official_mean_score']:.2f}/100 · gold hash match "
            f"{eval_stats['hash_match']}/{eval_stats['n']}"
        )
    audio = stats["audio"]
    print(
        f"  audio: {audio['available']}/{audio['total']} sample có audio path "
        f"(không stat file; player kiểm tra khi mở)"
    )
    print(
        f"  guards: {stats['guards']['rejected_calls']} rejected calls, "
        f"{stats['guards']['dropped_args']} dropped args, "
        f"{stats['guards']['cache_hits']} cache hits"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
