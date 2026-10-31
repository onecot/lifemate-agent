#!/usr/bin/env python3
"""Local evaluator for LifeMate submissions.

The scorer follows the organiser's local formula:

* gold ``state_hash`` is obtained by replaying ``label.tool_calls`` on a fresh
  ``zaic_tools.ToolEnv`` session;
* state-hash match rate compares the submitted hash with that gold hash;
* tool calls are matched one-to-one, order-independent;
* a call matches when the tool name is identical, every non-fuzzy argument is
  exactly equal, and every fuzzy argument has token-F1 > 0.6;
* fuzzy keys come from the catalog (``parameters.properties.*["x-match"] ==
  "fuzzy"``), not from a hard-coded list;
* micro precision/recall/F1 use M / (M + U), M / G and 2PR / (P + R);
* empty gold is out-of-scope: score 1 only when the submission has no calls;
* a non-empty gold sample scores 0 when the state hash differs or no call
  matches; otherwise it scores 2PR / (P + R).

Examples::

    cd tanlm
    python scripts/eval_local.py \
        --submission outputs/submission_smoke_gpu.jsonl \
        --split train

    # Evaluate a smaller labelled validation file.
    python scripts/eval_local.py \
        --submission outputs/submission_val.jsonl \
        --labels Dataset/val/val.jsonl \
        --split val

The script only reads the dataset and writes an optional JSON report when
``--out`` is passed.  It never modifies ``Dataset/``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

sys.dont_write_bytecode = True

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.progress import (  # noqa: E402
    ProgressReporter,
    format_duration,
    get_logger,
    log_block,
    log_summary,
)
DEFAULT_DATASET_ROOT = PROJECT_ROOT.parent / "Dataset"
if not DEFAULT_DATASET_ROOT.is_dir():
    DEFAULT_DATASET_ROOT = PROJECT_ROOT / "Dataset"

FUZZY_THRESHOLD = 0.6

__all__ = [
    "arguments_match",
    "calls_compatible",
    "fuzzy_arguments",
    "main",
    "match_count",
    "score_sample",
    "token_f1",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file, skipping blank lines."""

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                row = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_number}: invalid JSON ({exc.msg})") from exc
            if not isinstance(row, dict):
                raise SystemExit(f"{path}:{line_number}: expected a JSON object")
            rows.append(row)
    return rows


def load_catalog(path: Path) -> dict[str, Any]:
    """Load the split tool catalog."""

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SystemExit(f"Catalog not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{path}: invalid JSON ({exc.msg})") from exc
    if not isinstance(data, dict):
        raise SystemExit(f"{path}: catalog root must be a JSON object")
    return data


def fuzzy_arguments(catalog: Mapping[str, Any]) -> dict[str, set[str]]:
    """Return ``{tool_name: {argument names with x-match=fuzzy}}``."""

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


def tokenize(text: Any) -> list[str]:
    """Whitespace tokens after NFC + lower-casing, as in the organiser scorer."""

    normalized = unicodedata.normalize("NFC", str(text)).lower()
    return [token for token in normalized.split() if token]


def token_f1(pred: Any, gold: Any) -> float:
    """Token-F1 between two strings, using whitespace tokens."""

    pred_counts = Counter(tokenize(pred))
    gold_counts = Counter(tokenize(gold))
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


def arguments_match(
    pred: Mapping[str, Any] | None,
    gold: Mapping[str, Any] | None,
    fuzzy_keys: set[str],
) -> bool:
    """Check all keys exactly, with token-F1 > 0.6 for fuzzy string keys."""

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
                if token_f1(left, right) <= FUZZY_THRESHOLD:
                    return False
            elif left != right:
                return False
        elif left != right:
            return False
    return True


def calls_compatible(
    pred: Mapping[str, Any],
    gold: Mapping[str, Any],
    fuzzy_map: Mapping[str, set[str]],
) -> bool:
    """Whether one submitted call matches one gold call."""

    if not isinstance(pred, Mapping) or not isinstance(gold, Mapping):
        return False
    name = pred.get("name")
    if not isinstance(name, str) or name != gold.get("name"):
        return False
    return arguments_match(
        pred.get("arguments") or {},
        gold.get("arguments") or {},
        set(fuzzy_map.get(name, set())),
    )


def match_count(
    pred_calls: Sequence[Mapping[str, Any]],
    gold_calls: Sequence[Mapping[str, Any]],
    fuzzy_map: Mapping[str, set[str]],
) -> int:
    """Maximum one-to-one matching between submitted and gold calls.

    Order is ignored.  The small call lists (at most a handful per sample) make
    a simple augmenting-path search appropriate.
    """

    edges: list[list[int]] = [[] for _ in pred_calls]
    for i, pred in enumerate(pred_calls):
        for j, gold in enumerate(gold_calls):
            if calls_compatible(pred, gold, fuzzy_map):
                edges[i].append(j)

    assigned = [-1] * len(gold_calls)

    def augment(left: int, seen: list[bool]) -> bool:
        for right in edges[left]:
            if seen[right]:
                continue
            seen[right] = True
            if assigned[right] == -1 or augment(assigned[right], seen):
                assigned[right] = left
                return True
        return False

    matched = 0
    for left in range(len(pred_calls)):
        if augment(left, [False] * len(gold_calls)):
            matched += 1
    return matched


def score_sample(
    pred_calls: Sequence[Mapping[str, Any]],
    gold_calls: Sequence[Mapping[str, Any]],
    submitted_hash: str,
    gold_hash: str,
    fuzzy_map: Mapping[str, set[str]],
) -> dict[str, Any]:
    """Apply the organiser's per-sample formula.

    Returns:
        A dict with ``score``, ``hash_match``, ``M``, ``U``, ``G``, ``P``,
        ``R``, ``empty_gold`` and ``empty_correct``.
    """

    submitted = list(pred_calls or [])
    gold = list(gold_calls or [])

    if not gold:
        empty_correct = not submitted
        return {
            "score": 1.0 if empty_correct else 0.0,
            "hash_match": submitted_hash == gold_hash,
            "M": 0,
            "U": len(submitted),
            "G": 0,
            "P": None,
            "R": None,
            "empty_gold": True,
            "empty_correct": empty_correct,
        }

    matched = match_count(submitted, gold, fuzzy_map)
    unmatched = len(submitted) - matched
    hash_match = submitted_hash == gold_hash

    if not hash_match or matched == 0:
        precision = 0.0
        recall = 0.0
        score = 0.0
    else:
        precision = matched / (matched + unmatched)
        recall = matched / len(gold)
        score = 2.0 * precision * recall / (precision + recall)

    return {
        "score": score,
        "hash_match": hash_match,
        "M": matched,
        "U": unmatched,
        "G": len(gold),
        "P": precision,
        "R": recall,
        "empty_gold": False,
        "empty_correct": False,
    }


def replay_hash(
    tool_env_factory: Any,
    dataset_root: Path,
    split: str,
    sample_id: str,
    calls: Sequence[Mapping[str, Any]],
) -> str:
    """Replay gold calls on a fresh session and return its state hash."""

    env = tool_env_factory(split, sample_id, root=dataset_root)
    for call in calls:
        if not isinstance(call, Mapping):
            continue
        name = call.get("name")
        if not isinstance(name, str) or not name:
            continue
        arguments = call.get("arguments") or {}
        if not isinstance(arguments, Mapping):
            arguments = {}
        env.call(name, dict(arguments))
    return env.get_state_hash()


def _score_one(
    sample_id: str,
    label_row: Mapping[str, Any],
    prediction_row: Mapping[str, Any],
    tool_env_factory: Any,
    dataset_root: Path,
    split: str,
    fuzzy_map: Mapping[str, set[str]],
) -> dict[str, Any]:
    """Score one overlapping sample (label + prediction)."""

    label = label_row.get("label")
    if not isinstance(label, Mapping):
        raise ValueError("missing 'label' object")
    gold_calls = label.get("tool_calls")
    if not isinstance(gold_calls, list):
        raise ValueError("label.tool_calls must be a list")

    pred_calls = prediction_row.get("tool_calls") or []
    if not isinstance(pred_calls, list):
        raise ValueError("submission.tool_calls must be a list")
    submitted_hash = str(prediction_row.get("state_hash") or "")

    gold_hash = replay_hash(
        tool_env_factory,
        dataset_root,
        split,
        sample_id,
        gold_calls,
    )
    scored = score_sample(
        pred_calls,
        gold_calls,
        submitted_hash,
        gold_hash,
        fuzzy_map,
    )

    gold_asks = [
        call
        for call in gold_calls
        if isinstance(call, Mapping)
        and call.get("name") == "sys.ask_missing_info"
    ]
    ask_ok = any(
        calls_compatible(pred, gold, fuzzy_map)
        for pred in pred_calls
        for gold in gold_asks
    )

    return {
        "id": sample_id,
        **scored,
        "gold_has_ask": bool(gold_asks),
        "ask_matched": ask_ok,
        "pred_calls": pred_calls,
        "gold_calls": gold_calls,
        "submitted_hash": submitted_hash,
        "gold_hash": gold_hash,
    }


def _failed_record(
    sample_id: str,
    prediction_row: Mapping[str, Any],
    exc: Exception,
) -> dict[str, Any]:
    """Score-0 record for a sample that could not be replayed/scored."""

    pred_calls = prediction_row.get("tool_calls") or []
    if not isinstance(pred_calls, list):
        pred_calls = []
    return {
        "id": sample_id,
        "score": 0.0,
        "hash_match": False,
        "M": 0,
        "U": len(pred_calls),
        "G": 0,
        "P": 0.0,
        "R": 0.0,
        "empty_gold": False,
        "empty_correct": False,
        "gold_has_ask": False,
        "ask_matched": False,
        "pred_calls": pred_calls,
        "gold_calls": [],
        "submitted_hash": str(prediction_row.get("state_hash") or ""),
        "gold_hash": "",
        "error": f"{type(exc).__name__}: {exc}",
    }


def _format_percent(value: float | None, numerator: int, denominator: int) -> str:
    if value is None:
        return f"n/a (n={denominator})"
    return f"{value:.2f}% ({numerator}/{denominator})"


def _short_json(value: Any, limit: int = 360) -> str:
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else text[:limit] + "..."


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score a LifeMate submission against labelled train/val JSONL",
    )
    parser.add_argument(
        "--submission",
        type=Path,
        required=True,
        help="Prediction JSONL from infer.py",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=None,
        help="Labelled JSONL (default: <dataset-root>/<split>/<split>.jsonl)",
    )
    parser.add_argument(
        "--split",
        default="train",
        help="Dataset split used to locate state.json / catalog (default: train)",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=DEFAULT_DATASET_ROOT,
        help=f"Directory containing <split>/ (default: {DEFAULT_DATASET_ROOT})",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=None,
        help="Tool catalog (default: <dataset-root>/<split>/<split>_tools_catalog.json)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional JSON report with summary and per-sample details",
    )
    parser.add_argument(
        "--show-errors",
        type=int,
        default=0,
        help="Print up to N mismatching samples (default: 0)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail if the submission has missing or extra sample IDs",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)

    try:  # line-buffered logs even when stdout is redirected to a file
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):  # pragma: no cover - exotic stdout
        pass

    dataset_root = args.dataset_root.expanduser().resolve()
    split_root = dataset_root / args.split
    labels_path = (
        args.labels.expanduser().resolve()
        if args.labels is not None
        else split_root / f"{args.split}.jsonl"
    )
    catalog_path = (
        args.catalog.expanduser()
        if args.catalog is not None
        else split_root / f"{args.split}_tools_catalog.json"
    )
    submission_path = args.submission.expanduser()

    if not labels_path.is_file():
        raise SystemExit(f"Labels not found: {labels_path}")
    if not submission_path.is_file():
        raise SystemExit(f"Submission not found: {submission_path}")
    if not catalog_path.is_file():
        raise SystemExit(f"Catalog not found: {catalog_path}")

    label_rows = load_jsonl(labels_path)
    prediction_rows = load_jsonl(submission_path)

    labels: dict[str, dict[str, Any]] = {}
    for row in label_rows:
        sample_id = str(row.get("id", "")).strip()
        if not sample_id:
            raise SystemExit(f"{labels_path}: a row has no 'id'")
        if sample_id in labels:
            raise SystemExit(f"{labels_path}: duplicate id {sample_id!r}")
        labels[sample_id] = row

    predictions: dict[str, dict[str, Any]] = {}
    for row in prediction_rows:
        sample_id = str(row.get("id", "")).strip()
        if not sample_id:
            raise SystemExit(f"{submission_path}: a row has no 'id'")
        if sample_id in predictions:
            raise SystemExit(f"{submission_path}: duplicate id {sample_id!r}")
        predictions[sample_id] = row

    missing = sorted(set(labels) - set(predictions))
    extra = sorted(set(predictions) - set(labels))
    if args.strict and (missing or extra):
        raise SystemExit(
            f"Strict mode: {len(missing)} missing prediction(s), "
            f"{len(extra)} extra prediction(s)"
        )

    sample_ids = [sample_id for sample_id in labels if sample_id in predictions]
    if not sample_ids:
        raise SystemExit(
            "No overlapping sample IDs between labels and submission; "
            "nothing to evaluate. public_test has no labels: generate the "
            "submission for the same split as --labels, for example "
            "`python infer.py --config configs/experiment_real.yaml "
            "--split train --limit 20 --output outputs/submission_train.jsonl`."
        )

    catalog = load_catalog(catalog_path)
    fuzzy_map = fuzzy_arguments(catalog)

    logger = get_logger("eval_local")
    started = time.perf_counter()
    log_block(
        logger,
        f"LifeMate local evaluation | {time.strftime('%Y-%m-%d %H:%M:%S')}",
        [
            ("submission", submission_path),
            ("labels", labels_path),
            ("split", f"{args.split} ({len(sample_ids)} overlapping sample(s))"),
            ("catalog", catalog_path),
            ("missing/extra", f"{len(missing)} / {len(extra)}"),
        ],
    )

    # Keep Dataset/ read-only and import the split's official simulator.
    if str(split_root) not in sys.path:
        sys.path.insert(0, str(split_root))
    try:
        from zaic_tools import ToolEnv  # type: ignore[import-not-found]
    except ImportError as exc:
        raise SystemExit(
            f"Cannot import zaic_tools from {split_root}: {exc}"
        ) from exc

    records: list[dict[str, Any]] = []
    replay_errors = 0
    replay = ProgressReporter(
        sample_ids,
        total=len(sample_ids),
        desc="replay",
        logger=logger,
        log_every=max(1, min(50, len(sample_ids) // 20)),
        unit="sample",
    )
    for sample_id in replay:
        # One malformed label/prediction must not abort the whole evaluation.
        try:
            record = _score_one(
                sample_id,
                labels[sample_id],
                predictions[sample_id],
                ToolEnv,
                dataset_root,
                args.split,
                fuzzy_map,
            )
        except Exception as exc:  # noqa: BLE001 - keep scoring the other samples
            replay_errors += 1
            print(
                f"WARNING: {sample_id}: cannot score "
                f"({type(exc).__name__}: {exc})",
                file=sys.stderr,
            )
            record = _failed_record(sample_id, predictions[sample_id], exc)
        records.append(record)
        replay.set_postfix_str(
            f"{sample_id} | score={record['score']:.3f} "
            f"hash={'Y' if record['hash_match'] else 'N'} "
            f"calls={len(record.get('pred_calls') or [])}"
        )

    n = len(records)
    state_matches = sum(1 for record in records if record["hash_match"])
    nonempty = [record for record in records if not record["empty_gold"]]
    nonempty_matches = sum(1 for record in nonempty if record["hash_match"])
    empty = [record for record in records if record["empty_gold"]]
    empty_correct = sum(1 for record in empty if record["empty_correct"])
    ask = [record for record in records if record["gold_has_ask"]]
    ask_matched = sum(1 for record in ask if record["ask_matched"])

    matched = sum(record["M"] for record in records)
    unmatched = sum(record["U"] for record in records)
    gold_total = sum(record["G"] for record in records)

    precision = matched / (matched + unmatched) if (matched + unmatched) else 0.0
    recall = matched / gold_total if gold_total else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    mean_score = 100.0 * sum(record["score"] for record in records) / n
    state_rate = 100.0 * state_matches / n
    nonempty_rate = (
        100.0 * nonempty_matches / len(nonempty) if nonempty else None
    )
    empty_rate = 100.0 * empty_correct / len(empty) if empty else None
    ask_rate = 100.0 * ask_matched / len(ask) if ask else None

    replay.close()
    elapsed = time.perf_counter() - started

    print("\n" + "=" * 76)
    print("LifeMate local evaluation")
    print("=" * 76)
    print(f"Submission : {submission_path}")
    print(f"Labels     : {labels_path}")
    print(f"Split      : {args.split}")
    print(
        f"Evaluated  : {n} sample(s)"
        f" | missing predictions: {len(missing)}"
        f" | extra predictions: {len(extra)}"
    )
    print("-" * 76)
    print(f"{'Metric':<40}{'Value':>34}")
    print("-" * 76)
    print(
        f"{'State Hash Match Rate':<40}"
        f"{f'{state_rate:.2f}% ({state_matches}/{n})':>34}"
    )
    if nonempty_rate is not None:
        print(
            f"{'  (non-empty gold only)':<40}"
            f"{f'{nonempty_rate:.2f}% ({nonempty_matches}/{len(nonempty)})':>34}"
        )
    print(f"{'Tool-call Micro Precision':<40}{f'{precision * 100:.2f}%':>34}")
    print(f"{'Tool-call Micro Recall':<40}{f'{recall * 100:.2f}%':>34}")
    print(f"{'Tool-call Micro F1':<40}{f'{f1 * 100:.2f}%':>34}")
    print(f"{'  M / U / G':<40}{f'{matched} / {unmatched} / {gold_total}':>34}")
    print(f"{'Official Mean Score':<40}{f'{mean_score:.2f} / 100':>34}")
    print(
        f"{'Out-of-scope Match Rate':<40}"
        f"{_format_percent(empty_rate, empty_correct, len(empty)):>34}"
    )
    print(
        f"{'sys.ask_missing_info Match Rate':<40}"
        f"{_format_percent(ask_rate, ask_matched, len(ask)):>34}"
    )
    print("-" * 76)

    if missing:
        print(
            f"WARNING: {len(missing)} label sample(s) have no prediction; "
            f"metrics only cover the {n} overlapping ID(s)."
        )
    if extra:
        print(f"WARNING: {len(extra)} prediction ID(s) are not in the labels.")
    if replay_errors:
        print(
            f"WARNING: {replay_errors} sample(s) could not be scored "
            "(see stderr); they count as score 0."
        )
    print(
        "Formula: non-empty gold -> hash gate + 2PR/(P+R); "
        "empty gold -> 1 iff no calls."
    )
    print(
        "Fuzzy args: catalog x-match=fuzzy, token-F1 > 0.6; "
        "non-fuzzy args must match exactly."
    )

    if args.show_errors > 0:
        mismatches = [
            record
            for record in records
            if (not record["hash_match"]) or record["score"] < 1.0
        ]
        print(f"\nMismatches (showing up to {args.show_errors}):")
        if not mismatches:
            print("  (none)")
        for record in mismatches[: args.show_errors]:
            print(
                f"- {record['id']}: score={record['score']:.4f}, "
                f"hash_match={record['hash_match']}, "
                f"M/U/G={record['M']}/{record['U']}/{record['G']}"
            )
            print(f"  pred: {_short_json(record['pred_calls'])}")
            print(f"  gold: {_short_json(record['gold_calls'])}")

    if args.out is not None:
        summary = {
            "submission": str(submission_path),
            "labels": str(labels_path),
            "split": args.split,
            "n": n,
            "missing_predictions": len(missing),
            "extra_predictions": len(extra),
            "state_hash_match_rate": round(state_rate, 2),
            "state_hash_match_rate_nonempty": (
                round(nonempty_rate, 2) if nonempty_rate is not None else None
            ),
            "precision": round(precision * 100, 2) if precision is not None else None,
            "recall": round(recall * 100, 2) if recall is not None else None,
            "f1": round(f1 * 100, 2) if f1 is not None else None,
            "M": matched,
            "U": unmatched,
            "G": gold_total,
            "official_mean_score": round(mean_score, 2),
            "out_of_scope_match_rate": (
                round(empty_rate, 2) if empty_rate is not None else None
            ),
            "out_of_scope_n": len(empty),
            "out_of_scope_correct": empty_correct,
            "ask_missing_info_match_rate": (
                round(ask_rate, 2) if ask_rate is not None else None
            ),
            "ask_missing_info_n": len(ask),
            "ask_missing_info_matched": ask_matched,
        }
        report = {
            "summary": summary,
            "missing_ids": missing,
            "extra_ids": extra,
            "samples": records,
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nReport: {args.out}")

    log_summary(
        logger,
        "Evaluation summary",
        [
            ("Samples", n),
            ("State hash match", f"{state_rate:.2f}%"),
            ("Official mean score", f"{mean_score:.2f} / 100"),
            ("Tool F1", f"{f1 * 100:.2f}%"),
            ("Replay errors", replay_errors),
            ("Total time", format_duration(elapsed)),
            ("Throughput", f"{n / max(elapsed, 1e-9):.2f} samples/s"),
            ("Report", str(args.out) if args.out is not None else "-"),
        ],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
