#!/usr/bin/env python3
"""Prepare the 219-sample held-out dev harness for local scoring.

The SFT trainer writes ``checkpoints/llm/qwen3.5_sft_v1/dev.jsonl`` (samples
whose final or history calls touch a held-out app).  This script turns it into
a normal dataset split under ``tanlm/outputs/dev_eval/`` so the standard
``infer.py`` + ``scripts/eval_local.py`` flow can score the merged checkpoint:

    python scripts/prepare_dev_eval.py
    python infer.py --config configs/dev_v3_qwen35_sft.yaml \
        --split dev --dataset-root outputs/dev_eval \
        --output outputs/submission_dev_v3.jsonl
    python scripts/eval_local.py \
        --submission outputs/submission_dev_v3.jsonl \
        --labels outputs/dev_eval/dev/dev.jsonl \
        --split dev --dataset-root outputs/dev_eval \
        --out outputs/eval_dev_v3.json --show-errors 10

The dev split uses gold transcripts (``num_norm`` of ``audio_text``) so the
score isolates the LLM/agent from ASR errors.  Public-test history ASR is
tested separately by the real pipeline.

Only writes under ``tanlm/outputs/``; ``Dataset/`` stays read-only.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

TANLM = Path(__file__).resolve().parents[1]
DATASET = TANLM.parent / "Dataset"
DEV_SOURCE = TANLM / "checkpoints" / "llm" / "qwen3.5_sft_v1" / "dev.jsonl"
OUT_ROOT = TANLM / "outputs" / "dev_eval"
OUT_SPLIT = OUT_ROOT / "dev"
TRANSCRIBE = OUT_ROOT / "dev_transcribe.jsonl"

if str(TANLM) not in sys.path:
    sys.path.insert(0, str(TANLM))

from train.qwen35_format import num_norm  # noqa: E402


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _is_within(path: Path, root: Path) -> bool:
    """Whether ``path`` is ``root`` itself or lives underneath it.

    ``os.path.abspath`` is used instead of ``Path.resolve`` so an existing
    symlink is compared by its own location, not by the directory it points at.
    """

    absolute = Path(os.path.abspath(path))
    root_absolute = Path(os.path.abspath(root))
    try:
        absolute.relative_to(root_absolute)
    except ValueError:
        return False
    return True


def _symlink(target: Path, link: Path) -> None:
    """(Re)create ``link`` pointing at ``target``.

    Removing an existing entry is only allowed inside :data:`OUT_ROOT`; any
    other path aborts the run instead of deleting real data.
    """

    if not _is_within(link, OUT_ROOT):
        raise SystemExit(
            f"refusing to replace {link}: it is outside {OUT_ROOT}"
        )
    if link.is_symlink() or link.exists():
        if link.is_dir() and not link.is_symlink():
            shutil.rmtree(link)
        else:
            link.unlink()
    link.symlink_to(target)


def main() -> int:
    if not DEV_SOURCE.is_file():
        raise SystemExit(f"Dev file not found: {DEV_SOURCE}")

    items = _read_jsonl(DEV_SOURCE)
    OUT_SPLIT.mkdir(parents=True, exist_ok=True)

    _symlink(DATASET / "train" / "zaic_tools", OUT_SPLIT / "zaic_tools")
    _symlink(DATASET / "train" / "train_environment", OUT_SPLIT / "dev_environment")
    _symlink(DATASET / "train" / "audio", OUT_SPLIT / "audio")
    _symlink(
        DATASET / "train" / "train_tools_catalog.json",
        OUT_SPLIT / "dev_tools_catalog.json",
    )

    prepared = []
    records = []
    for item in items:
        copied = dict(item)
        history = []
        for turn in item.get("history") or []:
            turn_copy = dict(turn)
            if turn_copy.get("role") == "user":
                turn_copy["audio_text"] = num_norm(
                    str(turn_copy.get("audio_text") or turn_copy.get("text") or "")
                )
            history.append(turn_copy)
        copied["history"] = history
        prepared.append(copied)

        clips = [str(copied["audio"])]
        texts = [num_norm(str(copied.get("audio_text") or ""))]
        for turn in history:
            if turn.get("role") == "user" and turn.get("audio"):
                clips.append(str(turn["audio"]))
                texts.append(str(turn.get("audio_text") or ""))
        records.append({"id": copied["id"], "clips": clips, "text": texts})

    with (OUT_SPLIT / "dev.jsonl").open("w", encoding="utf-8") as out:
        for item in prepared:
            out.write(json.dumps(item, ensure_ascii=False) + "\n")

    with TRANSCRIBE.open("w", encoding="utf-8") as out:
        for record in records:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"dev samples : {len(prepared)}")
    print(f"dev clips   : {sum(len(record['clips']) for record in records)}")
    print(f"split root  : {OUT_SPLIT}")
    print(f"transcripts : {TRANSCRIBE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
