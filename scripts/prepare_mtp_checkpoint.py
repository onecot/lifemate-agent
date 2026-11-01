#!/usr/bin/env python3
"""Restore the Qwen3.5 MTP head into a merged text checkpoint.

``train/export_model.py`` merged the LoRA adapter with
``AutoModelForCausalLM(Qwen3_5ForCausalLM)``.  That path saves only the target
text model, so the base checkpoint's ``mtp.*`` tensors (needed by vLLM's
``speculative_config={"method": "mtp"}``) are absent.

This script copies those tensors from the original base checkpoint (read from
``export_report.json`` by default) into a third safetensors shard and rewrites
``model.safetensors.index.json``.  The existing text shards are linked under
``model-0000X-of-00003`` names; their bytes are never modified.  Transformers'
``Qwen3_5ForCausalLM`` already ignores ``mtp.*`` on load, so the checkpoint
stays usable by the transformers pipeline.

Usage::

    python scripts/prepare_mtp_checkpoint.py \
        --checkpoint checkpoints/llm/qwen3.5_sft_v1/merged

Only writes inside ``tanlm/``.  The base checkpoint is read-only.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

try:
    from safetensors import safe_open
    from safetensors.torch import save_file
except ImportError as exc:  # pragma: no cover - run with the vLLM env
    raise SystemExit(
        "prepare_mtp_checkpoint.py requires `safetensors`; run it with "
        "env/vllm-py312/.../bin/python"
    ) from exc

_SHARD_RE = re.compile(r"^(model)-(\d+)-of-(\d+)\.safetensors$")


def _write_json_atomic(path: Path, value: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _load_mtp_tensors(
    base: Path,
    weight_map: dict[str, str],
) -> dict[str, Any]:
    """Load only the ``mtp.*`` tensors from the base shards."""

    by_shard: dict[str, list[str]] = {}
    for key, shard in weight_map.items():
        if key.startswith("mtp."):
            by_shard.setdefault(shard, []).append(key)
    if not by_shard:
        raise SystemExit(f"No mtp.* tensors found in {base}")

    tensors: dict[str, Any] = {}
    for shard, keys in sorted(by_shard.items()):
        shard_path = base / shard
        if not shard_path.is_file():
            raise SystemExit(f"Missing base shard: {shard_path}")
        with safe_open(str(shard_path), framework="pt", device="cpu") as handle:
            for key in sorted(keys):
                tensors[key] = handle.get_tensor(key)
    return tensors


def _target_shard_names(
    checkpoint: Path,
    weight_map: dict[str, str],
    total_shards: int,
) -> dict[str, str]:
    """Map old shard names to ``model-0000X-of-0000Y`` names."""

    mapping: dict[str, str] = {}
    for shard in sorted(set(weight_map.values())):
        match = _SHARD_RE.match(shard)
        if not match:
            # Unknown layout: keep the name and put MTP in a separate shard.
            mapping[shard] = shard
            continue
        index = int(match.group(2))
        target = f"model-{index:05d}-of-{total_shards:05d}.safetensors"
        mapping[shard] = target
        source = checkpoint / shard
        link = checkpoint / target
        if target == shard:
            continue
        if link.exists() or link.is_symlink():
            if not link.resolve() == source.resolve():
                raise SystemExit(
                    f"{link} already exists and does not point to {source}"
                )
            continue
        link.symlink_to(shard)
    return mapping


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/llm/qwen3.5_sft_v1/merged"),
        help="Merged text checkpoint to repair (default: v3 merged directory)",
    )
    parser.add_argument(
        "--base",
        type=Path,
        default=None,
        help="Base Qwen3.5 checkpoint (default: export_report.json['base'])",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rewrite the MTP shard/index even if mtp.* keys already exist",
    )
    args = parser.parse_args(argv)

    checkpoint = args.checkpoint.expanduser().resolve()
    index_path = checkpoint / "model.safetensors.index.json"
    if not index_path.is_file():
        raise SystemExit(f"Missing index: {index_path}")

    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = dict(index.get("weight_map") or {})
    if any(key.startswith("mtp.") for key in weight_map) and not args.force:
        print(f"{checkpoint} already contains mtp.* weights; nothing to do.")
        return 0

    base = args.base
    if base is None:
        report_path = checkpoint / "export_report.json"
        if not report_path.is_file():
            raise SystemExit(
                "Cannot find export_report.json; pass --base explicitly."
            )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        base = Path(str(report["base"]))
    base = base.expanduser().resolve()
    base_index_path = base / "model.safetensors.index.json"
    if not base_index_path.is_file():
        raise SystemExit(f"Missing base index: {base_index_path}")
    base_index = json.loads(base_index_path.read_text(encoding="utf-8"))
    base_map: dict[str, str] = dict(base_index.get("weight_map") or {})

    mtp_tensors = _load_mtp_tensors(base, base_map)
    mtp_keys = sorted(mtp_tensors)
    print(f"Loaded {len(mtp_keys)} mtp.* tensors from {base}")

    # Existing shards keep their bytes; expose them under an of-00003 name.
    existing_shards = sorted(set(weight_map.values()))
    total_shards = max(
        [int(m.group(2)) for name in existing_shards if (m := _SHARD_RE.match(name))]
        or [0]
    ) + 1
    if total_shards < 3:
        total_shards = 3
    shard_map = _target_shard_names(checkpoint, weight_map, total_shards)

    mtp_shard = f"model-{total_shards:05d}-of-{total_shards:05d}.safetensors"
    mtp_path = checkpoint / mtp_shard
    save_file(
        mtp_tensors,
        str(mtp_path),
        metadata={"format": "pt", "source": str(base)},
    )
    print(f"Wrote {mtp_path} ({mtp_path.stat().st_size / 1e6:.1f} MB)")

    new_map = {key: shard_map[shard] for key, shard in weight_map.items()}
    for key in mtp_keys:
        new_map[key] = mtp_shard

    old_meta = index.get("metadata") or {}
    extra_size = sum(
        int(tensor.numel()) * int(tensor.element_size())
        for tensor in mtp_tensors.values()
    )
    extra_params = sum(int(tensor.numel()) for tensor in mtp_tensors.values())
    new_index = {
        "metadata": {
            **old_meta,
            "total_size": int(old_meta.get("total_size") or 0) + extra_size,
            "total_parameters": int(old_meta.get("total_parameters") or 0)
            + extra_params,
            "mtp_shard": mtp_shard,
            "mtp_tensors": len(mtp_keys),
        },
        "weight_map": dict(sorted(new_map.items())),
    }

    backup = checkpoint / "model.safetensors.index.json.pre_mtp"
    if not backup.exists():
        shutil.copy2(index_path, backup)
        print(f"Backed up index to {backup}")
    _write_json_atomic(index_path, new_index)
    print(
        f"Updated {index_path}: {len(new_map)} weights, "
        f"{total_shards} shards, +{extra_size / 1e6:.1f} MB MTP"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
