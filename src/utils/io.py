"""Small JSON / JSONL helpers used by the inference runner."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

__all__ = [
    "ensure_parent",
    "read_json",
    "read_jsonl",
    "resolve_path",
    "write_jsonl",
]


def resolve_path(value: str | Path, base: str | Path) -> Path:
    """Resolve ``value`` against ``base`` unless it is already absolute."""

    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    return Path(base).expanduser() / path


def ensure_parent(path: str | Path) -> Path:
    """Create the parent directory of ``path`` and return the path."""

    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    return file_path


def read_json(path: str | Path) -> Any:
    """Read a UTF-8 JSON document."""

    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Yield one decoded object per non-empty JSONL line.

    Raises:
        ValueError: If a line is not valid JSON.
    """

    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                item = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path}:{line_number}: invalid JSON ({exc.msg})"
                ) from exc
            if not isinstance(item, dict):
                raise ValueError(
                    f"{path}:{line_number}: expected a JSON object, "
                    f"got {type(item).__name__}"
                )
            yield item


def write_jsonl(
    path: str | Path,
    records: Iterable[Mapping[str, Any]],
) -> int:
    """Write ``records`` as UTF-8 JSONL and return the number of lines."""

    file_path = ensure_parent(path)
    count = 0
    with file_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count
