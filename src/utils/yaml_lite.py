"""A tiny, dependency-free YAML subset loader.

The competition virtual environment does not ship PyYAML, so the skeleton uses
this loader for ``configs/default.yaml``.  It intentionally supports only the
features used by configuration files:

* nested mappings indented with spaces;
* ``key: scalar`` entries;
* comments introduced by ``#`` outside quotes;
* strings (plain or quoted), integers, floats, booleans, ``null``;
* flow sequences such as ``[a, b, c]``.

It is **not** a general YAML implementation.  If the project later adds
PyYAML, :func:`load_yaml` can be replaced by ``yaml.safe_load`` without
changing the rest of the code.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any, TypeAlias

__all__ = ["YamlLiteError", "load_yaml"]

_Line: TypeAlias = tuple[int, str, int]  # (indent, content, 1-based line number)

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(
    r"^[+-]?(?:\d+\.\d*|\.\d+|\d+[eE][+-]?\d+|\d+\.\d*[eE][+-]?\d+)$"
)
_NULL_VALUES = {"null", "none", "~"}
_TRUE_VALUES = {"true", "yes", "on"}
_FALSE_VALUES = {"false", "no", "off"}


class YamlLiteError(ValueError):
    """Raised when the input is outside the supported YAML subset."""


def _strip_comment(line: str) -> str:
    """Remove a trailing ``#`` comment while respecting quoted strings."""

    quote: str | None = None
    escaped = False
    for index, char in enumerate(line):
        if escaped:
            escaped = False
            continue
        if quote == '"' and char == "\\":
            escaped = True
            continue
        if quote is not None:
            if char == quote:
                quote = None
            continue
        if char in {"'", '"'}:
            quote = char
        elif char == "#":
            return line[:index]
    return line


def _tokenize(text: str) -> list[_Line]:
    """Convert raw YAML text into ``(indent, content, line_number)`` tuples."""

    tokens: list[_Line] = []
    for line_number, raw in enumerate(text.splitlines(), start=1):
        leading = raw[: len(raw) - len(raw.lstrip(" \t"))]
        if "\t" in leading:
            raise YamlLiteError(
                f"line {line_number}: tabs are not allowed for indentation"
            )
        content = _strip_comment(raw).rstrip()
        if not content.strip():
            continue
        indent = len(content) - len(content.lstrip(" "))
        tokens.append((indent, content.strip(), line_number))
    return tokens


def _split_flow(text: str) -> list[str]:
    """Split a comma-separated flow value, respecting quotes and nesting."""

    parts: list[str] = []
    buffer: list[str] = []
    quote: str | None = None
    depth = 0
    escaped = False

    for char in text:
        if escaped:
            buffer.append(char)
            escaped = False
            continue
        if quote == '"' and char == "\\":
            buffer.append(char)
            escaped = True
            continue
        if quote is not None:
            buffer.append(char)
            if char == quote:
                quote = None
            continue
        if char in {"'", '"'}:
            quote = char
            buffer.append(char)
        elif char in "[{(":
            depth += 1
            buffer.append(char)
        elif char in "]})":
            depth -= 1
            buffer.append(char)
        elif char == "," and depth == 0:
            parts.append("".join(buffer).strip())
            buffer = []
        else:
            buffer.append(char)

    tail = "".join(buffer).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_scalar(text: str) -> Any:
    """Parse one scalar / flow value."""

    text = text.strip()
    if not text:
        return None

    lowered = text.lower()
    if lowered in _NULL_VALUES:
        return None
    if lowered in _TRUE_VALUES:
        return True
    if lowered in _FALSE_VALUES:
        return False

    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(part) for part in _split_flow(inner)]

    if text.startswith("{") and text.endswith("}"):
        # Inline mappings are uncommon in this project; accept Python dict
        # literals (quoted keys/values) and fall back to a raw string.
        try:
            value = ast.literal_eval(text)
        except (SyntaxError, ValueError):
            return text
        return value

    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        try:
            return ast.literal_eval(text)
        except (SyntaxError, ValueError):
            return text[1:-1]

    if _INT_RE.match(text):
        return int(text)
    if _FLOAT_RE.match(text):
        return float(text)
    return text


def _parse_key(text: str, line_number: int) -> str:
    key = _parse_scalar(text)
    if not isinstance(key, str) or not key:
        raise YamlLiteError(f"line {line_number}: invalid mapping key {text!r}")
    return key


def _parse_list(lines: list[_Line], index: int, indent: int) -> tuple[list[Any], int]:
    """Parse a block sequence at ``indent``."""

    values: list[Any] = []
    while index < len(lines):
        line_indent, content, line_number = lines[index]
        if line_indent < indent:
            break
        if line_indent > indent:
            raise YamlLiteError(
                f"line {line_number}: unexpected indentation inside a list"
            )
        if not content.startswith("-"):
            break
        if content != "-" and not content.startswith("- "):
            raise YamlLiteError(f"line {line_number}: invalid list item {content!r}")

        item = content[1:].strip()
        index += 1
        if not item:
            if index < len(lines) and lines[index][0] > indent:
                child_indent = lines[index][0]
                if lines[index][1].startswith("-"):
                    child, index = _parse_list(lines, index, child_indent)
                else:
                    child, index = _parse_block(lines, index, child_indent)
                values.append(child)
            else:
                values.append(None)
            continue

        # ``- key: value`` is parsed as a one-key mapping.  Nested continuation
        # lines for that mapping are outside the subset used by this project.
        key, separator, rest = item.partition(":")
        if separator and not item.startswith(("'", '"', "[", "{")):
            mapping: dict[str, Any] = {}
            key_text = key.strip()
            mapping[_parse_key(key_text, line_number)] = _parse_scalar(rest)
            values.append(mapping)
        else:
            values.append(_parse_scalar(item))
    return values, index


def _parse_block(lines: list[_Line], index: int, indent: int) -> tuple[dict[str, Any], int]:
    """Parse a block mapping at ``indent``."""

    result: dict[str, Any] = {}
    while index < len(lines):
        line_indent, content, line_number = lines[index]
        if line_indent < indent:
            break
        if line_indent > indent:
            raise YamlLiteError(
                f"line {line_number}: unexpected indentation {line_indent} "
                f"(expected {indent})"
            )
        if content.startswith("-"):
            raise YamlLiteError(
                f"line {line_number}: a list cannot be a mapping key"
            )

        key_text, separator, rest = content.partition(":")
        if not separator:
            raise YamlLiteError(
                f"line {line_number}: expected 'key: value', got {content!r}"
            )
        key = _parse_key(key_text, line_number)
        rest = rest.strip()
        index += 1

        if rest:
            result[key] = _parse_scalar(rest)
            continue

        if index < len(lines) and lines[index][0] > indent:
            child_indent = lines[index][0]
            if lines[index][1].startswith("-"):
                result[key], index = _parse_list(lines, index, child_indent)
            else:
                result[key], index = _parse_block(lines, index, child_indent)
        else:
            result[key] = None

    return result, index


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file whose root is a mapping.

    Args:
        path: File to read.

    Returns:
        Parsed mapping.  An empty file yields ``{}``.

    Raises:
        YamlLiteError: If the file uses syntax outside the supported subset.
    """

    file_path = Path(path)
    text = file_path.read_text(encoding="utf-8")
    lines = _tokenize(text)
    if not lines:
        return {}
    if lines[0][0] != 0:
        raise YamlLiteError(
            f"{file_path}: line {lines[0][2]}: root mapping must start at column 0"
        )

    value, index = _parse_block(lines, 0, 0)
    if index != len(lines):
        _, _, line_number = lines[index]
        raise YamlLiteError(f"{file_path}: line {line_number}: could not parse input")
    if not isinstance(value, dict):
        raise YamlLiteError(f"{file_path}: root value must be a mapping")
    return value
