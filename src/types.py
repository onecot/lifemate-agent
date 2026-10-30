"""Shared type aliases and the structural tool-environment interface.

The competition runtime exposes ``zaic_tools.ToolEnv`` as a factory returning a
``Session`` object.  The pipeline only depends on the four methods below, so a
:class:`typing.Protocol` keeps the plug-ins decoupled from the concrete
``zaic_tools`` package (and makes the dry-run mock trivial to write).
"""

from __future__ import annotations

from typing import Any, Protocol, TypeAlias, runtime_checkable

__all__ = [
    "Context",
    "ToolCall",
    "ToolCalls",
    "ToolEnv",
    "ToolResult",
    "ValidationResult",
]

#: One entry of ``env.get_tool_calls()``: ``{"name": ..., "arguments": {...}}``.
ToolCall: TypeAlias = dict[str, Any]
ToolCalls: TypeAlias = list[ToolCall]

#: Result returned by ``env.call()``.  Tools always return a dict.
ToolResult: TypeAlias = dict[str, Any]

#: Result returned by ``env.validate()``.
ValidationResult: TypeAlias = dict[str, Any]

#: Per-sample context from the input JSONL (time, profile, installed apps, ...).
Context: TypeAlias = dict[str, Any]


@runtime_checkable
class ToolEnv(Protocol):
    """The part of ``zaic_tools.Session`` used by the pipeline.

    One instance represents exactly one sample.  It owns the simulator state
    and records every call for the submission line.
    """

    def validate(self, name: str, arguments: dict[str, Any] | None = None) -> ValidationResult:
        """Check a call against the catalog without executing it."""

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> ToolResult:
        """Execute a tool call and update the in-memory state."""

    def get_tool_calls(self) -> list[ToolCall]:
        """Return every call made so far, including rejected ones."""

    def get_state_hash(self) -> str:
        """Return the canonical hash of the current state."""
