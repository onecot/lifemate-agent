"""Deterministic agent used by ``python infer.py --dry-run``.

It performs at most one harmless read call so the validator, grounding and
``env.call`` path are exercised end-to-end.  No model is loaded.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..types import Context, ToolCalls, ToolEnv
from ..utils.context import installed_tool_names
from ..validator.validator import ToolExecutor
from .base import BaseAgent

__all__ = ["DummyAgent"]

_DEFAULT_READ_TOOLS: tuple[str, ...] = (
    "smart_home.get_status",
    "weather.get_current",
    "calendar.list_events",
    "reminders.list",
    "alarm.list",
    "music.list_tracks",
    "contacts.list",
)


class DummyAgent(BaseAgent):
    """Call one safe read tool, then return the environment log.

    Args:
        max_turns: Kept for parity with real agents; the dummy uses at most one.
        catalog: Split catalog used for tool-name repair / grounding.
        call_read_tool: Set to ``False`` to produce an empty submission line.
        read_tools: Candidate read tools in priority order.
        drop_empty_arguments: Forwarded to :class:`ToolExecutor`.
        drop_optional_arguments: Forwarded to :class:`ToolExecutor`.
        ground_places: Forwarded to :class:`ToolExecutor`.
        repair_tool_names: Forwarded to :class:`ToolExecutor`.
    """

    def __init__(
        self,
        max_turns: int = 1,
        catalog: Mapping[str, Any] | None = None,
        call_read_tool: bool = True,
        read_tools: Sequence[str] | None = None,
        drop_empty_arguments: bool = True,
        drop_optional_arguments: bool = True,
        ground_places: bool = True,
        repair_tool_names: bool = True,
        **options: Any,
    ) -> None:
        del max_turns, options  # The dummy is intentionally single-step.
        self.catalog = catalog
        self.call_read_tool = call_read_tool
        self.read_tools = tuple(read_tools or _DEFAULT_READ_TOOLS)
        self.executor_options = {
            "drop_empty_arguments": drop_empty_arguments,
            "drop_optional_arguments": drop_optional_arguments,
            "ground_places": ground_places,
            "repair_tool_names": repair_tool_names,
        }

    def _candidate_read_tools(self, context: Context) -> list[str]:
        installed = installed_tool_names(context)
        return [tool_name for tool_name in self.read_tools if tool_name in installed]

    def run(
        self,
        transcript: str,
        context: Context,
        env: ToolEnv,
    ) -> tuple[ToolCalls, str]:
        """Optionally call one read tool and return the canonical log/hash."""

        del transcript
        executor = ToolExecutor(env, self.catalog, **self.executor_options)
        if self.call_read_tool:
            # Try candidates until one validates; invalid candidates never
            # reach env.call(), so they cannot pollute the submission.
            for tool_name in self._candidate_read_tools(context):
                if executor.call(tool_name, {}, context).executed:
                    break
        return env.get_tool_calls(), env.get_state_hash()
