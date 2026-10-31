"""Tool-calling agent plug-in contract."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Tuple

from ..types import Context, ToolCalls, ToolEnv

__all__ = ["BaseAgent"]


class BaseAgent(ABC):
    """Run a transcript through an LLM that can call LifeMate tools.

    The agent owns the reasoning loop but **not** the environment.  ``env`` is
    created once per sample by ``infer.py``; the agent validates and executes
    calls through it, then returns the canonical call log and final state hash
    used by the submission file.
    """

    @abstractmethod
    def run(
        self,
        transcript: str,
        context: Context,
        env: ToolEnv,
    ) -> Tuple[ToolCalls, str]:
        """Execute the request and return ``(tool_calls, state_hash)``.

        Args:
            transcript: ASR output for this sample.
            context: Per-sample context from the input JSONL (time, profile,
                installed apps, ...).
            env: Tool session for exactly this sample.

        Returns:
            ``tool_calls`` is normally ``env.get_tool_calls()``; ``state_hash``
            is normally ``env.get_state_hash()``.  Both are written verbatim to
            ``outputs/submission.jsonl``.
        """
        raise NotImplementedError
