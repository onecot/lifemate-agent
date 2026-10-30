"""End-to-end LifeMate pipeline.

Data flow for one sample::

    audio_path --BaseASR.transcribe--> transcript
    transcript + sample context + env --BaseAgent.run--> (tool_calls, state_hash)

The pipeline itself does not create the environment: ``infer.py`` owns exactly
one ``zaic_tools.ToolEnv`` session per sample, as required by the competition
template.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .asr.base import BaseASR
from .llm.base import BaseAgent
from .types import Context, ToolCalls, ToolEnv

__all__ = ["LifeMatePipeline", "PipelineResult"]


@dataclass(frozen=True)
class PipelineResult:
    """Result of processing one sample.

    The timing fields are measured with :func:`time.perf_counter` inside
    :meth:`LifeMatePipeline.run`; they are not part of the submission format.
    """

    sample_id: str
    transcript: str
    tool_calls: ToolCalls
    state_hash: str
    asr_time: float = 0.0
    llm_time: float = 0.0
    total_time: float = 0.0


class LifeMatePipeline:
    """Wire an ASR plug-in to a tool-calling agent.

    Args:
        asr: Speech-recognition implementation.
        agent: Tool-calling agent implementation.
        catalog: Split tool catalog, forwarded to the agent for prompt building
            and tool-name repair.
    """

    def __init__(
        self,
        asr: BaseASR,
        agent: BaseAgent,
        catalog: Mapping[str, Any] | None = None,
    ) -> None:
        self.asr = asr
        self.agent = agent
        self.catalog = dict(catalog) if catalog else None

    def run(
        self,
        sample: Mapping[str, Any],
        audio_path: str | Path,
        env: ToolEnv,
    ) -> PipelineResult:
        """Process one sample.

        Args:
            sample: Decoded JSONL record with ``id``, ``audio``, ``context`` and
                optional ``history``.
            audio_path: Path to the sample's audio file.
            env: Fresh tool session for this sample.

        Returns:
            Transcript, canonical tool-call log and final state hash.
        """

        sample_id = str(sample.get("id", ""))
        started = time.perf_counter()
        transcript = self.asr.transcribe(str(audio_path), sample_id=sample_id)
        asr_time = time.perf_counter() - started

        context: Context = dict(sample.get("context") or {})
        history = sample.get("history")
        if history and "history" not in context:
            context["history"] = history
        if self.catalog is not None:
            # Available to agents that only receive the context object.
            context.setdefault("tools_catalog", self.catalog)

        llm_started = time.perf_counter()
        tool_calls, state_hash = self.agent.run(transcript, context, env)
        llm_time = time.perf_counter() - llm_started
        total_time = time.perf_counter() - started

        return PipelineResult(
            sample_id=sample_id,
            transcript=transcript,
            tool_calls=tool_calls,
            state_hash=state_hash,
            asr_time=asr_time,
            llm_time=llm_time,
            total_time=total_time,
        )
