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
import warnings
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
    #: Optional per-sample agent trace (turn counts, prompt tokens, guard
    #: decisions, stop reason).  ``infer.py`` writes it to ``trace.jsonl``.
    trace: dict[str, Any] | None = None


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

    # ------------------------------------------------------------------
    # History transcription
    # ------------------------------------------------------------------
    @staticmethod
    def _looks_like_audio(value: Any) -> bool:
        """Whether a history field points at an audio clip."""

        return str(value).lower().endswith(
            (".wav", ".mp3", ".flac", ".m4a", ".ogg", ".opus")
        )

    @staticmethod
    def _history_audio_path(
        value: Any,
        audio_path: str | Path,
        sample_audio: Any,
    ) -> Path:
        """Resolve a history clip path against the current split root.

        The dataset stores both the final request and history clips relative to
        ``Dataset/<split>/`` (``audio/<id>/<id>_u1.wav``).  ``run`` only gets the
        final ``audio_path``, so derive the split root from it and the sample's
        own ``audio`` field.  A basename fallback keeps ``FileASR`` working even
        when the WAV is not materialised on disk.
        """

        raw = Path(str(value))
        if raw.is_absolute():
            return raw

        final = Path(audio_path)
        sample_rel = Path(str(sample_audio)) if sample_audio else None
        root: Path | None = None
        if (
            sample_rel is not None
            and not sample_rel.is_absolute()
            and sample_rel.parts
            and len(final.parts) >= len(sample_rel.parts)
            and final.parts[-len(sample_rel.parts) :] == sample_rel.parts
        ):
            root = final.parents[len(sample_rel.parts) - 1]

        if root is not None:
            candidate = root / raw
            if candidate.is_file():
                return candidate

        candidate = final.parent / raw.name
        if candidate.is_file():
            return candidate

        return (root / raw) if root is not None else raw

    def _transcribe_history(
        self,
        history: Any,
        audio_path: str | Path,
        sample_id: str,
        sample_audio: Any,
    ) -> tuple[Any, float]:
        """Fill missing text on history user turns with the configured ASR.

        Every user turn that has an audio clip but no ``audio_text``/``text`` is
        transcribed.  The returned list is a copy, so the input sample is never
        mutated.  A missing/failed clip is warned about and left empty rather
        than aborting the whole batch.

        Returns:
            ``(history, elapsed_seconds)``.
        """

        if not isinstance(history, (list, tuple)):
            return history, 0.0

        transcribed: list[Any] = []
        elapsed = 0.0
        for turn in history:
            if not isinstance(turn, Mapping):
                transcribed.append(turn)
                continue

            item = dict(turn)
            if item.get("role") == "user":
                text = item.get("audio_text") or item.get("text")
                audio = item.get("audio")
                if not text and audio and self._looks_like_audio(audio):
                    path = self._history_audio_path(
                        audio,
                        audio_path,
                        sample_audio,
                    )
                    started = time.perf_counter()
                    try:
                        text = self.asr.transcribe(
                            str(path),
                            sample_id=sample_id,
                        )
                    except Exception as exc:  # noqa: BLE001 - keep the sample alive
                        warnings.warn(
                            "LifeMatePipeline: cannot transcribe history clip "
                            f"{path!r} for sample {sample_id!r}: "
                            f"{type(exc).__name__}: {exc}",
                            RuntimeWarning,
                            stacklevel=2,
                        )
                        text = ""
                    elapsed += time.perf_counter() - started
                    if text:
                        item["audio_text"] = text

            transcribed.append(item)
        return transcribed, elapsed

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

        context: Context = dict(sample.get("context") or {})
        history = (
            context.get("history")
            if "history" in context
            else sample.get("history")
        )
        if history:
            history, _history_time = self._transcribe_history(
                history,
                audio_path,
                sample_id,
                sample.get("audio"),
            )
            context["history"] = history
        asr_time = time.perf_counter() - started

        if self.catalog is not None:
            # Available to agents that only receive the context object.
            context.setdefault("tools_catalog", self.catalog)

        llm_started = time.perf_counter()
        tool_calls, state_hash = self.agent.run(transcript, context, env)
        llm_time = time.perf_counter() - llm_started
        total_time = time.perf_counter() - started

        agent_trace = getattr(self.agent, "last_trace", None)
        trace: dict[str, Any] = dict(agent_trace) if isinstance(agent_trace, dict) else {}
        trace.setdefault("turns", 1 if tool_calls else 0)
        trace.setdefault("stop_reason", "final")
        trace.setdefault("prompt_tokens", [])
        trace.setdefault("generated_tokens", [])
        trace.setdefault("rejected_calls", [])
        trace.setdefault("dropped_arguments", [])
        trace.setdefault("cache_hits", 0)
        trace.setdefault("context_trimmed", False)
        trace.setdefault("trimmed_history_turns", 0)
        trace.setdefault("trimmed_tool_groups", 0)
        trace["id"] = sample_id
        trace["transcript"] = transcript
        trace["tool_calls"] = tool_calls
        trace["state_hash"] = state_hash
        trace["asr_time"] = round(asr_time, 3)
        trace["llm_time"] = round(llm_time, 3)
        trace["total_time"] = round(total_time, 3)

        return PipelineResult(
            sample_id=sample_id,
            transcript=transcript,
            tool_calls=tool_calls,
            state_hash=state_hash,
            asr_time=asr_time,
            llm_time=llm_time,
            total_time=total_time,
            trace=trace,
        )
