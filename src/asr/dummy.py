"""Deterministic ASR used by ``python infer.py --dry-run``."""

from __future__ import annotations

from pathlib import Path

from .base import BaseASR

__all__ = ["DummyASR"]


class DummyASR(BaseASR):
    """Return a fixed transcript without reading audio or loading a model.

    Args:
        transcript: Optional fixed text.  When omitted, the file name is used so
            logs still show which sample was processed.
    """

    def __init__(self, transcript: str | None = None) -> None:
        self._transcript = str(transcript).strip() if transcript else None

    def transcribe(self, audio_path: str, sample_id: str | None = None) -> str:
        """Return the configured mock transcript."""

        if self._transcript:
            return self._transcript
        return f"[dry-run] {Path(audio_path).name}"
