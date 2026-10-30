"""Speech-recognition plug-in contract."""

from __future__ import annotations

from abc import ABC, abstractmethod

__all__ = ["BaseASR"]


class BaseASR(ABC):
    """Convert one audio file into a Vietnamese transcript.

    The pipeline calls :meth:`transcribe` exactly once per sample.  Implementations
    may lazily load their model on the first call; the dry-run path uses
    :class:`src.asr.dummy.DummyASR`, which never loads anything.
    """

    @abstractmethod
    def transcribe(self, audio_path: str) -> str:
        """Return the transcript of ``audio_path``.

        Args:
            audio_path: Absolute or relative path to the sample's ``.wav`` file.

        Returns:
            Plain text recognized from the audio.  An empty string is valid when
            the clip contains no speech.
        """
        raise NotImplementedError
