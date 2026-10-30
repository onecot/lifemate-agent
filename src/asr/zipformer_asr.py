"""ZipFormer ASR plug-in skeleton.

The real implementation is intentionally isolated behind ``_load_model`` and
``_decode_audio``.  This keeps the rest of the pipeline runnable in the
competition virtual environment, which does not contain torch / transformers /
numpy.  Fill in the two hooks with the team's ZipFormer checkpoint layout and
decoding code; the public contract stays :meth:`BaseASR.transcribe`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import BaseASR

__all__ = ["ZipformerASR"]


class ZipformerASR(BaseASR):
    """Lazy-loading ZipFormer recognizer.

    Args:
        model_path: Checkpoint directory or Hugging Face model id.
        device: ``cpu``, ``cuda``, ``cuda:0``, ...
        sample_rate: Expected input sample rate in Hz.
        language: Language hint passed to the model / prompt.
        chunk_size: Chunk length in seconds for streaming encoders.
        **options: Extra model-specific options kept by the factory.

    Raises:
        ValueError: If ``model_path`` is empty.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        sample_rate: int = 16_000,
        language: str = "vi",
        chunk_size: float = 1.0,
        **options: Any,
    ) -> None:
        if not model_path:
            raise ValueError("ZipformerASR requires a non-empty model_path")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")

        self.model_path = model_path
        self.device = device
        self.sample_rate = sample_rate
        self.language = language
        self.chunk_size = chunk_size
        self.options = options

        self._model: Any = None
        self._tokenizer: Any = None

    def _load_model(self) -> tuple[Any, Any]:
        """Instantiate the acoustic model and tokenizer.

        Integration point:
            1. Import the ZipFormer encoder/decoder used by the team.
            2. Load ``self.model_path`` onto ``self.device``.
            3. Return ``(model, tokenizer_or_processor)``.

        The skeleton fails with a clear message instead of silently returning
        garbage.  Use ``asr.name: dummy`` (or ``--dry-run``) to test the
        pipeline without model dependencies.
        """

        try:
            import torch  # noqa: F401  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - depends on environment
            raise RuntimeError(
                "ZipformerASR requires torch and the team's ZipFormer package. "
                "Install them in the real inference environment, or use "
                "`python infer.py --dry-run`."
            ) from exc

        raise NotImplementedError(
            "ZipformerASR._load_model is a skeleton: load the ZipFormer "
            f"checkpoint at {self.model_path!r} here."
        )

    def _decode_audio(self, audio_path: str) -> Any:
        """Read ``audio_path`` as a mono float waveform at ``self.sample_rate``.

        Integration point: use soundfile / torchaudio / librosa, resample when
        needed, and return the tensor expected by the encoder.
        """

        if not Path(audio_path).is_file():
            raise FileNotFoundError(f"audio file not found: {audio_path}")
        raise NotImplementedError(
            "ZipformerASR._decode_audio is a skeleton: decode and resample the "
            "waveform here."
        )

    def _ensure_loaded(self) -> None:
        """Load the model once, on first use."""

        if self._model is None:
            self._model, self._tokenizer = self._load_model()

    def transcribe(self, audio_path: str) -> str:
        """Transcribe one audio file with ZipFormer.

        Args:
            audio_path: Path to the sample audio.

        Returns:
            Vietnamese transcript produced by the model.
        """

        self._ensure_loaded()
        waveform = self._decode_audio(audio_path)
        raise NotImplementedError(
            "ZipformerASR.transcribe is a skeleton: run the encoder/decoder on "
            f"the waveform ({type(waveform).__name__}) and decode tokens to text."
        )
