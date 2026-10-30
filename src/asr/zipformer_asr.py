"""ZipFormer ASR plug-in backed by a TorchScript checkpoint.

The implementation follows the competition's ``hynt/ZipFormer-150M-CR-CTC-RNNT-6000h``
layout:

* ``jit_script.pt``: TorchScript encoder / decoder / joiner;
* ``bpe.model``: SentencePiece tokenizer.

Weights are resolved from ``tanlm/checkpoints/asr/`` by default.  When the
directory is missing or incomplete and a ``repo_id`` is configured, the
checkpoint is downloaded from the Hugging Face Hub into that directory.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

from ..utils.checkpoints import (
    default_checkpoint_dir,
    looks_like_repo_id,
    resolve_checkpoint,
)
from ..utils.device import resolve_device
from ..utils.paths import configure_hf_environment, resolve_project_path
from .base import BaseASR

__all__ = ["ZipformerASR"]

#: Files required to run the TorchScript ZipFormer checkpoint offline.
_REQUIRED_FILES = ("jit_script.pt", "bpe.model")


class ZipformerASR(BaseASR):
    """Lazy-loading ZipFormer recognizer.

    Args:
        model_path: Local checkpoint directory/file, or a Hugging Face repo id.
            Relative paths are resolved from ``tanlm/``.
        repo_id: Optional Hub repository used when ``model_path`` is missing or
            incomplete.
        revision: Hub branch/tag/commit.
        local_files_only: Never contact the Hub.
        device: ``cpu``, ``cuda``, ``cuda:0`` or ``auto``.
        sample_rate: Expected input sample rate in Hz.
        language: Language hint kept for parity with other ASR plug-ins.
        bpe_path: Optional SentencePiece model; defaults to
            ``<model_dir>/bpe.model``.
        hf_home: Hugging Face cache root (defaults to
            ``tanlm/.cache/huggingface``).
        token: Hub token; defaults to ``$HF_TOKEN``.
        download: Set to ``False`` to disable automatic downloads.
        num_mel_bins: Kaldi fbank dimension expected by the encoder.
        lowercase: Lower-case the all-caps ZipFormer output.
        **options: Extra model-specific options kept by the factory.

    Raises:
        ValueError: If neither ``model_path`` nor ``repo_id`` is provided.
    """

    def __init__(
        self,
        model_path: str = "",
        *,
        repo_id: str = "",
        revision: str = "",
        local_files_only: bool = False,
        device: str = "cpu",
        sample_rate: int = 16_000,
        language: str = "vi",
        bpe_path: str | None = None,
        hf_home: str | None = None,
        token: str | None = None,
        download: bool = True,
        num_mel_bins: int = 80,
        lowercase: bool = True,
        **options: Any,
    ) -> None:
        # Accept a Hub repo id directly in ``model_path``.
        if model_path and not Path(model_path).exists() and looks_like_repo_id(model_path):
            repo_id = repo_id or model_path
            model_path = ""

        if not model_path and not repo_id:
            raise ValueError("ZipformerASR requires model_path or repo_id")
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if num_mel_bins <= 0:
            raise ValueError("num_mel_bins must be positive")

        self.model_path = str(model_path)
        self.repo_id = repo_id
        self.revision = revision
        self.local_files_only = local_files_only
        self.device = device
        self.sample_rate = sample_rate
        self.language = language
        self.bpe_path = bpe_path
        self.hf_home = hf_home
        self.token = token
        self.download = download
        self.num_mel_bins = num_mel_bins
        self.lowercase = lowercase
        self.options = options

        self._model: Any = None
        self._tokenizer: Any = None
        self._model_file: Path | None = None
        self._bpe_file: Path | None = None

    # ------------------------------------------------------------------
    # Checkpoint resolution
    # ------------------------------------------------------------------
    def _resolve_files(self) -> tuple[Path, Path]:
        """Locate ``jit_script.pt`` and ``bpe.model``, downloading if needed."""

        if self._model_file is not None and self._bpe_file is not None:
            return self._model_file, self._bpe_file

        if self.model_path:
            target = resolve_project_path(self.model_path)
        elif self.repo_id:
            target = default_checkpoint_dir("asr", self.repo_id)
        else:  # pragma: no cover - guarded by __init__
            raise ValueError("ZipformerASR requires model_path or repo_id")

        resolved = resolve_checkpoint(
            self.model_path or None,
            target_dir=target,
            repo_id=self.repo_id,
            kind="asr",
            revision=self.revision or None,
            token=self.token,
            local_files_only=self.local_files_only,
            download=self.download,
            required_files=_REQUIRED_FILES,
            hf_home=self.hf_home,
        )

        if resolved.is_file():
            model_file = resolved
            model_dir = resolved.parent
        else:
            model_dir = resolved
            model_file = model_dir / "jit_script.pt"
            if not model_file.is_file():
                candidates = sorted(model_dir.glob("*.pt"))
                if not candidates:
                    raise FileNotFoundError(
                        f"No TorchScript checkpoint (*.pt) found in {model_dir}"
                    )
                model_file = candidates[0]

        if self.bpe_path:
            raw_bpe = Path(self.bpe_path).expanduser()
            if raw_bpe.is_absolute():
                bpe_file = raw_bpe
            else:
                # Accept paths relative to tanlm/ (the YAML convention) and
                # paths relative to the checkpoint directory.
                project_candidate = resolve_project_path(raw_bpe)
                bpe_file = (
                    project_candidate
                    if project_candidate.is_file()
                    else model_dir / raw_bpe
                )
        else:
            bpe_file = model_dir / "bpe.model"

        if not model_file.is_file():
            raise FileNotFoundError(f"ZipFormer checkpoint not found: {model_file}")
        if not bpe_file.is_file():
            raise FileNotFoundError(
                f"SentencePiece model not found: {bpe_file}. "
                "Set `asr.options.bpe_path` or place bpe.model next to jit_script.pt."
            )

        self._model_file = model_file
        self._bpe_file = bpe_file
        return model_file, bpe_file

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------
    def _load_model(self) -> tuple[Any, Any]:
        """Load the TorchScript model and SentencePiece processor."""

        configure_hf_environment(self.hf_home, force=bool(self.hf_home))
        try:
            import sentencepiece as spm  # type: ignore[import-not-found]
            import torch  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "ZipformerASR requires torch and sentencepiece. Install them in "
                "the real inference environment, or use `python infer.py --dry-run`."
            ) from exc

        model_file, bpe_file = self._resolve_files()
        self.device = resolve_device(self.device)

        try:
            torch._C._jit_set_profiling_executor(False)
        except AttributeError:  # pragma: no cover - older torch
            pass

        try:
            model = torch.jit.load(str(model_file), map_location=self.device).eval()
        except RuntimeError as exc:
            if self.device.startswith("cuda") and "out of memory" in str(exc).lower():
                torch.cuda.empty_cache()
                self.device = "cpu"
                model = torch.jit.load(str(model_file), map_location="cpu").eval()
            else:
                raise

        tokenizer = spm.SentencePieceProcessor(model_file=str(bpe_file))
        return model, tokenizer

    def load(self) -> None:
        """Eagerly load the checkpoint (useful for smoke tests)."""

        self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        """Load the model once, on first use."""

        if self._model is None:
            self._model, self._tokenizer = self._load_model()

    # ------------------------------------------------------------------
    # Audio decoding
    # ------------------------------------------------------------------
    def _decode_audio(self, audio_path: str) -> Any:
        """Read ``audio_path`` as a mono float32 waveform at ``sample_rate``."""

        path = Path(audio_path)
        if not path.is_file():
            raise FileNotFoundError(f"audio file not found: {audio_path}")

        try:
            import soundfile as sf  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "ZipformerASR requires soundfile to read WAV files. "
                "Install it with `pip install soundfile`."
            ) from exc

        waveform, original_rate = sf.read(str(path), dtype="float32", always_2d=False)
        if getattr(waveform, "ndim", 1) > 1:
            waveform = waveform.mean(axis=1)
        if original_rate != self.sample_rate:
            waveform = self._resample(waveform, original_rate, self.sample_rate)
        return waveform

    def _resample(self, waveform: Any, original_rate: int, target_rate: int) -> Any:
        """Resample a mono waveform, preferring torchaudio and falling back to numpy."""

        if original_rate == target_rate:
            return waveform

        try:
            import torch  # type: ignore[import-not-found]
            import torchaudio  # type: ignore[import-not-found]

            tensor = torch.as_tensor(waveform, dtype=torch.float32)
            resampler = torchaudio.transforms.Resample(
                orig_freq=original_rate,
                new_freq=target_rate,
            )
            return resampler(tensor).numpy()
        except Exception:
            # torchaudio is optional at runtime; numpy interpolation is adequate
            # for the rare case of a non-16 kHz clip.
            import numpy as np  # type: ignore[import-not-found]

            samples = np.asarray(waveform, dtype=np.float32)
            if samples.size == 0:
                return samples
            duration = samples.shape[0] / float(original_rate)
            target_length = max(1, int(round(duration * target_rate)))
            old_positions = np.linspace(0.0, 1.0, num=samples.shape[0], endpoint=False)
            new_positions = np.linspace(0.0, 1.0, num=target_length, endpoint=False)
            return np.interp(new_positions, old_positions, samples).astype(np.float32)

    # ------------------------------------------------------------------
    # Feature extraction / decoding
    # ------------------------------------------------------------------
    def _extract_feats(self, waves: Sequence[Any]) -> tuple[Any, Any]:
        """Build a padded Kaldi fbank batch and its lengths."""

        import torch  # type: ignore[import-not-found]
        from torchaudio.compliance.kaldi import (  # type: ignore[import-not-found]
            fbank,
        )

        features = [
            fbank(
                torch.as_tensor(wave, dtype=torch.float32, device=self.device)[None],
                num_mel_bins=self.num_mel_bins,
                dither=0.0,
                snip_edges=False,
                sample_frequency=self.sample_rate,
            )
            for wave in waves
        ]
        padded = torch.nn.utils.rnn.pad_sequence(
            features,
            batch_first=True,
            padding_value=math.log(1e-10),
        )
        lengths = torch.tensor(
            [feature.shape[0] for feature in features],
            device=self.device,
            dtype=torch.long,
        )
        return padded, lengths

    def _greedy_decode_single(self, wave: Any) -> str:
        """Run RNNT greedy decoding for one waveform."""

        import torch  # type: ignore[import-not-found]

        feats, lengths = self._extract_feats([wave])
        blank = int(self._model.decoder.blank_id)
        context_size = int(self._model.decoder.context_size)

        with torch.inference_mode():
            encoder_out, encoder_lengths = self._model.encoder(feats, lengths)
            packed = torch.nn.utils.rnn.pack_padded_sequence(
                encoder_out,
                encoder_lengths.cpu(),
                batch_first=True,
                enforce_sorted=False,
            )
            hypotheses = [[blank] * context_size]
            decoder_out = self._model.decoder(
                torch.tensor(hypotheses, device=self.device),
                need_pad=False,
            ).squeeze(1)

            offset = 0
            for batch_size in packed.batch_sizes.tolist():
                logits = self._model.joiner(
                    packed.data[offset : offset + batch_size],
                    decoder_out[:batch_size],
                ).argmax(1).tolist()
                offset += batch_size
                if any(token != blank for token in logits):
                    for hypothesis, token in zip(hypotheses, logits):
                        if token != blank:
                            hypothesis.append(token)
                    decoder_out = self._model.decoder(
                        torch.tensor(
                            [hypothesis[-context_size:] for hypothesis in hypotheses],
                            device=self.device,
                        ),
                        need_pad=False,
                    ).squeeze(1)

        text = self._tokenizer.decode(hypotheses[0][context_size:])
        return text.lower().strip() if self.lowercase else text.strip()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def transcribe(self, audio_path: str, sample_id: str | None = None) -> str:
        """Transcribe one audio file with ZipFormer.

        Args:
            audio_path: Path to the sample audio.
            sample_id: Ignored; kept for parity with file-backed ASR plug-ins.

        Returns:
            Vietnamese transcript produced by the model.
        """

        self._ensure_loaded()
        waveform = self._decode_audio(audio_path)
        return self._greedy_decode_single(waveform)

    def transcribe_batch(self, audio_paths: Sequence[str]) -> list[str]:
        """Transcribe several files while loading the model only once."""

        self._ensure_loaded()
        return [self._greedy_decode_single(self._decode_audio(path)) for path in audio_paths]
