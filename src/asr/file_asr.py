"""File-backed ASR plug-in.

This plug-in is useful when transcripts were produced offline (for example by a
large batch ASR job) and are stored in one of the project's ``transcribe*.jsonl``
files.  Loading is eager: the whole file is indexed at construction time, so
:meth:`transcribe` is a pure dictionary lookup with near-zero latency.

Expected JSONL record::

    {
      "id": "train_0008",
      "clips": [
        "audio/train_0008/train_0008.wav",
        "audio/train_0008/train_0008_u1.wav"
      ],
      "text": [
        "cái còn lại nếu mai mưa thì dời muộn nửa tiếng ...",
        "mai tôi có những báo thức nào vậy"
      ]
    }

The first clip is the final request and its text is used for ``id`` lookup.
Every clip path is also indexed so history clips can be looked up explicitly.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

from ..utils.paths import resolve_project_path
from .base import BaseASR

__all__ = ["FileASR"]


class FileASR(BaseASR):
    """Look up transcripts from a local ``transcribe*.jsonl`` file.

    Args:
        transcribe_path: JSONL file with ``id``, ``clips`` and ``text`` fields.
            Relative paths are resolved from ``tanlm/``.
        fallback: Optional ASR instance used when the requested audio/sample is
            not present in the JSONL.  Typical value: a lazy
            :class:`~src.asr.zipformer_asr.ZipformerASR`.
        fallback_on_missing: When ``True`` and ``fallback`` is set, call the
            fallback instead of raising.  When ``False``, always raise on a miss.
        **options: Reserved for factory/plugin options.

    Raises:
        ValueError: If ``transcribe_path`` is empty or a record is malformed.
        FileNotFoundError: If the JSONL file does not exist.
    """

    def __init__(
        self,
        transcribe_path: str,
        *,
        fallback: BaseASR | None = None,
        fallback_on_missing: bool = True,
        **options: Any,
    ) -> None:
        if not str(transcribe_path).strip():
            raise ValueError("FileASR requires a non-empty transcribe_path")

        self.transcribe_path = str(transcribe_path)
        self.fallback = fallback
        self.fallback_on_missing = bool(fallback_on_missing)
        self.options = options

        self._by_id: dict[str, str] = {}
        self._by_clip: dict[str, str] = {}
        self._by_basename: dict[str, str] = {}

        self._load()

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def _load(self) -> None:
        path = resolve_project_path(self.transcribe_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"FileASR transcript file not found: {path} "
                f"(configured as {self.transcribe_path!r})"
            )

        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    record = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"{path}:{line_number}: invalid JSON ({exc.msg})"
                    ) from exc
                if not isinstance(record, dict):
                    raise ValueError(
                        f"{path}:{line_number}: expected a JSON object, "
                        f"got {type(record).__name__}"
                    )

                sample_id = str(record.get("id", "")).strip()
                clips = self._as_list(record.get("clips"))
                texts = self._as_list(record.get("text"))

                if not clips:
                    raise ValueError(
                        f"{path}:{line_number}: record has no 'clips' entries"
                    )
                if len(clips) != len(texts):
                    raise ValueError(
                        f"{path}:{line_number}: 'clips' has {len(clips)} "
                        f"entries but 'text' has {len(texts)}"
                    )

                clip_texts = [
                    (self._normalise_clip(clip), str(text))
                    for clip, text in zip(clips, texts)
                ]

                # The first clip is the final request in the ZAC files; keep a
                # fallback to index 0 for slightly different exports.
                final_index = 0
                if sample_id:
                    final_name = f"{sample_id}.wav"
                    for index, (clip, _) in enumerate(clip_texts):
                        if Path(clip).name == final_name:
                            final_index = index
                            break
                    self._by_id[sample_id] = clip_texts[final_index][1]

                for clip, text in clip_texts:
                    self._by_clip[clip] = text
                    self._by_basename.setdefault(Path(clip).name, text)

        if not self._by_id and not self._by_clip:
            raise ValueError(f"FileASR transcript file is empty: {path}")

    @staticmethod
    def _as_list(value: Any) -> list[str]:
        """Normalise a scalar/list field to a list of non-empty strings."""

        if value is None:
            return []
        if isinstance(value, str):
            return [value] if value.strip() else []
        if isinstance(value, (list, tuple)):
            return [str(item) for item in value if item is not None]
        raise ValueError(f"expected a string or list, got {type(value).__name__}")

    @staticmethod
    def _normalise_clip(value: str) -> str:
        """Use POSIX separators and strip a leading ``./``."""

        clip = str(value).strip().replace("\\", "/")
        while clip.startswith("./"):
            clip = clip[2:]
        return clip

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def load(self) -> None:
        """No-op; the JSONL file was indexed in ``__init__``."""

        return None

    def __len__(self) -> int:
        return len(self._by_id)

    def transcribe(self, audio_path: str, sample_id: str | None = None) -> str:
        """Return the precomputed transcript for ``audio_path``/``sample_id``.

        Lookup order:
        1. exact ``clips`` path (normalised);
        2. clip basename (``train_0001.wav`` or ``train_0001_u1.wav``);
        3. explicit ``sample_id``, only for the final ``{id}.wav`` clip;
        4. sample id inferred from a final ``{id}.wav`` basename;
        5. optional fallback ASR;
        6. clear :class:`FileNotFoundError`.

        A missing history clip never reuses the final request's transcript.
        """

        text = self._lookup(audio_path, sample_id)
        if text is not None:
            return text

        if self.fallback is not None and self.fallback_on_missing:
            warnings.warn(
                "FileASR: no transcript for "
                f"audio_path={audio_path!r}, sample_id={sample_id!r} in "
                f"{self.transcribe_path!r}; using "
                f"{type(self.fallback).__name__} fallback.",
                RuntimeWarning,
                stacklevel=2,
            )
            return self.fallback.transcribe(audio_path, sample_id=sample_id)

        known = ", ".join(list(self._by_id)[:5])
        suffix = f" (first ids: {known})" if known else ""
        raise FileNotFoundError(
            f"FileASR: no transcript for audio_path={audio_path!r}, "
            f"sample_id={sample_id!r} in {self.transcribe_path!r}; "
            f"indexed {len(self._by_id)} sample(s) / {len(self._by_clip)} clip(s)"
            f"{suffix}. Enable asr.options.fallback=zipformer to use the model."
        )

    def _lookup(self, audio_path: str, sample_id: str | None) -> str | None:
        normalised = self._normalise_clip(audio_path)
        basename = Path(normalised).name

        for key in (normalised, basename):
            if key in self._by_clip:
                return self._by_clip[key]
            if key in self._by_basename:
                return self._by_basename[key]

        # The id fallback is only valid for the final clip ({id}.wav).  A
        # history clip ({id}_u1.wav ...) must never silently reuse the final
        # request's transcript; on a miss it has to warn/fallback instead.
        if sample_id:
            sid = str(sample_id).strip()
            if self._is_final_clip(basename, sid) and sid in self._by_id:
                return self._by_id[sid]

        inferred = self._infer_sample_id(basename)
        if (
            inferred
            and self._is_final_clip(basename, inferred)
            and inferred in self._by_id
        ):
            return self._by_id[inferred]

        return None

    @staticmethod
    def _is_final_clip(filename: str, sample_id: str) -> bool:
        """Whether ``filename`` is the final ``<sample_id>.wav`` clip."""

        return Path(filename).stem == str(sample_id).strip()

    @staticmethod
    def _infer_sample_id(filename: str) -> str:
        """Infer ``train_0001``/``public_0002`` from a WAV basename."""

        stem = Path(filename).stem
        for prefix in ("train_", "public_"):
            if not stem.startswith(prefix):
                continue
            digits = []
            for character in stem[len(prefix) :]:
                if character.isdigit():
                    digits.append(character)
                else:
                    break
            if digits:
                return f"{prefix}{''.join(digits)}"
        return ""
