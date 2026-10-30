"""ASR plug-ins."""

from .base import BaseASR
from .dummy import DummyASR
from .zipformer_asr import ZipformerASR

__all__ = ["BaseASR", "DummyASR", "ZipformerASR"]
