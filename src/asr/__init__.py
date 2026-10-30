"""ASR plug-ins."""

from .base import BaseASR
from .dummy import DummyASR
from .file_asr import FileASR
from .zipformer_asr import ZipformerASR

__all__ = ["BaseASR", "DummyASR", "FileASR", "ZipformerASR"]
