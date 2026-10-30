"""Project-local paths and Hugging Face cache configuration.

Every artefact produced by this project must live inside ``tanlm/``:

* Hugging Face downloads / metadata: ``tanlm/.cache/huggingface/``
* Model weights: ``tanlm/checkpoints/asr/`` and ``tanlm/checkpoints/llm/``

The cache environment variables must be configured **before** importing
``huggingface_hub``, ``transformers``, ``datasets`` or ``torch`` (some of them
read ``HF_HOME`` at import time).  :func:`configure_hf_environment` is therefore
called from ``infer.py`` and from the model plug-ins right before their lazy
imports.
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = [
    "ASR_CHECKPOINTS_DIR",
    "CHECKPOINTS_DIR",
    "DEFAULT_HF_HOME",
    "LLM_CHECKPOINTS_DIR",
    "PROJECT_ROOT",
    "configure_hf_environment",
    "resolve_project_path",
]

#: ``tanlm/`` (``src/utils/paths.py`` -> ``src/utils`` -> ``src`` -> ``tanlm``).
PROJECT_ROOT = Path(__file__).resolve().parents[2]

#: Root for every model weight downloaded by this project.
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
ASR_CHECKPOINTS_DIR = CHECKPOINTS_DIR / "asr"
LLM_CHECKPOINTS_DIR = CHECKPOINTS_DIR / "llm"

#: Default Hugging Face home.  Keep it inside the project, never in ``$HOME``.
DEFAULT_HF_HOME = PROJECT_ROOT / ".cache" / "huggingface"

_HF_SUBDIRS = {
    "HF_HUB_CACHE": "hub",
    "HF_DATASETS_CACHE": "datasets",
    "HF_ASSETS_CACHE": "assets",
    "HF_XET_CACHE": "xet",
}


def resolve_project_path(value: str | Path, *, base: str | Path | None = None) -> Path:
    """Resolve ``value`` against ``tanlm/`` unless it is already absolute.

    ``Path.absolute`` is used instead of ``Path.resolve`` so an existing
    symlink is not silently followed outside the project.
    """

    path = Path(value).expanduser()
    if not path.is_absolute():
        path = Path(base).expanduser() / path if base is not None else PROJECT_ROOT / path
    return Path(os.path.abspath(path))


def _set_env(name: str, value: str, *, force: bool) -> None:
    """Set an environment variable unless the caller wants to preserve it."""

    if force or not os.environ.get(name):
        os.environ[name] = value


def configure_hf_environment(
    hf_home: str | Path | None = None,
    *,
    force: bool = False,
) -> Path:
    """Point Hugging Face caches at ``tanlm/.cache/huggingface``.

    Args:
        hf_home: Explicit cache root.  When omitted, use
            :data:`DEFAULT_HF_HOME` (or an already exported ``HF_HOME`` unless
            ``force`` is true).
        force: Override existing ``HF_*`` environment variables.  The CLI and
            the YAML ``runtime.hf_home`` value use ``force=True`` so the
            project default always wins.

    Returns:
        The absolute cache root that was configured.
    """

    if hf_home:
        target = resolve_project_path(hf_home)
    elif force or not os.environ.get("HF_HOME"):
        target = DEFAULT_HF_HOME
    else:
        target = resolve_project_path(os.environ["HF_HOME"])

    target.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(target)

    for variable, subdir in _HF_SUBDIRS.items():
        path = target / subdir
        path.mkdir(parents=True, exist_ok=True)
        _set_env(variable, str(path), force=force)

    # Legacy variable still read by some transformers versions.
    _set_env("TRANSFORMERS_CACHE", os.environ["HF_HUB_CACHE"], force=force)
    return target
