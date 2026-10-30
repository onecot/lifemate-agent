"""Resolve local checkpoints and download missing weights from Hugging Face Hub.

The project keeps every checkpoint inside ``tanlm/checkpoints/``.  A model
configuration can provide either:

* ``model_path``: a local directory/file, ideally under ``checkpoints/``;
* ``repo_id``: a Hugging Face Hub repository used as a fallback when the local
  directory is missing or incomplete.

Resolution order is: a ready local path -> an existing local path -> download
``repo_id`` into the target directory.  Downloads are resumable and never write
outside ``tanlm/`` when the configured target is inside the project.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Sequence

from .paths import (
    ASR_CHECKPOINTS_DIR,
    LLM_CHECKPOINTS_DIR,
    configure_hf_environment,
    resolve_project_path,
)

__all__ = [
    "CheckpointError",
    "checkpoint_ready",
    "default_checkpoint_dir",
    "download_checkpoint",
    "looks_like_repo_id",
    "resolve_checkpoint",
    "slugify_repo_id",
]

_KIND_DIRS = {
    "asr": ASR_CHECKPOINTS_DIR,
    "llm": LLM_CHECKPOINTS_DIR,
}

# Hugging Face repo ids are ``owner/name``; local paths may contain more
# components and are usually prefixed with ``checkpoints/``, ``./`` or ``/``.
_REPO_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


class CheckpointError(RuntimeError):
    """Raised when a checkpoint cannot be resolved or downloaded."""


def slugify_repo_id(repo_id: str) -> str:
    """Turn ``owner/name`` into a filesystem-safe directory name."""

    return re.sub(r"[^A-Za-z0-9._-]+", "-", repo_id.strip()).strip("-")


def default_checkpoint_dir(kind: str, repo_id: str) -> Path:
    """Return the canonical local directory for ``kind`` / ``repo_id``."""

    if kind not in _KIND_DIRS:
        raise ValueError(f"unknown checkpoint kind {kind!r}; expected one of {sorted(_KIND_DIRS)}")
    return _KIND_DIRS[kind] / slugify_repo_id(repo_id)


def looks_like_repo_id(value: str) -> bool:
    """Whether ``value`` looks like a Hugging Face ``owner/name`` id."""

    text = value.strip()
    if not text or text.startswith(("/", ".", "~")):
        return False
    if text.startswith(("checkpoints/", "checkpoints\\")):
        return False
    return bool(_REPO_ID_RE.match(text))


def _matches_required(path: Path, required_files: Sequence[str]) -> bool:
    for pattern in required_files:
        if any(char in pattern for char in "*?["):
            if not any(candidate.is_file() for candidate in path.glob(pattern)):
                return False
        elif not (path / pattern).is_file():
            return False
    return True


def checkpoint_ready(
    path: str | Path,
    *,
    required_files: Sequence[str] = (),
    required_any: Sequence[str] = (),
) -> bool:
    """Check that ``path`` contains every required file (or file pattern).

    Args:
        path: Local checkpoint file or directory.
        required_files: Every pattern must match at least one file.  A plain
            name is checked as ``path / name``; patterns use ``Path.glob``.
        required_any: At least one pattern must match (for example sharded
            safetensors weights).

    Returns:
        ``True`` when the checkpoint is usable offline.
    """

    candidate = Path(path)
    if candidate.is_file():
        return not required_files and not required_any
    if not candidate.is_dir():
        return False
    if not _matches_required(candidate, required_files):
        return False
    if required_any:
        return any(
            any(item.is_file() for item in candidate.glob(pattern))
            for pattern in required_any
        )
    return True


def _snapshot_download(
    repo_id: str,
    target_dir: Path,
    *,
    revision: str | None,
    token: str | None,
    local_files_only: bool,
    allow_patterns: Sequence[str] | None,
    ignore_patterns: Sequence[str] | None,
    hf_home: str | Path | None,
) -> Path:
    """Import and call ``huggingface_hub.snapshot_download`` lazily."""

    configure_hf_environment(hf_home, force=bool(hf_home))
    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise CheckpointError(
            "Downloading checkpoints requires huggingface_hub. Install it with "
            "`pip install huggingface_hub`, or point model_path at an existing "
            "local checkpoint."
        ) from exc

    target_dir.mkdir(parents=True, exist_ok=True)
    downloaded = snapshot_download(
        repo_id=repo_id,
        revision=revision or None,
        token=token or None,
        local_dir=str(target_dir),
        local_files_only=local_files_only,
        allow_patterns=list(allow_patterns) if allow_patterns else None,
        ignore_patterns=list(ignore_patterns) if ignore_patterns else None,
    )
    return Path(downloaded)


def download_checkpoint(
    repo_id: str,
    target_dir: str | Path,
    *,
    kind: str = "llm",
    revision: str | None = None,
    token: str | None = None,
    local_files_only: bool = False,
    required_files: Sequence[str] = (),
    required_any: Sequence[str] = (),
    allow_patterns: Sequence[str] | None = None,
    ignore_patterns: Sequence[str] | None = None,
    hf_home: str | Path | None = None,
) -> Path:
    """Download ``repo_id`` into ``target_dir`` and verify the result.

    Raises:
        CheckpointError: If the download fails or required files are missing.
    """

    target = resolve_project_path(target_dir)
    if checkpoint_ready(target, required_files=required_files, required_any=required_any):
        return target

    _snapshot_download(
        repo_id,
        target,
        revision=revision,
        token=token or os.environ.get("HF_TOKEN"),
        local_files_only=local_files_only,
        allow_patterns=allow_patterns,
        ignore_patterns=ignore_patterns,
        hf_home=hf_home,
    )
    if not checkpoint_ready(target, required_files=required_files, required_any=required_any):
        raise CheckpointError(
            f"Downloaded {repo_id!r} to {target}, but required files are still "
            f"missing (required={list(required_files)}, any={list(required_any)})."
        )
    return target


def resolve_checkpoint(
    source: str | Path | None,
    *,
    target_dir: str | Path | None = None,
    repo_id: str | None = None,
    kind: str = "llm",
    revision: str | None = None,
    token: str | None = None,
    local_files_only: bool = False,
    download: bool = True,
    required_files: Sequence[str] = (),
    required_any: Sequence[str] = (),
    allow_patterns: Sequence[str] | None = None,
    ignore_patterns: Sequence[str] | None = None,
    hf_home: str | Path | None = None,
) -> Path:
    """Resolve a model checkpoint, downloading it when necessary.

    Args:
        source: Configured ``model_path``.  May be a local path or a repo id.
        target_dir: Preferred local directory for the checkpoint.  When omitted,
            a repo id maps to ``checkpoints/<kind>/<slug>``.
        repo_id: Explicit Hugging Face repository id.  Takes precedence over a
            repo id inferred from ``source``.
        kind: ``"asr"`` or ``"llm"``, used to choose the default directory.
        revision: Branch, tag or commit on the Hub.
        token: Hugging Face token; defaults to ``$HF_TOKEN``.
        local_files_only: Never contact the Hub.
        download: Set to ``False`` to only inspect local files.
        required_files: Files that must exist for the checkpoint to be usable.
        required_any: At least one of these patterns must exist.
        allow_patterns / ignore_patterns: Optional Hub download filters.
        hf_home: Cache root passed to the downloader.

    Returns:
        A local file or directory.

    Raises:
        CheckpointError: If no usable local checkpoint exists and downloading is
            disabled or impossible.
    """

    source_text = str(source).strip() if source is not None else ""
    source_path = resolve_project_path(source_text) if source_text else None
    target = resolve_project_path(target_dir) if target_dir else None

    # 1. A complete local checkpoint always wins.
    if source_path is not None and checkpoint_ready(
        source_path, required_files=required_files, required_any=required_any
    ):
        return source_path
    if target is not None and checkpoint_ready(
        target, required_files=required_files, required_any=required_any
    ):
        return target

    # 2. An explicit local file (for example a single ``jit_script.pt``).
    if source_path is not None and source_path.is_file():
        return source_path

    # 3. Infer the repository id from ``source`` when it is not a local path.
    inferred_repo = ""
    if source_text and (source_path is None or not source_path.exists()):
        if looks_like_repo_id(source_text):
            inferred_repo = source_text
    repo = (repo_id or inferred_repo).strip()

    if target is None:
        if repo:
            target = default_checkpoint_dir(kind, repo)
        elif source_path is not None:
            target = source_path

    if target is not None and checkpoint_ready(
        target, required_files=required_files, required_any=required_any
    ):
        return target

    # 4. Keep an existing but incomplete local directory; the caller can then
    #    produce a precise error about the missing file.
    if target is None and source_path is not None and source_path.exists():
        return source_path

    if local_files_only or not download:
        location = target or source_path
        raise CheckpointError(
            f"No complete local checkpoint at {location}. "
            "Run `python scripts/download_models.py` (or remove "
            "`local_files_only`) to fetch it from the Hugging Face Hub."
        )

    if not repo:
        location = target or source_path
        raise CheckpointError(
            f"No complete local checkpoint at {location} and no repo_id was "
            "configured. Set `repo_id` in the YAML file or pass a local "
            "`model_path`."
        )

    assert target is not None
    return download_checkpoint(
        repo,
        target,
        kind=kind,
        revision=revision,
        token=token,
        local_files_only=False,
        required_files=required_files,
        required_any=required_any,
        allow_patterns=allow_patterns,
        ignore_patterns=ignore_patterns,
        hf_home=hf_home,
    )
