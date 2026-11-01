"""Plug-in factory: configuration -> concrete ASR / agent / pipeline."""

from __future__ import annotations

from typing import Any, Mapping

from .asr import BaseASR, DummyASR, FileASR, ZipformerASR
from .config import AppConfig
from .llm import BaseAgent, DummyAgent, QwenAgent, VLLMAgent
from .pipeline import LifeMatePipeline
from .utils.checkpoints import default_checkpoint_dir, looks_like_repo_id
from .utils.paths import resolve_project_path

__all__ = ["build_agent", "build_asr", "build_pipeline"]


def _checkpoint_path(
    model_path: str,
    repo_id: str,
    kind: str,
) -> str:
    """Resolve a configured model path, falling back to the repo-id directory.

    A repo id may be placed directly in ``model_path`` (without ``repo_id``);
    the model plug-in detects it and downloads into the canonical
    ``checkpoints/<kind>/<slug>`` directory.
    """

    if model_path:
        resolved = resolve_project_path(model_path)
        if not resolved.exists() and looks_like_repo_id(model_path):
            return model_path
        return str(resolved)
    if repo_id:
        return str(default_checkpoint_dir(kind, repo_id))
    return ""


def _option_bool(value: Any, default: bool = True) -> bool:
    """Parse a boolean-like YAML option without importing the config helper."""

    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "on", "1"}:
            return True
        if lowered in {"false", "no", "off", "0", ""}:
            return False
    return bool(value)


def _build_zipformer(config: AppConfig, options: dict[str, Any]) -> ZipformerASR:
    """Build a lazy ZipFormer plug-in from the current ASR config."""

    model_path = _checkpoint_path(
        config.asr.model_path, config.asr.repo_id, "asr"
    )
    # Keep bpe_path relative: the plug-in tries tanlm/ first, then the
    # checkpoint directory (so both "checkpoints/..." and "bpe.model" work).
    bpe_path = options.pop("bpe_path", None)
    return ZipformerASR(
        model_path=model_path,
        repo_id=config.asr.repo_id,
        revision=config.asr.revision,
        local_files_only=config.asr.local_files_only,
        device=config.asr.device,
        sample_rate=config.asr.sample_rate,
        language=config.asr.language,
        bpe_path=bpe_path,
        hf_home=config.runtime.hf_home,
        **options,
    )


def build_asr(config: AppConfig, dry_run: bool = False) -> BaseASR:
    """Create the configured ASR plug-in.

    ``dry_run=True`` forces :class:`DummyASR`, regardless of the YAML value.
    Relative ``model_path`` / ``bpe_path`` / ``transcribe_path`` values are
    resolved from ``tanlm/``.
    """

    name = "dummy" if dry_run else config.asr.name
    options = dict(config.asr.options)

    if name in {"dummy", "mock"}:
        transcript = options.pop("mock_transcript", None)
        return DummyASR(transcript=transcript)

    if name in {"zipformer", "zipformer_asr"}:
        return _build_zipformer(config, options)

    if name in {"file", "file_asr"}:
        transcribe_path = config.asr.transcribe_path.strip()
        if not transcribe_path:
            raise ValueError(
                "'asr.transcribe_path' is required when 'asr.name' is 'file'"
            )

        fallback_name = str(options.pop("fallback", "") or "").strip().lower()
        fallback_on_missing = _option_bool(
            options.pop("fallback_on_missing", True), default=True
        )
        fallback: BaseASR | None = None
        if fallback_name in {
            "zipformer",
            "zipformer_asr",
            "true",
            "yes",
            "on",
            "1",
        }:
            # Build a lazy fallback: weights are only loaded if a lookup misses.
            fallback = _build_zipformer(config, dict(options))
        elif fallback_name not in {"", "none", "false", "no", "off", "0"}:
            raise ValueError(
                f"Unknown FileASR fallback {fallback_name!r}; "
                "expected 'zipformer' or empty"
            )

        # Zipformer-only options were consumed by the lazy fallback above; do
        # not leak them into FileASR (they would be swallowed silently).
        for key in ("bpe_path", "chunk_size", "num_mel_bins", "lowercase"):
            options.pop(key, None)

        return FileASR(
            transcribe_path,
            fallback=fallback,
            fallback_on_missing=fallback_on_missing,
            **options,
        )

    raise ValueError(
        f"Unknown ASR plug-in {name!r}; expected one of: dummy, zipformer, file"
    )


def build_agent(
    config: AppConfig,
    catalog: Mapping[str, Any] | None = None,
    dry_run: bool = False,
) -> BaseAgent:
    """Create the configured agent plug-in.

    ``dry_run=True`` forces :class:`DummyAgent`, regardless of the YAML value.
    """

    name = "dummy" if dry_run else config.llm.name
    options = dict(config.llm.options)
    # ``runtime.max_turns`` (v3 override) wins over ``llm.max_turns``; the rule
    # lives in ``AppConfig.max_turns`` so every caller agrees.
    max_turns = config.max_turns

    if name in {"dummy", "mock"}:
        drop_empty = bool(
            options.pop(
                "drop_empty_arguments",
                config.validator.drop_empty_arguments,
            )
        )
        return DummyAgent(
            max_turns=max_turns,
            catalog=catalog,
            drop_empty_arguments=drop_empty,
            drop_optional_arguments=config.validator.drop_optional_arguments,
            drop_optional_arguments_if_mentioned=(
                config.validator.drop_optional_arguments_if_mentioned
            ),
            ground_places=config.validator.ground_places,
            repair_tool_names=config.validator.repair_tool_names,
            **options,
        )

    if name in {"qwen", "qwen_agent"}:
        options.pop("drop_empty_arguments", None)
        use_native = bool(options.pop("use_native_tool_calling", False))
        model_path = _checkpoint_path(
            config.llm.model_path, config.llm.repo_id, "llm"
        )
        return QwenAgent(
            model_path=model_path,
            adapter_path=config.llm.adapter_path,
            repo_id=config.llm.repo_id,
            revision=config.llm.revision,
            local_files_only=config.llm.local_files_only,
            device=config.llm.device,
            max_turns=max_turns,
            temperature=config.llm.temperature,
            max_new_tokens=config.llm.max_new_tokens,
            max_context_tokens=config.llm.max_context_tokens,
            max_seconds=config.llm.max_seconds,
            catalog=catalog,
            validator_config=config.validator,
            use_native_tool_calling=use_native,
            hf_home=config.runtime.hf_home,
            **options,
        )

    if name in {"vllm", "vllm_agent"}:
        options.pop("drop_empty_arguments", None)
        use_native = bool(options.pop("use_native_tool_calling", True))
        model_path = _checkpoint_path(
            config.llm.model_path, config.llm.repo_id, "llm"
        )
        return VLLMAgent(
            model_path=model_path,
            local_files_only=config.llm.local_files_only,
            device=config.llm.device,
            max_turns=max_turns,
            temperature=config.llm.temperature,
            max_new_tokens=config.llm.max_new_tokens,
            max_context_tokens=config.llm.max_context_tokens,
            max_seconds=config.llm.max_seconds,
            catalog=catalog,
            validator_config=config.validator,
            use_native_tool_calling=use_native,
            hf_home=config.runtime.hf_home,
            **options,
        )

    raise ValueError(
        f"Unknown agent plug-in {name!r}; expected one of: dummy, qwen, vllm"
    )


def build_pipeline(
    config: AppConfig,
    catalog: Mapping[str, Any] | None = None,
    dry_run: bool = False,
) -> LifeMatePipeline:
    """Build the complete ASR -> agent pipeline."""

    return LifeMatePipeline(
        asr=build_asr(config, dry_run=dry_run),
        agent=build_agent(config, catalog=catalog, dry_run=dry_run),
        catalog=catalog,
    )
