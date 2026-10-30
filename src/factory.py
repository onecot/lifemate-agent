"""Plug-in factory: configuration -> concrete ASR / agent / pipeline."""

from __future__ import annotations

from typing import Any, Mapping

from .asr import BaseASR, DummyASR, ZipformerASR
from .config import AppConfig
from .llm import BaseAgent, DummyAgent, QwenAgent
from .pipeline import LifeMatePipeline

__all__ = ["build_agent", "build_asr", "build_pipeline"]


def build_asr(config: AppConfig, dry_run: bool = False) -> BaseASR:
    """Create the configured ASR plug-in.

    ``dry_run=True`` forces :class:`DummyASR`, regardless of the YAML value.
    """

    name = "dummy" if dry_run else config.asr.name
    options = dict(config.asr.options)

    if name in {"dummy", "mock"}:
        transcript = options.pop("mock_transcript", None)
        return DummyASR(transcript=transcript)

    if name in {"zipformer", "zipformer_asr"}:
        return ZipformerASR(
            model_path=config.asr.model_path,
            device=config.asr.device,
            sample_rate=config.asr.sample_rate,
            language=config.asr.language,
            **options,
        )

    raise ValueError(
        f"Unknown ASR plug-in {name!r}; expected one of: dummy, zipformer"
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

    if name in {"dummy", "mock"}:
        drop_empty = bool(
            options.pop(
                "drop_empty_arguments",
                config.validator.drop_empty_arguments,
            )
        )
        return DummyAgent(
            max_turns=config.llm.max_turns,
            catalog=catalog,
            drop_empty_arguments=drop_empty,
            ground_places=config.validator.ground_places,
            repair_tool_names=config.validator.repair_tool_names,
            **options,
        )

    if name in {"qwen", "qwen_agent"}:
        options.pop("drop_empty_arguments", None)
        use_native = bool(options.pop("use_native_tool_calling", False))
        return QwenAgent(
            model_path=config.llm.model_path,
            device=config.llm.device,
            max_turns=config.llm.max_turns,
            temperature=config.llm.temperature,
            max_new_tokens=config.llm.max_new_tokens,
            catalog=catalog,
            validator_config=config.validator,
            use_native_tool_calling=use_native,
            **options,
        )

    raise ValueError(f"Unknown agent plug-in {name!r}; expected one of: dummy, qwen")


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
