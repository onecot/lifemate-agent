"""Typed configuration objects for the LifeMate pipeline.

``configs/default.yaml`` is parsed by :mod:`src.utils.yaml_lite` and converted
into the frozen dataclasses below.  Keeping a typed boundary here means the
factory, pipeline and model plug-ins never need to know about YAML details.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .utils.yaml_lite import load_yaml

__all__ = [
    "ASRConfig",
    "AppConfig",
    "ConfigError",
    "LLMConfig",
    "RuntimeConfig",
    "ValidatorConfig",
    "load_config",
]


class ConfigError(ValueError):
    """Raised when a configuration value is missing or has the wrong type."""


@dataclass(frozen=True)
class ASRConfig:
    """Settings for the speech-recognition plug-in."""

    name: str = "dummy"
    model_path: str = ""
    #: Optional JSONL transcript cache used by ``asr.name: file``.
    transcribe_path: str = ""
    repo_id: str = ""
    revision: str = ""
    local_files_only: bool = False
    device: str = "cpu"
    sample_rate: int = 16_000
    language: str = "vi"
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class LLMConfig:
    """Settings for the tool-calling agent plug-in."""

    name: str = "dummy"
    model_path: str = ""
    #: Optional PEFT/LoRA adapter directory applied on top of ``model_path``.
    adapter_path: str = ""
    repo_id: str = ""
    revision: str = ""
    local_files_only: bool = False
    device: str = "cpu"
    max_turns: int = 8
    temperature: float = 0.0
    max_new_tokens: int = 512
    #: Hard prompt budget.  The agent trims the oldest history turns before a
    #: generation would exceed this window.
    max_context_tokens: int = 16384
    #: Soft LLM budget per sample in seconds (0 = no budget).  The loop stops
    #: before starting another turn once the budget is exhausted, keeping the
    #: calls already executed.  v3/v4 configurations use 28 s.
    max_seconds: float = 0.0
    options: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ValidatorConfig:
    """Settings for the validate-before-call wrapper."""

    drop_empty_arguments: bool = True
    #: Remove configured optional arguments the gold almost never passes.
    drop_optional_arguments: bool = True
    #: If false, DROP_ARGS removes every configured optional argument unless
    #: the catalog marks it required. Used for the v3-policy ablation arm.
    drop_optional_arguments_if_mentioned: bool = True
    ground_places: bool = True
    repair_tool_names: bool = True


@dataclass(frozen=True)
class RuntimeConfig:
    """Data paths and loop settings shared by every plug-in."""

    split: str = "public_test"
    dataset_root: str = "Dataset"
    output_path: str = "outputs/submission.jsonl"
    batch_size: int = 1
    dry_run_limit: int = 3
    #: Optional override of ``llm.max_turns`` (kept for v3 configs).
    max_turns: int | None = None
    #: Hugging Face cache root; relative paths are resolved from ``tanlm/``.
    hf_home: str = ".cache/huggingface"


@dataclass(frozen=True)
class AppConfig:
    """Complete application configuration."""

    asr: ASRConfig
    llm: LLMConfig
    validator: ValidatorConfig
    runtime: RuntimeConfig
    #: Raw YAML mapping, available for experimental plug-in options.
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def max_turns(self) -> int:
        """Effective tool-calling turns.

        ``runtime.max_turns`` is the legacy v3 override and wins when set;
        otherwise ``llm.max_turns`` applies.  Keeping the rule here (instead of
        in each caller) avoids the two values drifting apart.
        """

        if self.runtime.max_turns is not None:
            return self.runtime.max_turns
        return self.llm.max_turns


def _section(raw: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = raw.get(name, {})
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ConfigError(f"'{name}' must be a mapping, got {type(value).__name__}")
    return value


def _string(section: Mapping[str, Any], key: str, default: str) -> str:
    value = section.get(key, default)
    if value is None:
        return default
    if not isinstance(value, str):
        raise ConfigError(f"'{key}' must be a string, got {type(value).__name__}")
    return value


def _integer(section: Mapping[str, Any], key: str, default: int) -> int:
    value = section.get(key, default)
    if isinstance(value, bool):
        raise ConfigError(f"'{key}' must be an integer, got bool")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip("+-").isdigit():
        return int(value)
    raise ConfigError(f"'{key}' must be an integer, got {value!r}")


def _optional_integer(
    section: Mapping[str, Any],
    key: str,
    default: int | None = None,
) -> int | None:
    """Parse an optional integer; ``None``/absent keeps the default."""

    if key not in section or section.get(key) is None:
        return default
    return _integer(section, key, default if default is not None else 0)


def _floating(section: Mapping[str, Any], key: str, default: float) -> float:
    value = section.get(key, default)
    if isinstance(value, bool):
        raise ConfigError(f"'{key}' must be a number, got bool")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError as exc:
            raise ConfigError(f"'{key}' must be a number, got {value!r}") from exc
    raise ConfigError(f"'{key}' must be a number, got {value!r}")


def _boolean(section: Mapping[str, Any], key: str, default: bool) -> bool:
    value = section.get(key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "on", "1"}:
            return True
        if lowered in {"false", "no", "off", "0"}:
            return False
    raise ConfigError(f"'{key}' must be a boolean, got {value!r}")


def _mapping(section: Mapping[str, Any], key: str) -> dict[str, Any]:
    value = section.get(key, {})
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ConfigError(f"'{key}' must be a mapping, got {type(value).__name__}")
    return dict(value)


def load_config(path: str | Path) -> AppConfig:
    """Load and validate ``configs/default.yaml``.

    Args:
        path: YAML configuration file.

    Returns:
        A fully populated :class:`AppConfig`.

    Raises:
        ConfigError: If a value has the wrong type or an invalid range.
    """

    raw = load_yaml(path)
    asr_raw = _section(raw, "asr")
    llm_raw = _section(raw, "llm")
    validator_raw = _section(raw, "validator")
    runtime_raw = _section(raw, "runtime")

    asr = ASRConfig(
        name=_string(asr_raw, "name", "dummy").strip().lower(),
        model_path=_string(asr_raw, "model_path", ""),
        transcribe_path=_string(asr_raw, "transcribe_path", ""),
        repo_id=_string(asr_raw, "repo_id", ""),
        revision=_string(asr_raw, "revision", ""),
        local_files_only=_boolean(asr_raw, "local_files_only", False),
        device=_string(asr_raw, "device", "cpu").strip().lower(),
        sample_rate=_integer(asr_raw, "sample_rate", 16_000),
        language=_string(asr_raw, "language", "vi"),
        options=_mapping(asr_raw, "options"),
    )
    llm = LLMConfig(
        name=_string(llm_raw, "name", "dummy").strip().lower(),
        model_path=_string(llm_raw, "model_path", ""),
        adapter_path=_string(llm_raw, "adapter_path", ""),
        repo_id=_string(llm_raw, "repo_id", ""),
        revision=_string(llm_raw, "revision", ""),
        local_files_only=_boolean(llm_raw, "local_files_only", False),
        device=_string(llm_raw, "device", "cpu").strip().lower(),
        max_turns=_integer(llm_raw, "max_turns", 8),
        temperature=_floating(llm_raw, "temperature", 0.0),
        max_new_tokens=_integer(llm_raw, "max_new_tokens", 512),
        max_context_tokens=_integer(llm_raw, "max_context_tokens", 16_384),
        max_seconds=_floating(llm_raw, "max_seconds", 0.0),
        options=_mapping(llm_raw, "options"),
    )
    validator = ValidatorConfig(
        drop_empty_arguments=_boolean(
            validator_raw, "drop_empty_arguments", True
        ),
        drop_optional_arguments=_boolean(
            validator_raw, "drop_optional_arguments", True
        ),
        drop_optional_arguments_if_mentioned=_boolean(
            validator_raw, "drop_optional_arguments_if_mentioned", True
        ),
        ground_places=_boolean(validator_raw, "ground_places", True),
        repair_tool_names=_boolean(validator_raw, "repair_tool_names", True),
    )
    runtime_max_turns = _optional_integer(runtime_raw, "max_turns", None)
    runtime = RuntimeConfig(
        split=_string(runtime_raw, "split", "public_test"),
        dataset_root=_string(runtime_raw, "dataset_root", "Dataset"),
        output_path=_string(runtime_raw, "output_path", "outputs/submission.jsonl"),
        batch_size=_integer(runtime_raw, "batch_size", 1),
        dry_run_limit=_integer(runtime_raw, "dry_run_limit", 3),
        max_turns=runtime_max_turns,
        hf_home=_string(runtime_raw, "hf_home", ".cache/huggingface"),
    )

    if asr.sample_rate <= 0:
        raise ConfigError("'asr.sample_rate' must be positive")
    if asr.name in {"file", "file_asr"} and not asr.transcribe_path:
        raise ConfigError(
            "'asr.transcribe_path' is required when 'asr.name' is 'file'"
        )
    if llm.max_turns < 1:
        raise ConfigError("'llm.max_turns' must be at least 1")
    if runtime.max_turns is not None and runtime.max_turns < 1:
        raise ConfigError("'runtime.max_turns' must be at least 1")
    if llm.temperature < 0:
        raise ConfigError("'llm.temperature' must be non-negative")
    if llm.max_new_tokens < 1:
        raise ConfigError("'llm.max_new_tokens' must be at least 1")
    if llm.max_context_tokens < 1:
        raise ConfigError("'llm.max_context_tokens' must be at least 1")
    if llm.max_context_tokens <= llm.max_new_tokens:
        raise ConfigError(
            "'llm.max_context_tokens' must be greater than 'llm.max_new_tokens'"
        )
    if llm.max_seconds < 0:
        raise ConfigError("'llm.max_seconds' must be non-negative")
    if runtime.batch_size < 1:
        raise ConfigError("'runtime.batch_size' must be at least 1")
    if runtime.dry_run_limit < 0:
        raise ConfigError("'runtime.dry_run_limit' must be non-negative")

    return AppConfig(
        asr=asr,
        llm=llm,
        validator=validator,
        runtime=runtime,
        raw=raw,
    )
