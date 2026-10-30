"""Qwen tool-calling agent backed by a local or Hub checkpoint.

The loop is deliberately small and explicit:

1. Build a prompt containing the transcript, context and installed tools.
2. Ask Qwen for one JSON action.
3. Parse ``{"tool": ..., "arguments": ...}``; ground + validate + execute it.
4. Append the tool result and continue until ``{"final": ...}`` or
   ``max_turns`` is reached.
5. Return ``env.get_tool_calls()`` and ``env.get_state_hash()``.

Weights are resolved from ``tanlm/checkpoints/llm/`` by default.  When the
directory is missing or incomplete and a ``repo_id`` is configured, the model is
downloaded from the Hugging Face Hub into that directory.  Loading is lazy so
dry-runs and unit tests never import torch / transformers.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..config import ValidatorConfig
from ..types import Context, ToolCalls, ToolEnv
from ..utils.checkpoints import (
    default_checkpoint_dir,
    looks_like_repo_id,
    resolve_checkpoint,
)
from ..utils.device import resolve_device
from ..utils.paths import configure_hf_environment, resolve_project_path
from ..validator.validator import ToolExecutor
from .base import BaseAgent
from .prompt import build_messages

__all__ = ["QwenAgent", "parse_action"]

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

Generator = Callable[[Sequence[dict[str, str]]], str]

#: Files required to load a causal-LM checkpoint offline.
_REQUIRED_FILES = ("config.json", "tokenizer_config.json")
_REQUIRED_ANY = ("*.safetensors", "pytorch_model*.bin", "*.bin")


def _extract_json(text: str) -> Any:
    """Extract the first JSON value from a model response."""

    stripped = text.strip()
    if not stripped:
        return None

    candidates = [stripped]
    candidates.extend(match.group(1).strip() for match in _FENCED_JSON_RE.finditer(stripped))

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start != -1 and end > start:
        candidates.append(stripped[start : end + 1])

    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return None


def parse_action(raw: str) -> dict[str, Any] | None:
    """Parse one model action.

    Supported shapes::

        {"tool": "app.tool", "arguments": {...}}
        {"name": "app.tool", "arguments": {...}}
        {"final": "..."}
        {"tool_calls": [{"function": {"name": "...", "arguments": "..."}}]}

    Returns:
        ``{"tool": ..., "arguments": {...}}``, ``{"final": ...}``, or ``None``
        when the response is not valid JSON in a supported shape.
    """

    data = _extract_json(raw)
    if not isinstance(data, dict):
        return None

    if "final" in data:
        return {"final": str(data["final"])}

    # OpenAI/Qwen native tool-call shape.
    tool_calls = data.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        first = tool_calls[0]
        if isinstance(first, dict):
            function = first.get("function")
            if isinstance(function, dict):
                name = function.get("name")
                arguments = function.get("arguments") or {}
                if isinstance(name, str) and name:
                    return {
                        "tool": name,
                        "arguments": _coerce_arguments(arguments),
                    }

    tool = data.get("tool") or data.get("name") or data.get("action")
    if isinstance(tool, dict):
        tool = tool.get("name")
    if isinstance(tool, str) and tool.strip():
        return {
            "tool": tool.strip(),
            "arguments": _coerce_arguments(
                data.get("arguments") or data.get("args") or {}
            ),
        }
    return None


def _coerce_arguments(value: Any) -> dict[str, Any]:
    """Normalize arguments that may be a dict or a JSON string."""

    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except json.JSONDecodeError:
            return {}
        return dict(decoded) if isinstance(decoded, Mapping) else {}
    return {}


class QwenAgent(BaseAgent):
    """Qwen chat model with a validate-before-call ReAct loop.

    Args:
        model_path: Local checkpoint directory, or a Hugging Face repo id.
            Relative paths are resolved from ``tanlm/``.
        adapter_path: Optional PEFT/LoRA adapter directory applied on top of
            ``model_path``.  Useful for team SFT adapters.
        repo_id: Optional Hub repository used when ``model_path`` is missing or
            incomplete.
        revision: Hub branch/tag/commit.
        local_files_only: Never contact the Hub.
        device: ``cpu``, ``cuda``, ``cuda:0`` or ``auto``.
        max_turns: Maximum number of tool-calling turns.
        temperature: Sampling temperature; ``0`` means greedy decoding.
        max_new_tokens: Generation budget per turn.
        catalog: Split tool catalog used by the prompt and validator.
        validator_config: Grounding / drop-args / repair flags.
        generator: Optional callable ``messages -> text`` for tests.  When
            provided, no model is loaded.
        use_native_tool_calling: Reserved for the tokenizer's tool template.
        hf_home: Hugging Face cache root (defaults to
            ``tanlm/.cache/huggingface``).
        token: Hub token; defaults to ``$HF_TOKEN``.
        download: Set to ``False`` to disable automatic downloads.
        torch_dtype: ``auto``, ``float32``, ``float16``, ``bfloat16`` or a torch
            dtype object.
        attn_implementation: Optional transformers attention backend (``sdpa``,
            ``flash_attention_2``, ...).
        device_map: Optional transformers device map (for example ``auto``).
        trust_remote_code: Forwarded to ``from_pretrained``.
        enable_thinking: Forwarded to the chat template when not ``None``
            (Qwen3-style models).
        merge_adapter: Merge the LoRA adapter into the base weights after load
            (faster inference, more peak memory).
        **options: Extra generation options (``top_p``, ``repetition_penalty``).

    Raises:
        ValueError: If neither ``model_path``/``repo_id`` nor a generator is
            provided, or if ``max_turns < 1``.
    """

    def __init__(
        self,
        model_path: str = "",
        *,
        adapter_path: str = "",
        repo_id: str = "",
        revision: str = "",
        local_files_only: bool = False,
        device: str = "cpu",
        max_turns: int = 6,
        temperature: float = 0.0,
        max_new_tokens: int = 512,
        catalog: Mapping[str, Any] | None = None,
        validator_config: ValidatorConfig | None = None,
        generator: Generator | None = None,
        use_native_tool_calling: bool = False,
        hf_home: str | None = None,
        token: str | None = None,
        download: bool = True,
        torch_dtype: Any = "auto",
        attn_implementation: str | None = None,
        device_map: str | Mapping[str, Any] | None = None,
        trust_remote_code: bool = True,
        enable_thinking: bool | None = None,
        merge_adapter: bool = False,
        **options: Any,
    ) -> None:
        # Accept a Hub repo id directly in ``model_path``.
        if model_path and not Path(model_path).exists() and looks_like_repo_id(model_path):
            repo_id = repo_id or model_path
            model_path = ""

        if generator is None and not model_path and not repo_id:
            raise ValueError(
                "QwenAgent requires model_path, repo_id, or a generator callable"
            )
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1")

        self.model_path = model_path
        self.adapter_path = adapter_path
        self.repo_id = repo_id
        self.revision = revision
        self.local_files_only = local_files_only
        self.device = device
        self.max_turns = max_turns
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.catalog = catalog
        self.validator_config = validator_config or ValidatorConfig()
        self.generator = generator
        self.use_native_tool_calling = use_native_tool_calling
        self.hf_home = hf_home
        self.token = token
        self.download = download
        self.torch_dtype = torch_dtype
        self.attn_implementation = attn_implementation
        self.device_map = device_map
        self.trust_remote_code = trust_remote_code
        self.enable_thinking = enable_thinking
        self.merge_adapter = merge_adapter
        self.options = options

        self._model: Any = None
        self._tokenizer: Any = None
        self._resolved_path: Any = None

    # ------------------------------------------------------------------
    # Checkpoint resolution / loading
    # ------------------------------------------------------------------
    def _resolve_model_path(self) -> Any:
        """Locate the local checkpoint, downloading it when necessary."""

        if self._resolved_path is not None:
            return self._resolved_path

        if self.model_path:
            target = resolve_project_path(self.model_path)
        elif self.repo_id:
            target = default_checkpoint_dir("llm", self.repo_id)
        else:  # pragma: no cover - guarded by __init__
            raise ValueError("QwenAgent requires model_path or repo_id")

        self._resolved_path = resolve_checkpoint(
            self.model_path or None,
            target_dir=target,
            repo_id=self.repo_id,
            kind="llm",
            revision=self.revision or None,
            token=self.token,
            local_files_only=self.local_files_only,
            download=self.download,
            required_files=_REQUIRED_FILES,
            required_any=_REQUIRED_ANY,
            hf_home=self.hf_home,
        )
        return self._resolved_path

    def _resolve_adapter_path(self) -> Path | None:
        """Locate an optional PEFT/LoRA adapter directory."""

        if not self.adapter_path:
            return None
        path = resolve_project_path(self.adapter_path)
        if not (path / "adapter_config.json").is_file():
            raise FileNotFoundError(
                f"PEFT adapter config not found: {path / 'adapter_config.json'}"
            )
        return path

    def _select_dtype(self, torch: Any, device: str) -> Any:
        """Map the configured dtype to a concrete torch dtype."""

        value = self.torch_dtype
        if value is None or (isinstance(value, str) and value.lower() in {"auto", ""}):
            if device.startswith("cuda"):
                try:
                    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                except Exception:  # pragma: no cover - old GPU / driver
                    return torch.float16
            return torch.float32
        if isinstance(value, str):
            aliases = {
                "fp32": "float32",
                "fp16": "float16",
                "bf16": "bfloat16",
            }
            name = aliases.get(value.lower(), value.lower())
            dtype = getattr(torch, name, None)
            if dtype is None:
                raise ValueError(f"Unknown torch_dtype {value!r}")
            return dtype
        return value

    def _ensure_model(self) -> None:
        """Lazy-load tokenizer and causal LM."""

        if self._model is not None:
            return

        configure_hf_environment(self.hf_home, force=bool(self.hf_home))
        try:
            import torch  # type: ignore[import-not-found]
            import transformers  # type: ignore[import-not-found]
            from transformers import (  # type: ignore[import-not-found]
                AutoModelForCausalLM,
                AutoTokenizer,
            )
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "QwenAgent requires torch and transformers. Install them in the "
                "real inference environment, or use `python infer.py --dry-run`."
            ) from exc

        model_path = self._resolve_model_path()
        self.device = resolve_device(self.device)

        self._tokenizer = AutoTokenizer.from_pretrained(
            str(model_path),
            trust_remote_code=self.trust_remote_code,
            use_fast=True,
        )
        if self._tokenizer.pad_token_id is None and self._tokenizer.eos_token_id is not None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        dtype = self._select_dtype(torch, self.device)
        # transformers >= 5 renamed `torch_dtype` to `dtype`; keep 4.x support.
        try:
            major_version = int(transformers.__version__.split(".", 1)[0])
        except (AttributeError, ValueError):  # pragma: no cover - unusual build
            major_version = 4
        dtype_key = "dtype" if major_version >= 5 else "torch_dtype"
        load_kwargs: dict[str, Any] = {
            "trust_remote_code": self.trust_remote_code,
            dtype_key: dtype,
        }
        if self.attn_implementation:
            load_kwargs["attn_implementation"] = self.attn_implementation
        if self.device_map is not None:
            load_kwargs["device_map"] = self.device_map
        else:
            load_kwargs["low_cpu_mem_usage"] = True

        try:
            model = AutoModelForCausalLM.from_pretrained(str(model_path), **load_kwargs)
        except (RuntimeError, ValueError) as exc:
            if (
                self.device_map is None
                and self.device.startswith("cuda")
                and "out of memory" in str(exc).lower()
            ):
                torch.cuda.empty_cache()
                self.device = "cpu"
                load_kwargs[dtype_key] = torch.float32
                model = AutoModelForCausalLM.from_pretrained(
                    str(model_path), **load_kwargs
                )
            else:
                raise

        if self.device_map is None:
            try:
                model.to(self.device)
            except RuntimeError as exc:
                if (
                    self.device.startswith("cuda")
                    and "out of memory" in str(exc).lower()
                ):
                    torch.cuda.empty_cache()
                    self.device = "cpu"
                    model.to("cpu")
                else:
                    raise

        adapter_path = self._resolve_adapter_path()
        if adapter_path is not None:
            try:
                from peft import PeftModel  # type: ignore[import-not-found]
            except ImportError as exc:  # pragma: no cover - environment dependent
                raise RuntimeError(
                    "Loading a PEFT/LoRA adapter requires `peft`. "
                    "Install it with `pip install peft`."
                ) from exc
            model = PeftModel.from_pretrained(
                model,
                str(adapter_path),
                is_trainable=False,
            )
            if self.merge_adapter:
                model = model.merge_and_unload()

        model.eval()
        self._model = model

    def load(self) -> None:
        """Eagerly load the model (useful for smoke tests)."""

        self._ensure_model()

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def _generate(self, messages: Sequence[dict[str, str]]) -> str:
        """Generate one assistant message."""

        if self.generator is not None:
            return self.generator(messages)

        self._ensure_model()
        if self._tokenizer is None or self._model is None:
            raise RuntimeError("Qwen model failed to load")

        import torch  # type: ignore[import-not-found]

        template_kwargs: dict[str, Any] = {}
        if self.enable_thinking is not None:
            template_kwargs["enable_thinking"] = self.enable_thinking

        prompt = self._tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
            **template_kwargs,
        )
        inputs = self._tokenizer(prompt, return_tensors="pt")
        model_device = getattr(self._model, "device", self.device)
        inputs = {key: value.to(model_device) for key, value in inputs.items()}

        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0,
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": self._tokenizer.eos_token_id,
        }
        if self.temperature > 0:
            generation_kwargs["temperature"] = self.temperature
            generation_kwargs["top_p"] = float(self.options.get("top_p", 0.95))
        if "repetition_penalty" in self.options:
            generation_kwargs["repetition_penalty"] = float(
                self.options["repetition_penalty"]
            )

        with torch.inference_mode():
            output = self._model.generate(**inputs, **generation_kwargs)

        prompt_length = inputs["input_ids"].shape[-1]
        new_tokens = output[0][prompt_length:]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def generate(self, messages: Sequence[dict[str, str]]) -> str:
        """Public wrapper around :meth:`_generate` for smoke tests."""

        return self._generate(messages)

    # ------------------------------------------------------------------
    # Agent loop
    # ------------------------------------------------------------------
    def run(
        self,
        transcript: str,
        context: Context,
        env: ToolEnv,
    ) -> tuple[ToolCalls, str]:
        """Run the ReAct loop and return the canonical submission fields."""

        executor = ToolExecutor(
            env,
            self.catalog,
            drop_empty_arguments=self.validator_config.drop_empty_arguments,
            ground_places=self.validator_config.ground_places,
            repair_tool_names=self.validator_config.repair_tool_names,
        )
        messages = build_messages(transcript, context, self.catalog)
        # Successful (tool, prepared-arguments) pairs.  Repeating one would
        # mutate the simulated state twice (for example booking two rides), so
        # the loop stops instead of executing the duplicate.
        successful_calls: set[tuple[str, str]] = set()

        for _ in range(self.max_turns):
            raw = self._generate(messages)
            action = parse_action(raw)

            if action is None:
                messages.append({"role": "assistant", "content": raw})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Định dạng không hợp lệ. Chỉ trả về một JSON object: "
                            '{"tool": "...", "arguments": {...}} hoặc '
                            '{"final": "..."}.'
                        ),
                    }
                )
                continue

            if "final" in action:
                break

            prepared_tool, prepared_arguments = executor.prepare(
                action["tool"],
                action.get("arguments") or {},
                context,
            )
            signature = (
                prepared_tool,
                json.dumps(prepared_arguments, ensure_ascii=False, sort_keys=True),
            )
            if signature in successful_calls:
                # Task already completed; do not execute the same mutation twice.
                messages.append({"role": "assistant", "content": raw})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Tool này đã được gọi thành công với đúng tham số đó. "
                            'Không gọi lại; trả về {"final": "..."} nếu đã xong.'
                        ),
                    }
                )
                break

            outcome = executor.call(
                action["tool"],
                action.get("arguments") or {},
                context,
            )
            if outcome.ok:
                successful_calls.add(signature)

            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": "Kết quả tool: "
                    + json.dumps(outcome.as_feedback(), ensure_ascii=False),
                }
            )

        return env.get_tool_calls(), env.get_state_hash()
