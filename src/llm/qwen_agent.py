"""Qwen tool-calling agent skeleton.

The loop is deliberately small and explicit:

1. Build a prompt containing the transcript, context and installed tools.
2. Ask Qwen for one JSON action.
3. Parse ``{"tool": ..., "arguments": ...}``; ground + validate + execute it.
4. Append the tool result and continue until ``{"final": ...}`` or
   ``max_turns`` is reached.
5. Return ``env.get_tool_calls()`` and ``env.get_state_hash()``.

Model loading is lazy.  Tests and dry-runs can inject a ``generator`` callable,
so the control flow is testable without transformers / torch.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Mapping, Sequence

from ..config import ValidatorConfig
from ..types import Context, ToolCalls, ToolEnv
from ..validator.validator import ToolExecutor
from .base import BaseAgent
from .prompt import build_messages

__all__ = ["QwenAgent", "parse_action"]

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

Generator = Callable[[Sequence[dict[str, str]]], str]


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
        model_path: Hugging Face id or local checkpoint.
        device: ``cpu``, ``cuda``, ``cuda:0``, ...
        max_turns: Maximum number of tool-calling turns.
        temperature: Sampling temperature; ``0`` means greedy decoding.
        max_new_tokens: Generation budget per turn.
        catalog: Split tool catalog used by the prompt and validator.
        validator_config: Grounding / drop-args / repair flags.
        generator: Optional callable ``messages -> text`` for tests.  When
            provided, no model is loaded.
        use_native_tool_calling: Reserved for the tokenizer's tool template.
        **options: Extra generation options kept for future use.

    Raises:
        ValueError: If ``model_path`` is empty and no generator is provided.
    """

    def __init__(
        self,
        model_path: str,
        device: str = "cpu",
        max_turns: int = 6,
        temperature: float = 0.0,
        max_new_tokens: int = 512,
        catalog: Mapping[str, Any] | None = None,
        validator_config: ValidatorConfig | None = None,
        generator: Generator | None = None,
        use_native_tool_calling: bool = False,
        **options: Any,
    ) -> None:
        if generator is None and not model_path:
            raise ValueError("QwenAgent requires model_path or a generator callable")
        if max_turns < 1:
            raise ValueError("max_turns must be at least 1")

        self.model_path = model_path
        self.device = device
        self.max_turns = max_turns
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.catalog = catalog
        self.validator_config = validator_config or ValidatorConfig()
        self.generator = generator
        self.use_native_tool_calling = use_native_tool_calling
        self.options = options

        self._model: Any = None
        self._tokenizer: Any = None

    def _ensure_model(self) -> None:
        """Lazy-load tokenizer and causal LM."""

        if self._model is not None:
            return
        try:
            import torch  # noqa: F401  # type: ignore[import-not-found]
            from transformers import (  # type: ignore[import-not-found]
                AutoModelForCausalLM,
                AutoTokenizer,
            )
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "QwenAgent requires torch and transformers. Install them in the "
                "real inference environment, or use `python infer.py --dry-run`."
            ) from exc

        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=True,
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype="auto",
            trust_remote_code=True,
        )
        self._model.to(self.device)
        self._model.eval()

    def _generate(self, messages: Sequence[dict[str, str]]) -> str:
        """Generate one assistant message."""

        if self.generator is not None:
            return self.generator(messages)

        self._ensure_model()
        if self._tokenizer is None or self._model is None:
            raise RuntimeError("Qwen model failed to load")

        import torch  # type: ignore[import-not-found]

        prompt = self._tokenizer.apply_chat_template(
            list(messages),
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self.device)
        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0,
        }
        if self.temperature > 0:
            generation_kwargs["temperature"] = self.temperature

        with torch.no_grad():
            output = self._model.generate(**inputs, **generation_kwargs)

        prompt_length = inputs["input_ids"].shape[-1]
        new_tokens = output[0][prompt_length:]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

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

            outcome = executor.call(
                action["tool"],
                action.get("arguments") or {},
                context,
            )
            messages.append({"role": "assistant", "content": raw})
            messages.append(
                {
                    "role": "user",
                    "content": "Kết quả tool: "
                    + json.dumps(outcome.as_feedback(), ensure_ascii=False),
                }
            )

        return env.get_tool_calls(), env.get_state_hash()
