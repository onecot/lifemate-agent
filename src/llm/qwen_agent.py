"""Qwen tool-calling agent backed by a local or Hub checkpoint.

The loop is deliberately small and explicit:

1. Build the conversation (JSON prompt, or native Qwen3.5 tool template).
2. Ask Qwen for a reply, which may contain several tool calls.
3. Parse native XML / JSON calls; repair, ground, guard and validate each one.
4. Execute only the valid calls, append their results, and continue until the
   model replies without a call or ``max_turns`` is reached.
5. Return ``env.get_tool_calls()`` and ``env.get_state_hash()``.

The 57.94 pipeline's hard guards are ported here:

* ``DROP_ARGS`` removes optional parameters the user did not mention;
* ``IdGuard`` rejects invented ids and ids of the wrong kind;
* rejected calls are returned to the model as feedback but never reach
  ``env.call()``, so they cannot pollute the submission;
* repeated ``(tool, arguments)`` calls return the cached result instead of
  mutating the simulated state twice.  The cache is absolute for ``read``
  tools; a ``write`` call is allowed again in a later turn, because the gold
  data contains intentional duplicate writes (for example two redemptions).
* the prompt is kept under the model context window by trimming the oldest
  history turns before generation.

Weights are resolved from ``tanlm/checkpoints/llm/`` by default.  When the
directory is missing or incomplete and a ``repo_id`` is configured, the model is
downloaded from the Hugging Face Hub into that directory.  Loading is lazy so
dry-runs and unit tests never import torch / transformers.
"""

from __future__ import annotations

import ast
import json
import re
import time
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
from ..utils.progress import disable_transformers_progress, quiet_hf_progress
from ..validator.guards import IdGuard
from ..validator.validator import ToolExecutor
from .base import BaseAgent
from .prompt import build_messages, build_native_messages, native_tool_schemas

__all__ = ["QwenAgent", "parse_action", "parse_turn"]

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_CALL_RE = re.compile(r"<tool_call>(.*?)(?:</tool_call>|$)", re.DOTALL)
_FUNC_RE = re.compile(r"<function=([^>\s]+)>(.*?)(?:</function>|$)", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL)

Generator = Callable[[Sequence[dict[str, str]]], str]

#: Tokens kept free between the prompt and the model context limit.  The chat
#: template and the model's own position handling can add a few tokens, so the
#: prompt must fit with a small reserve.
_CONTEXT_SAFETY_MARGIN = 64


def _tool_payload(outcome: Any, native: bool) -> dict[str, Any]:
    """Conversation payload for one executed/rejected tool call.

    Native Qwen3.5 was trained with the raw tool result (``{"ok": true, ...}``),
    so it must see exactly that.  The JSON-mode baseline keeps the richer
    ``as_feedback`` wrapper used by the v2 pipeline.  A rejected call is
    returned as ``{"ok": false, "error": "... (not executed)"}`` so it cannot be
    mistaken for a successful result.
    """

    if not native:
        return outcome.as_feedback()
    if outcome.executed:
        result = outcome.result
        if isinstance(result, Mapping):
            return dict(result)
        return {"ok": False, "error": "tool returned no result"}
    error = outcome.validation.error or "call rejected"
    return {"ok": False, "error": f"{error} (not executed)"}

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


def _coerce_value(value: Any, spec: Mapping[str, Any] | None) -> Any:
    """Convert one native XML parameter value using its JSON-schema type.

    The Qwen chat template writes every parameter as text.  Strings stay raw;
    numbers, booleans, arrays and objects are parsed back with ``json.loads``
    (then ``ast.literal_eval`` for the template's Python-style rendering).
    """

    if not isinstance(value, str):
        return value
    if (spec or {}).get("type") == "string":
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        pass
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def _schema_properties(
    tool_name: str,
    schemas: Mapping[str, Any] | None,
) -> Mapping[str, Any]:
    """Return ``parameters.properties`` for a tool schema, or an empty map."""

    if not schemas:
        return {}
    schema = schemas.get(tool_name)
    if not isinstance(schema, Mapping):
        return {}
    function = schema.get("function")
    if not isinstance(function, Mapping):
        return {}
    parameters = function.get("parameters")
    if not isinstance(parameters, Mapping):
        return {}
    properties = parameters.get("properties")
    return properties if isinstance(properties, Mapping) else {}


def _call_from_item(item: Any) -> dict[str, Any] | None:
    """Convert one OpenAI/Qwen call object to ``{"tool", "arguments"}``."""

    if not isinstance(item, Mapping):
        return None
    function = item.get("function")
    if isinstance(function, Mapping):
        name = function.get("name")
        arguments = function.get("arguments") or {}
    else:
        name = item.get("tool") or item.get("name") or item.get("action")
        if isinstance(name, Mapping):
            name = name.get("name")
        arguments = item.get("arguments") or item.get("args") or {}
    if isinstance(name, str) and name.strip():
        return {
            "tool": name.strip(),
            "arguments": _coerce_arguments(arguments),
        }
    return None


def _calls_from_json(data: Any) -> list[dict[str, Any]]:
    """Extract every call from a JSON object/list in a supported shape."""

    if isinstance(data, list):
        return [
            call
            for item in data
            if (call := _call_from_item(item)) is not None
        ]
    if not isinstance(data, Mapping):
        return []

    tool_calls = data.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        return [
            call
            for item in tool_calls
            if (call := _call_from_item(item)) is not None
        ]

    call = _call_from_item(data)
    return [call] if call is not None else []


def parse_turn(
    raw: str,
    schemas: Mapping[str, Any] | None = None,
) -> tuple[str, list[dict[str, Any]], str | None]:
    """Parse one model reply into ``(reply, calls, final)``.

    Native Qwen3.5 XML is tried first::

        <tool_call>
        <function=calendar.list_events>
        <parameter=date_from>
        2026-11-01
        </parameter>
        </function>
        </tool_call>

    A single reply may contain several ``<tool_call>`` blocks.  JSON shapes are
    accepted as a fallback (``{"tool_calls": [...]}``, ``{"tool": ...}`` or a
    bare list of calls), as is a JSON object inside ``<tool_call>``.

    Args:
        raw: Decoded model output for one turn.
        schemas: ``{tool_name: function_schema}`` used to type XML parameters.

    Returns:
        ``reply`` text before the first call, a list of
        ``{"tool": ..., "arguments": {...}}`` calls, and a final answer when
        the model ended the loop.
    """

    if not raw or not raw.strip():
        return "", [], None

    calls: list[dict[str, Any]] = []
    for body in _CALL_RE.findall(raw):
        function = _FUNC_RE.search(body)
        if function:
            name = function.group(1).strip()
            properties = _schema_properties(name, schemas)
            arguments: dict[str, Any] = {}
            for key, value in _PARAM_RE.findall(function.group(2)):
                arguments[key] = _coerce_value(value, properties.get(key))
            calls.append({"tool": name, "arguments": arguments})
            continue

        data = _extract_json(body)
        if isinstance(data, Mapping) and "final" in data:
            final = str(data["final"])
            return final, [], final
        calls.extend(_calls_from_json(data))

    if calls:
        reply = raw.split("<tool_call>", 1)[0].strip()
        return reply, calls, None

    data = _extract_json(raw)
    if isinstance(data, Mapping) and "final" in data:
        final = str(data["final"])
        return final, [], final
    if isinstance(data, (Mapping, list)):
        calls = _calls_from_json(data)
        if calls:
            reply = ""
            if isinstance(data, Mapping):
                reply = str(data.get("reply") or data.get("content") or "").strip()
            return reply, calls, None

    return raw.strip(), [], None


def parse_action(raw: str) -> dict[str, Any] | None:
    """Parse one model action (backward-compatible helper).

    Supported shapes::

        {"tool": "app.tool", "arguments": {...}}
        {"name": "app.tool", "arguments": {...}}
        {"final": "..."}
        {"tool_calls": [{"function": {"name": "...", "arguments": "..."}}]}

    Returns:
        The first ``{"tool": ..., "arguments": {...}}``, ``{"final": ...}``, or
        ``None`` when the response is not a supported call/final shape.
    """

    _, calls, final = parse_turn(raw)
    if final is not None:
        return {"final": final}
    if calls:
        return calls[0]
    return None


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
        max_turns: Maximum number of tool-calling turns (default 8).
        temperature: Sampling temperature; ``0`` means greedy decoding.
        max_new_tokens: Generation budget per turn.
        max_context_tokens: Hard prompt budget (default 16384).  Before each
            generation the oldest history turns are removed until the rendered
            prompt plus ``max_new_tokens`` fits under this limit.
        max_seconds: Soft LLM budget per sample (0 = no budget).  The loop
            stops before starting another turn when the budget is exhausted.
        catalog: Split tool catalog used by the prompt and validator.
        validator_config: Grounding / DROP_ARGS / id-guard / repair flags.
        generator: Optional callable ``messages -> text`` for tests.  When
            provided, no model is loaded.
        use_native_tool_calling: Pass the sample's tool schemas to the
            tokenizer chat template and parse Qwen3.5 XML calls.  Required for
            the Qwen3.5 SFT checkpoint; keep ``False`` for the Qwen2.5 JSON
            baseline.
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
        max_turns: int = 8,
        temperature: float = 0.0,
        max_new_tokens: int = 512,
        max_context_tokens: int = 16384,
        max_seconds: float = 0.0,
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
        self.max_context_tokens = max(1, int(max_context_tokens))
        self.max_seconds = max(0.0, float(max_seconds or 0.0))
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
        #: Trace of the most recent ``run`` call (turn counts, prompt tokens,
        #: rejected calls, dropped arguments and stop reason).  The pipeline
        #: copies it into ``PipelineResult.trace``; ``infer.py`` writes it to
        #: ``outputs/trace.jsonl``.
        self.last_trace: dict[str, Any] = {}
        self._last_generation_stats: dict[str, Any] = {}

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
            quiet_hf_progress()
            import transformers  # type: ignore[import-not-found]
            from transformers import (  # type: ignore[import-not-found]
                AutoModelForCausalLM,
                AutoTokenizer,
            )

            disable_transformers_progress()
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
    # Generation / context fitting
    # ------------------------------------------------------------------
    def _render_prompt(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None,
    ) -> str:
        """Render the chat template for one generation turn."""

        template_kwargs: dict[str, Any] = {}
        if tools:
            template_kwargs["tools"] = list(tools)
        if self.enable_thinking is not None:
            template_kwargs["enable_thinking"] = self.enable_thinking
        try:
            return self._tokenizer.apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=True,
                **template_kwargs,
            )
        except TypeError:
            if tools:
                raise RuntimeError(
                    "This tokenizer chat template does not support tools=...; "
                    "native tool calling requires a Qwen3.5-style template."
                )
            template_kwargs.pop("enable_thinking", None)
            return self._tokenizer.apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=True,
                **template_kwargs,
            )

    def _token_ids(self, text: str) -> list[int]:
        """Tokenise ``text`` and return a flat list of ids."""

        encoded = self._tokenizer(text)
        ids = getattr(encoded, "input_ids", None)
        if ids is None and isinstance(encoded, Mapping):
            ids = encoded.get("input_ids")
        if ids is None:
            ids = encoded
        if isinstance(ids, list) and ids and isinstance(ids[0], list):
            ids = ids[0]
        return list(ids or [])

    def _count_prompt_tokens(self, prompt: str) -> int:
        return len(self._token_ids(prompt))

    @staticmethod
    def _last_user_index(messages: Sequence[dict[str, Any]]) -> int | None:
        return max(
            (index for index, message in enumerate(messages) if message.get("role") == "user"),
            default=None,
        )

    @classmethod
    def _request_index(cls, messages: Sequence[dict[str, Any]]) -> int | None:
        """Index of the final user request.

        JSON-mode prompts put transcript+profile in a single user message whose
        content starts with ``Transcript từ ASR:``; later repair messages are
        not the request.  Native mode uses the last user message.
        """

        for index in range(len(messages) - 1, -1, -1):
            message = messages[index]
            if message.get("role") != "user":
                continue
            content = message.get("content")
            if isinstance(content, str) and content.startswith("Transcript từ ASR:"):
                return index
        return cls._last_user_index(messages)

    def _drop_oldest_history_group(self, messages: list[dict[str, Any]]) -> int:
        """Remove the oldest history user turn and its assistant/tool replies.

        The final user request and every message after it are preserved.  The
        function returns the number of removed messages (0 when there is no
        history left).
        """

        last_user = self._request_index(messages)
        if last_user is None:
            return 0
        start = 1 if messages and messages[0].get("role") == "system" else 0
        if start >= last_user:
            return 0
        first = next(
            (
                index
                for index in range(start, last_user)
                if messages[index].get("role") == "user"
            ),
            None,
        )
        if first is None:
            # Malformed history (no user message): drop one non-system item.
            del messages[start]
            return 1
        end = next(
            (
                index
                for index in range(first + 1, last_user)
                if messages[index].get("role") == "user"
            ),
            last_user,
        )
        removed = end - first
        del messages[first:end]
        return removed

    def _drop_oldest_tool_group(self, messages: list[dict[str, Any]]) -> bool:
        """Drop the oldest assistant+tool round after the final user request.

        At least one (the most recent) round is always kept so the model still
        sees the latest tool results.
        """

        last_user = self._request_index(messages)
        if last_user is None:
            return False
        assistants = [
            index
            for index in range(last_user + 1, len(messages))
            if messages[index].get("role") == "assistant"
        ]
        if len(assistants) <= 1:
            return False
        del messages[assistants[0] : assistants[1]]
        return True

    def _truncate_last_user(
        self,
        messages: list[dict[str, Any]],
        excess: int,
    ) -> bool:
        """Last-resort truncation of the final user request content.

        The request is usually the only thing in that message (native mode), so
        the tail is kept.  JSON-mode prompts keep the transcript at the head and
        the history at the tail, so those keep the head after the embedded
        history section has already been removed.
        """

        last_user = self._request_index(messages)
        if last_user is None:
            return False
        content = messages[last_user].get("content")
        if not isinstance(content, str) or not content.strip():
            return False
        ids = self._token_ids(content)
        if not ids:
            return False
        # The budget already reserves ``max_new_tokens`` and the safety margin,
        # so removing exactly the excess keeps the request as intact as
        # possible.
        keep = max(1, len(ids) - max(1, excess))
        if keep >= len(ids):
            return False
        try:
            if content.startswith("Transcript từ ASR:"):
                truncated = self._tokenizer.decode(ids[:keep], skip_special_tokens=True)
            else:
                truncated = self._tokenizer.decode(ids[-keep:], skip_special_tokens=True)
        except TypeError:  # pragma: no cover - unusual tokenizer API
            truncated = self._tokenizer.decode(ids[:keep] if content.startswith("Transcript từ ASR:") else ids[-keep:])
        messages[last_user] = {**messages[last_user], "content": truncated}
        return True

    def _fit_context(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None,
    ) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
        """Trim the oldest history until prompt + generation fit under 16K.

        Returns the fitted message list, the rendered prompt and a stats dict
        used by the agent trace.
        """

        working = [dict(message) for message in messages]
        prompt = self._render_prompt(working, tools)
        initial_tokens = self._count_prompt_tokens(prompt)
        budget = max(
            1,
            self.max_context_tokens - self.max_new_tokens - _CONTEXT_SAFETY_MARGIN,
        )
        stats: dict[str, Any] = {
            "prompt_tokens_before_trim": initial_tokens,
            "prompt_tokens": initial_tokens,
            "context_budget": budget,
            "max_context_tokens": self.max_context_tokens,
            "context_trimmed": False,
            "trimmed_history_turns": 0,
            "trimmed_tool_groups": 0,
        }
        if initial_tokens <= budget:
            return working, prompt, stats

        stats["context_trimmed"] = True
        # JSON-mode prompts embed history inside the user message; remove that
        # section first so the transcript/profile stay intact.
        for index, message in enumerate(working):
            if message.get("role") != "user":
                continue
            content = message.get("content")
            marker = "\n\nLịch sử hội thoại:"
            if isinstance(content, str) and marker in content:
                working[index] = {
                    **message,
                    "content": content.split(marker, 1)[0],
                }
                stats["trimmed_history_turns"] += 1

        prompt = self._render_prompt(working, tools)
        tokens = self._count_prompt_tokens(prompt)
        while tokens > budget:
            if self._drop_oldest_history_group(working):
                stats["trimmed_history_turns"] += 1
            elif self._drop_oldest_tool_group(working):
                stats["trimmed_tool_groups"] += 1
            elif not self._truncate_last_user(working, tokens - budget):
                raise ValueError(
                    "Prompt cannot fit the model context window: "
                    f"{tokens} tokens > {budget} budget "
                    f"(max_context_tokens={self.max_context_tokens}, "
                    f"max_new_tokens={self.max_new_tokens})"
                )
            prompt = self._render_prompt(working, tools)
            tokens = self._count_prompt_tokens(prompt)
        stats["prompt_tokens"] = tokens
        return working, prompt, stats

    def _generate(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
        max_time: float | None = None,
    ) -> str:
        """Generate one assistant message, optionally with native tools.

        The prompt is measured before ``generate`` and the oldest history turns
        are trimmed when it approaches ``max_context_tokens``.  ``max_time`` is
        a wall-clock cap forwarded to ``model.generate`` so one slow turn cannot
        blow the per-sample budget.
        """

        if self.generator is not None:
            self._last_generation_stats = {
                "prompt_tokens_before_trim": None,
                "prompt_tokens": None,
                "context_budget": None,
                "max_context_tokens": self.max_context_tokens,
                "context_trimmed": False,
                "trimmed_history_turns": 0,
                "trimmed_tool_groups": 0,
                "generated_tokens": None,
            }
            return self.generator(messages)

        self._ensure_model()
        if self._tokenizer is None or self._model is None:
            raise RuntimeError("Qwen model failed to load")

        import torch  # type: ignore[import-not-found]

        messages, prompt, stats = self._fit_context(messages, tools)
        inputs = self._tokenizer(prompt, return_tensors="pt")
        model_device = getattr(self._model, "device", self.device)
        inputs = {key: value.to(model_device) for key, value in inputs.items()}

        # Qwen3.5 ends an assistant turn with <|im_end|>; older checkpoints may
        # use <|endoftext|>.  Pass both so generation never runs into the next
        # synthetic turn.
        eos_ids: list[int] = []
        unk_id = getattr(self._tokenizer, "unk_token_id", None)
        for token in ("<|im_end|>", "<|endoftext|>"):
            token_id = self._tokenizer.convert_tokens_to_ids(token)
            if token_id is not None and token_id != unk_id:
                eos_ids.append(int(token_id))
        eos = self._tokenizer.eos_token_id
        if isinstance(eos, (list, tuple)):
            eos_ids.extend(int(item) for item in eos if item is not None)
        elif eos is not None:
            eos_ids.append(int(eos))
        eos_ids = list(dict.fromkeys(eos_ids))

        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0,
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": eos_ids or None,
        }
        if self.temperature > 0:
            generation_kwargs["temperature"] = self.temperature
            generation_kwargs["top_p"] = float(self.options.get("top_p", 0.95))
        if "repetition_penalty" in self.options:
            generation_kwargs["repetition_penalty"] = float(
                self.options["repetition_penalty"]
            )
        if max_time is not None and max_time > 0:
            generation_kwargs["max_time"] = float(max_time)

        with torch.inference_mode():
            output = self._model.generate(**inputs, **generation_kwargs)

        prompt_length = inputs["input_ids"].shape[-1]
        new_tokens = output[0][prompt_length:]
        stats["prompt_tokens"] = int(prompt_length)
        stats["generated_tokens"] = int(new_tokens.shape[-1])
        self._last_generation_stats = stats
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def generate(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
    ) -> str:
        """Public wrapper around :meth:`_generate` for smoke tests."""

        return self._generate(messages, tools=tools)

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

        native = bool(self.use_native_tool_calling)
        tools: list[dict[str, Any]] | None = None
        schemas: dict[str, Any] | None = None
        messages: list[dict[str, Any]]
        if native:
            if not self.catalog:
                raise ValueError(
                    "use_native_tool_calling requires the split tool catalog"
                )
            tools = native_tool_schemas(context, self.catalog)
            schemas = {tool["function"]["name"]: tool for tool in tools}
            messages = build_native_messages(transcript, context, self.catalog)
        else:
            messages = build_messages(transcript, context, self.catalog)

        executor = ToolExecutor(
            env,
            self.catalog,
            drop_empty_arguments=self.validator_config.drop_empty_arguments,
            drop_optional_arguments=self.validator_config.drop_optional_arguments,
            drop_optional_arguments_if_mentioned=(
                self.validator_config.drop_optional_arguments_if_mentioned
            ),
            ground_places=self.validator_config.ground_places,
            repair_tool_names=self.validator_config.repair_tool_names,
            id_guard=IdGuard.from_context(context),
        )
        # Cache key -> feedback.  Reads are deduplicated across the whole
        # sample; writes use a per-turn key so an intentional duplicate in a
        # later turn (for example two redemptions) still executes.
        cache: dict[str, dict[str, Any]] = {}
        started = time.perf_counter()
        trace: dict[str, Any] = {
            "turns": 0,
            "stop_reason": "max_turns",
            "prompt_tokens": [],
            "generated_tokens": [],
            "turn_details": [],
            "rejected_calls": [],
            "dropped_arguments": [],
            "cache_hits": 0,
            "context_trimmed": False,
            "trimmed_history_turns": 0,
            "trimmed_tool_groups": 0,
            "max_context_tokens": self.max_context_tokens,
        }
        self.last_trace = trace

        try:
            for turn_index in range(self.max_turns):
                remaining: float | None = None
                if self.max_seconds:
                    remaining = self.max_seconds - (time.perf_counter() - started)
                    if remaining <= 0:
                        # Keep the calls already executed; a cut-off turn is
                        # not parsed.
                        trace["stop_reason"] = "budget"
                        break

                raw = self._generate(messages, tools=tools, max_time=remaining)
                trace["turns"] += 1
                generation = dict(self._last_generation_stats or {})
                prompt_tokens = generation.get("prompt_tokens")
                generated_tokens = generation.get("generated_tokens")
                trace["prompt_tokens"].append(prompt_tokens)
                trace["generated_tokens"].append(generated_tokens)
                if generation.get("context_trimmed"):
                    trace["context_trimmed"] = True
                trace["trimmed_history_turns"] += int(
                    generation.get("trimmed_history_turns") or 0
                )
                trace["trimmed_tool_groups"] += int(
                    generation.get("trimmed_tool_groups") or 0
                )

                if native and "</think>" in raw:
                    # Qwen3.5 may still emit a thinking block; calls drafted
                    # inside the thoughts are not calls (reference behaviour).
                    raw = raw.rpartition("</think>")[2].strip()
                reply, calls, final = parse_turn(raw, schemas)

                turn_detail: dict[str, Any] = {
                    "turn": trace["turns"],
                    "prompt_tokens": prompt_tokens,
                    "generated_tokens": generated_tokens,
                    "context_trimmed": bool(generation.get("context_trimmed")),
                    "calls": [str(call.get("tool") or "") for call in calls],
                    "rejected": [],
                    "cache_hits": 0,
                    "final": final is not None,
                }
                # Optional serving metrics (vLLM): latency and MTP acceptance.
                for key in (
                    "vllm_generate_seconds",
                    "vllm_metrics",
                    "vllm_gpu_memory_utilization",
                    "vllm_gpu_memory_reserve_gib",
                    "vllm_max_model_len",
                ):
                    if generation.get(key) is not None:
                        turn_detail[key] = generation[key]
                if generation.get("vllm_load_seconds") is not None:
                    trace["vllm_load_seconds"] = generation["vllm_load_seconds"]
                trace["turn_details"].append(turn_detail)

                if final is not None:
                    trace["stop_reason"] = "final"
                    break

                if not calls:
                    if native:
                        # A native reply without a call is the final answer.
                        turn_detail["final"] = True
                        trace["stop_reason"] = "final"
                        break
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

                prepared: list[tuple[str, dict[str, Any], str]] = []
                for call in calls:
                    tool_name, arguments, dropped = executor.prepare_with_details(
                        str(call.get("tool") or ""),
                        call.get("arguments") or {},
                        context,
                        utterance=transcript,
                    )
                    for key, value in dropped.items():
                        trace["dropped_arguments"].append(
                            {
                                "turn": trace["turns"],
                                "tool": tool_name,
                                "key": key,
                                "value": value,
                                "reason": (
                                    "optional argument not mentioned in "
                                    "utterance/profile"
                                ),
                            }
                        )
                    key = json.dumps(
                        [tool_name, arguments],
                        ensure_ascii=False,
                        sort_keys=True,
                    )
                    prepared.append((tool_name, arguments, key))

                if native:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": reply,
                            "tool_calls": [
                                {
                                    "type": "function",
                                    "function": {
                                        "name": tool_name,
                                        "arguments": arguments,
                                    },
                                }
                                for tool_name, arguments, _ in prepared
                            ],
                        }
                    )
                else:
                    messages.append({"role": "assistant", "content": raw})

                all_repeated = True
                for tool_name, arguments, key in prepared:
                    # Absolute dedup for reads; per-turn dedup for writes.
                    cache_key = (
                        f"{key}|turn={turn_index}"
                        if executor.is_write(tool_name)
                        else key
                    )
                    if cache_key in cache:
                        payload = cache[cache_key]
                        trace["cache_hits"] += 1
                        turn_detail["cache_hits"] += 1
                    else:
                        all_repeated = False
                        outcome = executor.call_prepared(tool_name, arguments)
                        if not outcome.executed:
                            rejection = {
                                "turn": trace["turns"],
                                "tool": tool_name,
                                "arguments": arguments,
                                "stage": outcome.validation.stage,
                                "reason": outcome.validation.error,
                            }
                            trace["rejected_calls"].append(rejection)
                            turn_detail["rejected"].append(rejection)
                        payload = _tool_payload(outcome, native)
                        cache[cache_key] = payload

                    if native:
                        messages.append(
                            {
                                "role": "tool",
                                "content": json.dumps(payload, ensure_ascii=False),
                            }
                        )
                    else:
                        messages.append(
                            {
                                "role": "user",
                                "content": "Kết quả tool: "
                                + json.dumps(payload, ensure_ascii=False),
                            }
                        )

                if all_repeated:
                    # Nothing but repeats: the model is looping.  The cached
                    # results are already in the conversation; stop here.
                    trace["stop_reason"] = "repeated"
                    break
        except Exception as exc:
            trace["stop_reason"] = "error"
            trace["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            trace["elapsed_seconds"] = round(time.perf_counter() - started, 3)
            trace["tool_calls"] = env.get_tool_calls()
            trace["state_hash"] = env.get_state_hash()

        return env.get_tool_calls(), env.get_state_hash()
