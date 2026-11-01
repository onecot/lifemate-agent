"""vLLM serving plug-in with Qwen3.5 MTP2 speculative decoding.

The agent deliberately subclasses :class:`~src.llm.qwen_agent.QwenAgent` and
overrides only model loading and one-turn generation.  Prompt construction,
native tool parsing, ``IdGuard``/``DROP_ARGS``, validate-before-call, the
read/write repeat cache, the 16K context trimmer and the trace instrumentation
are therefore shared byte-for-byte with the transformers pipeline.

Requirements at runtime:

* the vLLM Python 3.12 environment (``env/vllm-py312``);
* a merged checkpoint that contains the ``mtp.*`` head.  The v3 export used
  ``AutoModelForCausalLM`` and dropped that head; run
  ``scripts/prepare_mtp_checkpoint.py`` once to restore it.

Example YAML::

    llm:
      name: vllm
      model_path: checkpoints/llm/qwen3.5_sft_v1/merged
      max_turns: 8
      max_new_tokens: 768
      max_context_tokens: 16384
      options:
        use_native_tool_calling: true
        enable_thinking: false
        dtype: bfloat16
        gpu_memory_utilization: 0.45
        gpu_memory_reserve_gib: 1.5
        max_model_len: 16384
        enable_prefix_caching: true
        speculative_method: mtp
        num_speculative_tokens: 2
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..config import ValidatorConfig
from ..utils.paths import configure_hf_environment, resolve_project_path
from .qwen_agent import Generator, QwenAgent

__all__ = ["VLLMAgent"]


class VLLMAgent(QwenAgent):
    """Qwen3.5 agent served by vLLM with MTP2 speculative decoding.

    Args:
        model_path: Local merged checkpoint directory (default: the v3 merged
            checkpoint).  Relative paths are resolved from ``tanlm/``.
        tokenizer_path: Optional tokenizer directory; defaults to
            ``model_path``.
        dtype: vLLM weight dtype (``bfloat16`` recommended).
        gpu_memory_utilization: Fraction of GPU memory reserved by vLLM
            (default 0.45, leaving room for the ASR model on a shared GPU).
        gpu_memory_reserve_gib: Free GPU memory to leave unused when deriving
            the effective utilization from currently free VRAM. Lower values
            allow vLLM to use more of a partially occupied GPU.
        max_model_len: vLLM context window; defaults to
            ``max_context_tokens``.
        enable_prefix_caching: Reuse the system prompt/tool-schema prefix
            across turns and samples.
        enable_chunked_prefill: Chunk long prefills instead of allocating one
            large activation buffer.
        speculative_method: ``"mtp"`` enables the Qwen3.5 MTP head; empty or
            ``"none"`` disables speculative decoding.
        num_speculative_tokens: Number of MTP draft tokens (2 = MTP2).
        enforce_eager: Disable CUDA graphs/torch.compile.  This is the safe
            default on a shared 24 GB GPU; set ``false`` when memory allows.
        max_num_batched_tokens: Optional vLLM prefill chunk size.
        max_num_seqs: Maximum concurrent sequences (1 for the sequential
            sample loop; it also reduces CUDA-graph/KV memory).
        compilation_config: Optional vLLM compilation dict, for example
            ``{"cudagraph_capture_sizes": [1]}`` to minimize graph memory.
        kv_cache_dtype: ``"auto"`` or ``"fp8"`` when KV memory is tight.
        tensor_parallel_size: vLLM tensor parallel size (1 for one GPU).
        seed: Sampling seed (greedy decoding is still deterministic).
        trust_remote_code: Forwarded to the tokenizer/vLLM loader.
        generator: Optional test callable; when provided no model is loaded.
        **options: ``top_p`` / ``repetition_penalty`` and other generation
            options, matching :class:`QwenAgent`.
    """

    def __init__(
        self,
        model_path: str = "checkpoints/llm/qwen3.5_sft_v1/merged",
        *,
        tokenizer_path: str = "",
        dtype: str = "bfloat16",
        gpu_memory_utilization: float = 0.45,
        gpu_memory_reserve_gib: float = 1.5,
        max_model_len: int | None = None,
        enable_prefix_caching: bool = True,
        enable_chunked_prefill: bool = True,
        speculative_method: str = "mtp",
        num_speculative_tokens: int = 2,
        enforce_eager: bool = True,
        max_num_batched_tokens: int | None = None,
        max_num_seqs: int | None = None,
        compilation_config: dict[str, Any] | None = None,
        kv_cache_dtype: str = "auto",
        tensor_parallel_size: int = 1,
        seed: int = 0,
        trust_remote_code: bool = True,
        device: str = "cuda",
        local_files_only: bool = True,
        max_turns: int = 8,
        temperature: float = 0.0,
        max_new_tokens: int = 512,
        max_context_tokens: int = 16384,
        max_seconds: float = 0.0,
        catalog: Mapping[str, Any] | None = None,
        validator_config: ValidatorConfig | None = None,
        generator: Generator | None = None,
        use_native_tool_calling: bool = True,
        hf_home: str | None = None,
        token: str | None = None,
        download: bool = False,
        enable_thinking: bool | None = False,
        **options: Any,
    ) -> None:
        super().__init__(
            model_path=model_path,
            max_turns=max_turns,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            max_context_tokens=max_context_tokens,
            max_seconds=max_seconds,
            catalog=catalog,
            validator_config=validator_config,
            generator=generator,
            use_native_tool_calling=use_native_tool_calling,
            hf_home=hf_home,
            token=token,
            download=download,
            device=device,
            local_files_only=local_files_only,
            trust_remote_code=trust_remote_code,
            enable_thinking=enable_thinking,
            **options,
        )
        self.tokenizer_path = tokenizer_path
        self.vllm_dtype = dtype
        self.gpu_memory_utilization = float(gpu_memory_utilization)
        self.gpu_memory_reserve_gib = float(gpu_memory_reserve_gib)
        if (
            not math.isfinite(self.gpu_memory_reserve_gib)
            or self.gpu_memory_reserve_gib < 0
        ):
            raise ValueError(
                "gpu_memory_reserve_gib must be a finite non-negative number"
            )
        self.max_model_len = int(max_model_len or max_context_tokens)
        self.enable_prefix_caching = bool(enable_prefix_caching)
        self.enable_chunked_prefill = bool(enable_chunked_prefill)
        self.speculative_method = str(speculative_method or "").strip().lower()
        self.num_speculative_tokens = max(0, int(num_speculative_tokens))
        self.enforce_eager = bool(enforce_eager)
        self.max_num_batched_tokens = (
            int(max_num_batched_tokens) if max_num_batched_tokens else None
        )
        self.max_num_seqs = int(max_num_seqs) if max_num_seqs else None
        self.compilation_config = (
            dict(compilation_config) if compilation_config else None
        )
        self.kv_cache_dtype = str(kv_cache_dtype or "auto")
        self.tensor_parallel_size = max(1, int(tensor_parallel_size))
        self.seed = int(seed)
        self.trust_remote_code = bool(trust_remote_code)
        self.local_files_only = bool(local_files_only)

        self._llm: Any = None
        self._vllm_load_seconds = 0.0
        self.effective_gpu_memory_utilization = self.gpu_memory_utilization
        self.startup_gpu_free_gib: float | None = None
        self.startup_gpu_total_gib: float | None = None

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    def _effective_gpu_memory_utilization(self) -> float:
        """Cap the configured fraction to currently free VRAM.

        The competition GPU is shared.  vLLM aborts if
        ``gpu_memory_utilization * total_vram`` exceeds the free memory at
        startup, so keep the configured value as a ceiling and leave the
        configured reserve for other GPU users and transient allocations.
        """

        try:
            import torch  # type: ignore[import-not-found]
        except ImportError:  # pragma: no cover - environment dependent
            return self.gpu_memory_utilization
        if not torch.cuda.is_available():
            return self.gpu_memory_utilization
        free, total = torch.cuda.mem_get_info()
        if total <= 0:
            return self.gpu_memory_utilization
        gib = 1024**3
        self.startup_gpu_free_gib = float(free) / gib
        self.startup_gpu_total_gib = float(total) / gib
        reserve = self.gpu_memory_reserve_gib * gib
        safe = max(0.0, (float(free) - reserve) / float(total))
        if safe <= 0:
            raise RuntimeError(
                "Insufficient free GPU memory for vLLM: "
                f"{self.startup_gpu_free_gib:.2f} GiB free, "
                f"{self.gpu_memory_reserve_gib:.2f} GiB reserve"
            )
        return min(self.gpu_memory_utilization, safe)

    def _resolve_tokenizer_path(self, model_path: Any) -> Path:
        if self.tokenizer_path:
            return resolve_project_path(self.tokenizer_path)
        return Path(str(model_path))

    def _speculative_config(self) -> dict[str, Any] | None:
        if self.speculative_method in {"", "none", "off", "false"}:
            return None
        if self.speculative_method != "mtp":
            raise ValueError(
                "VLLMAgent currently supports speculative_method='mtp' or "
                f"'none', got {self.speculative_method!r}"
            )
        if self.num_speculative_tokens < 1:
            return None
        return {
            "method": "mtp",
            "num_speculative_tokens": self.num_speculative_tokens,
        }

    def _ensure_model(self) -> None:
        """Lazy-load the HF tokenizer and the vLLM engine."""

        if self._llm is not None:
            return

        configure_hf_environment(self.hf_home, force=bool(self.hf_home))
        try:
            from transformers import AutoTokenizer  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "VLLMAgent requires transformers and vLLM. Run it with the "
                "vLLM Python 3.12 environment (env/vllm-py312)."
            ) from exc
        try:
            from vllm import LLM  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "VLLMAgent requires vLLM. Run it with the vLLM Python 3.12 "
                "environment (env/vllm-py312)."
            ) from exc

        model_path = self._resolve_model_path()
        tokenizer_path = self._resolve_tokenizer_path(model_path)
        print(
            f"VLLMAgent: loading tokenizer from {tokenizer_path}...",
            flush=True,
        )
        self._tokenizer = AutoTokenizer.from_pretrained(
            str(tokenizer_path),
            trust_remote_code=self.trust_remote_code,
            use_fast=True,
            local_files_only=self.local_files_only,
        )
        if self._tokenizer.pad_token_id is None and self._tokenizer.eos_token_id is not None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        effective_utilization = self._effective_gpu_memory_utilization()
        self.effective_gpu_memory_utilization = effective_utilization
        llm_kwargs: dict[str, Any] = {
            "model": str(model_path),
            "tokenizer": str(tokenizer_path),
            "trust_remote_code": self.trust_remote_code,
            "dtype": self.vllm_dtype,
            "gpu_memory_utilization": effective_utilization,
            "max_model_len": self.max_model_len,
            "enable_prefix_caching": self.enable_prefix_caching,
            "enforce_eager": self.enforce_eager,
            "tensor_parallel_size": self.tensor_parallel_size,
            "seed": self.seed,
            "disable_log_stats": True,
        }
        if self.enable_chunked_prefill is not None:
            llm_kwargs["enable_chunked_prefill"] = self.enable_chunked_prefill
        if self.max_num_batched_tokens:
            llm_kwargs["max_num_batched_tokens"] = self.max_num_batched_tokens
        if self.max_num_seqs:
            llm_kwargs["max_num_seqs"] = self.max_num_seqs
        if self.compilation_config:
            llm_kwargs["compilation_config"] = self.compilation_config
        if self.kv_cache_dtype and self.kv_cache_dtype != "auto":
            llm_kwargs["kv_cache_dtype"] = self.kv_cache_dtype
        speculative = self._speculative_config()
        if speculative is not None:
            llm_kwargs["speculative_config"] = speculative

        print(
            "VLLMAgent: starting vLLM engine "
            f"(max_model_len={self.max_model_len}, "
            f"gpu_memory_utilization={effective_utilization:.3f}, "
            f"gpu_memory_reserve_gib={self.gpu_memory_reserve_gib:.2f}, "
            f"free_vram_gib={self.startup_gpu_free_gib}, "
            f"speculative={speculative or 'none'})...",
            flush=True,
        )
        started = time.perf_counter()
        self._llm = LLM(**llm_kwargs)
        self._vllm_load_seconds = time.perf_counter() - started

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------
    def _sampling_params(self) -> Any:
        from vllm import SamplingParams  # type: ignore[import-not-found]

        kwargs: dict[str, Any] = {
            "temperature": self.temperature,
            "max_tokens": self.max_new_tokens,
            "skip_special_tokens": True,
        }
        if self.temperature > 0:
            kwargs["top_p"] = float(self.options.get("top_p", 0.95))
            if "top_k" in self.options:
                kwargs["top_k"] = int(self.options["top_k"])
        if "repetition_penalty" in self.options:
            kwargs["repetition_penalty"] = float(
                self.options["repetition_penalty"]
            )

        stop_ids: list[int] = []
        unk_id = getattr(self._tokenizer, "unk_token_id", None)
        for token in ("<|im_end|>", "<|endoftext|>"):
            token_id = self._tokenizer.convert_tokens_to_ids(token)
            if token_id is not None and token_id != unk_id:
                stop_ids.append(int(token_id))
        eos = self._tokenizer.eos_token_id
        if isinstance(eos, (list, tuple)):
            stop_ids.extend(int(item) for item in eos if item is not None)
        elif eos is not None:
            stop_ids.append(int(eos))
        if stop_ids:
            kwargs["stop_token_ids"] = list(dict.fromkeys(stop_ids))
        return SamplingParams(**kwargs)

    def _generate(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[Mapping[str, Any]] | None = None,
        max_time: float | None = None,
    ) -> str:
        """Generate one assistant message with vLLM.

        ``max_time`` is checked between turns by the shared ReAct loop; vLLM's
        ``SamplingParams`` has no wall-clock cap, so a single turn is bounded by
        ``max_new_tokens`` instead.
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
        if self._llm is None or self._tokenizer is None:
            raise RuntimeError("vLLM engine failed to load")

        messages, prompt, stats = self._fit_context(messages, tools)
        started = time.perf_counter()
        outputs = self._llm.generate(
            [prompt],
            self._sampling_params(),
            use_tqdm=False,
        )
        elapsed = time.perf_counter() - started
        result = outputs[0]
        completion = result.outputs[0]
        stats["prompt_tokens"] = len(result.prompt_token_ids)
        stats["generated_tokens"] = len(completion.token_ids)
        stats["vllm_generate_seconds"] = round(elapsed, 4)
        stats["vllm_load_seconds"] = round(self._vllm_load_seconds, 4)
        stats["vllm_gpu_memory_utilization"] = round(
            self.effective_gpu_memory_utilization, 4
        )
        stats["vllm_gpu_memory_reserve_gib"] = self.gpu_memory_reserve_gib
        stats["vllm_max_model_len"] = self.max_model_len
        metrics = getattr(result, "metrics", None)
        if metrics is not None:
            stats["vllm_metrics"] = {
                "num_generation_tokens": getattr(
                    metrics, "num_generation_tokens", None
                ),
                "spec_decode_num_accepted_tokens": getattr(
                    metrics, "spec_decode_num_accepted_tokens", None
                ),
                "spec_decode_num_draft_tokens": getattr(
                    metrics, "spec_decode_num_draft_tokens", None
                ),
            }
        self._last_generation_stats = stats
        return completion.text.strip()
