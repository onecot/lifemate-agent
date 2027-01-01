# Architecture

![LifeMate Pipeline](assets/architecture.png)

## 1. System Overview

LifeMate Agent is a modular, configuration-driven voice-to-action pipeline built for the [Zalo AI Challenge 2026 — LifeMate Track](https://challenge.zalo.ai/portal/lifemate). Every stage (ASR, LLM agent, validator/grounding, and environment adapter) is decoupled behind typed protocols so implementations swap cleanly via YAML configs without editing [infer.py](../infer.py).

### Competition Constraints & Design Targets

| Constraint | Requirement | Implementation |
|---|---|---|
| Total parameters | `< 6B` | `ZipFormer-150M` (~153M) + `Qwen3.5-4B` (~4.54B) = ~4.69B |
| LLM size & context | `< 5B`, `≤ 16,384` tokens | `Qwen3.5-4B` LoRA SFT (merged bf16), 16K context trimmer |
| Latency cap | `≤ 30 s / sample` | `vLLM 0.32` + `MTP2` speculative decoding + prefix caching (`4.32 s` p50, `12.56 s` max) |
| Determinism & privacy | Offline, `temperature = 0`, no direct `state.json` inspection | Greedy decoding, fixed seeds, isolated per-sample `ToolEnv` |
| Target hardware | Single NVIDIA A30, 16-core Xeon, 64 GB RAM | `gpu_memory_utilization: 0.45`, project-local HF cache |

---

## 2. Pipeline Stages

### Entry Point & Orchestration (`infer.py`, `src/pipeline.py`, `src/factory.py`)

- **Configuration (`src/config.py`, `src/utils/yaml_lite.py`):** Parses YAML into typed dataclasses (`ASRConfig`, `LLMConfig`, `ValidatorConfig`, `RuntimeConfig`) with zero external YAML dependency.
- **Factory (`src/factory.py`):** Instantiates plug-ins (`dummy`, `file`, `zipformer` for ASR; `dummy`, `qwen`, `vllm` for LLM) and wires `LifeMatePipeline`.
- **Execution (`infer.py`):** Loads ASR and LLM once per run, creates a fresh `ToolEnv` sandbox per sample, invokes `LifeMatePipeline.run_sample()`, and streams `submission.jsonl` (`id`, `tool_calls`, `state_hash`) plus per-sample trace and latency records.

### Stage 1: ASR Plug-in (`src/asr/`)

- **Contract (`src/asr/base.py`):** `BaseASR.transcribe(audio_path, sample_id, clip_key)`.
- **ZipFormer RNNT (`src/asr/zipformer_asr.py`):** TorchScript ZipFormer-150M CR-CTC-RNNT encoder/decoder with SentencePiece BPE decoding (`16 kHz` mono, 80-bin mel filterbanks, chunked streaming).
- **FileASR with Fallback (`src/asr/file_asr.py`):** O(1) lookup against precomputed transcript JSONL files (for both the current utterance and missing multi-turn history audio), falling back lazily to `ZipFormerASR` on cache misses.
- **History Backfill (`src/pipeline.py`):** Transcribes any missing user history clips before invoking the agent so multi-turn conversational context is complete.

### Stage 2: Multi-Turn ReAct Agent (`src/llm/`, `train/`)

- **Prompt & Tool Parity (`src/llm/prompt.py`, `train/qwen35_format.py`):** Shared native Qwen3.5 chat-template builder serializing system rules, user profile/time/location context, installed-app JSON schemas, and multi-turn tool history. Inference and SFT share identical formatting (`enable_thinking=False`).
- **Transformers Backend (`src/llm/qwen_agent.py`):** Parses native `<tool_call><function=...>` XML blocks, supports multi-call turns (`≤ 8` turns), enforces the 16,384-token context window by trimming oldest history turns, maintains a read/write repeat cache, and applies a soft wall-clock budget (`28 s`).
- **vLLM Backend (`src/llm/vllm_agent.py`):** Subclasses the ReAct loop while replacing generation with `vLLM 0.32`, enabling:
  - **MTP2 Speculative Decoding** (`method="mtp"`, `num_speculative_tokens=2`) using restored MTP weights (`scripts/prepare_mtp_checkpoint.py`),
  - **Prefix Caching** for the static system prompt and app tool schemas across multi-turn steps,
  - **Chunked Prefill** for predictable GPU memory headroom alongside ASR.

### Stage 3: Deterministic Validation & Grounding (`src/validator/`)

Every parsed tool call passes through `ToolExecutor` (`src/validator/validator.py`) before touching `ToolEnv`:

1. **Tool Name & Argument Repair (`src/validator/validator.py`):** Strips empty values and normalizes minor tool-name formatting drift against the installed catalog.
2. **Place & Self-Reference Grounding (`src/validator/grounding.py`):** Resolves implicit references (*home*, *office*, user profile fields) from structured user context.
3. **Mention-Aware `DROP_ARGS` (`src/validator/guards.py`):** Drops high-drift optional parameters unless the user utterance explicitly mentions the value (with domain alias support for vehicle types, bill categories, and e-wallets). Verified never to drop schema-required parameters.
4. **`IdGuard` Provenance & Kind Check (`src/validator/guards.py`):** Tracks every entity ID seeded from user context or returned by prior tool observations, blocking hallucinated IDs or cross-kind misuse (e.g., passing a `contact_id` as a `beneficiary_id`).
5. **Validate-Before-Execute:** Calls `env.validate()` before `env.call()`. Rejected calls are returned to the LLM as structured error observations so the model can self-correct or ask via `sys.ask_missing_info`, never polluting the final submission.

---

## 3. Training Architecture (`train/`)

- **Supervised Fine-Tuning (`train/sft_qwen35.py`):** LoRA (`r=16`, `alpha=32`, `dropout=0.05`, `bf16`, `lr=1e-4`, 2 epochs) on `Qwen3.5-4B` over 1,326 train samples (holding out 219 samples across unseen apps `exchange_rate`, `flights`, `gold_price`, `lottery` for leak-free dev evaluation).
- **Assistant-Only Loss & Memory Efficiency:** Masks prompt/tool tokens (`labels=-100`) and computes `lm_head` only on target positions via `logits_to_keep`, preventing OOM on the 248K vocabulary at 16K sequence length on a single 24 GB GPU.
- **Export (`train/export_model.py` + `scripts/prepare_mtp_checkpoint.py`):** Merges LoRA adapters into a standalone `safetensors` checkpoint and restores the base model's `mtp.*` tensors for vLLM MTP2 serving.
