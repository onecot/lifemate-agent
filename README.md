# LifeMate Agent

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch & vLLM](https://img.shields.io/badge/Stack-PyTorch%20%7C%20vLLM%200.32-EE4C2C?style=flat)](docs/architecture.md)
[![Model Qwen3.5-4B SFT](https://img.shields.io/badge/LLM-Qwen3.5--4B%20LoRA%20SFT-1D4ED8?style=flat)](train/README.md)
[![CI](https://github.com/onecot/lifemate-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/onecot/lifemate-agent/actions/workflows/ci.yml)
[![ZaloAI 2026 LifeMate](https://img.shields.io/badge/ZaloAI%202026-LifeMate-059669?style=flat)](https://challenge.zalo.ai/portal/lifemate)

Modular Vietnamese voice-to-action tool-use agent built by **Team VN1DC** for the [Zalo AI Challenge 2026](https://challenge.zalo.ai/) — [LifeMate Track](https://challenge.zalo.ai/portal/lifemate).

---

## Overview

Given a Vietnamese spoken request, multi-turn conversation history, user profile context, and installed-app tool schemas, the agent transcribes speech and executes validated multi-step tool calls inside a stateful sandbox (`ToolEnv`)—asking via `sys.ask_missing_info` when required details are missing or abstaining on out-of-scope requests. Submissions are scored strictly by **exact final app-state hash match × tool-call F1 × 100** (a wrong final `state_hash` scores `0`).

- **Hard Competition Constraints:** Total system `< 6B` parameters (`LLM < 5B`), context `≤ 16,384` tokens, latency `≤ 30 s / sample`, offline deterministic greedy decoding (`temperature = 0`) on a single NVIDIA A30 (64 GB RAM).
- **Modular Architecture:** Plug-in ASR (`ZipFormer-150M` TorchScript RNNT / `FileASR` + history backfill), `Qwen3.5-4B` LoRA SFT with native XML tool calling, `vLLM 0.32` (`MTP2` speculative decoding + prefix caching), and pre-execution validation/grounding guards (`IdGuard`, mention-aware `DROP_ARGS`, address grounding).

---

## Architecture

![LifeMate Pipeline](docs/assets/architecture.png)

Every component swaps cleanly via YAML configs without modifying [infer.py](infer.py). The ReAct loop shares exact native-tool prompt parity between training (`train/qwen35_format.py`) and inference (`src/llm/prompt.py`), while `src/validator/` blocks hallucinated IDs, wrong parameter kinds, and schema violations before `env.call()`. See [docs/architecture.md](docs/architecture.md) for full details.

---

## Headline Result

| Scope | Score (/100) | Latency (p50 / p95 / max) | Notes |
|---|---:|---|---|
| **Public LB — Individual Best** | **61.15** | — | Personal best Public LB (634 samples); **Team VN1DC best: `63.68`** |
| **Public LB — Tracked v4 (`vLLM + MTP2`)** | **58.91** | **`4.32 s` / `8.45 s` / `12.56 s`** | `+37.25` over `21.66` v1 baseline; `0` failures, `0` samples `≥ 25 s` |
| **Held-Out Dev — Best Ablation (n=219)** | **65.75** | **`5.19 s` / `8.83 s`** | `75.80%` state hash match, `79.46%` tool F1, `3.75×` faster than Transformers |

![Public LB & Dev Ablation](docs/assets/results.png)

Full progression, 2×2 dev ablation, and git-verified individual vs. team attribution are documented in [docs/contributions.md](docs/contributions.md).

---

## Offline Synthetic Demo

Illustrative end-to-end trace showing how ASR transcripts, native XML tool calls, and deterministic guards interact (runnable offline via `DummyASR` + `DummyAgent` or synthetic `FakeEnv` unit tests):

| Stage | Synthetic Example |
|---|---|
| **Spoken Input (VI)** | *"Đặt báo thức 6 rưỡi sáng mai và xem thời tiết Hà Nội ngày mai."*<br>*(EN: "Set an alarm for 6:30 tomorrow morning and check Hanoi's weather tomorrow.")* |
| **User Context** | `date: 2026-11-02`, `city: Hà Nội`, installed apps: `alarm`, `weather` |
| **Guarded Tool Calls** | `1. alarm.create(time="06:30", date="2026-11-03")`<br>`2. weather.get_forecast(date="2026-11-03", location="Hà Nội")` *(retained by mention-aware `DROP_ARGS`)* |
| **Missing-Info Guard** | *"Nhắn cho Minh nhé"* *(EN: "Text Minh")* → `IdGuard` blocks ungrounded `contact_id` → emits `sys.ask_missing_info(...)` |
| **Submission (`JSONL`)** | `{"id": "demo_001", "tool_calls": [...], "state_hash": "<sha256>"}` |

---

## Quickstart & Testing

Run the stdlib unit test suite (covers parser, ReAct loop, `IdGuard`, mention-aware `DROP_ARGS`, grounding, repeat cache, and context trimming—no GPU or competition data required):

```bash
python -m unittest discover -s tests -v
```

Run an offline dry-run with dummy ASR/LLM plug-ins *(requires a local competition `Dataset/` layout)*:

```bash
python infer.py --config configs/default.yaml --limit 3
```

For checkpoint setup, `Qwen3.5-4B` LoRA SFT, MTP2 weight restoration, vLLM serving (`configs/exp_v4_vllm.yaml`), local evaluation, and trace inspection UI, see [docs/usage.md](docs/usage.md).

---

## Repository Map

```text
lifemate-agent/
├── src/
│   ├── asr/          # BaseASR, ZipFormer-150M RNNT, FileASR + fallback, DummyASR
│   ├── llm/          # BaseAgent, QwenAgent (Transformers), VLLMAgent (MTP2), native prompts
│   ├── validator/    # ToolExecutor, IdGuard, mention-aware DROP_ARGS, address grounding
│   ├── utils/        # Config/YAML loader, HF cache isolation, checkpoints, progress/timing
│   ├── config.py     # Typed config dataclasses
│   ├── factory.py    # Plug-in registry and pipeline wiring
│   └── pipeline.py   # LifeMatePipeline orchestration & history audio backfill
├── train/            # Qwen3.5-4B LoRA SFT, shared formatter, adapter merge/export
├── scripts/          # Env setup, checkpoint download/check, eval, 2x2 ablation, MTP restore, UI
├── configs/          # Dry-run, v3/v4 inference, and A/B/C/D dev ablation YAMLs
├── tests/            # Unit tests (agent loop, guards, grounding, progress, prompt parity)
├── docs/             # Architecture, usage, contributions & high-DPI vector visuals
├── infer.py          # Main CLI entry point (per-sample ToolEnv replay)
├── requirements.txt  # Main Python 3.10 env (Transformers, ASR, LoRA, eval, UI)
├── requirements-vllm.txt  # Linux/CUDA Python 3.12 vLLM 0.32 MTP2 serving env
└── env.sh            # Project-local HF_HOME helper
```
