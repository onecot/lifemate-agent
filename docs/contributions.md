# Contributions & Evaluation Results

![Public LB & Dev Ablation](assets/results.png)

## 1. Competition Context & Attribution

This repository contains the modular agent pipeline developed as part of **Team VN1DC** for the [Zalo AI Challenge 2026 — LifeMate Track](https://challenge.zalo.ai/portal/lifemate). To keep CV and portfolio attribution exact, team-level results and git-verified individual ownership are reported separately below.

### Headline Metrics (Public Leaderboard, 634 Samples)

| Scope | Public LB Score (/100) | Attribution |
|---|---:|---|
| **Team VN1DC Best** | **63.68** | Team-level best submission combining VN1DC ASR and agent iterations |
| **Individual Best (Author)** | **61.15** | Personal best Public LB submission from this pipeline lineage |
| **Tracked v4 Benchmark** | **58.91** | Fully logged in-repo config ([configs/exp_v4_vllm.yaml](../configs/exp_v4_vllm.yaml)); median `4.32 s`, p95 `8.45 s`, max `12.56 s`, `0` failures |

*Private Leaderboard scores were not publicly released by the organizers.*

### Team vs. Git-Verified Individual Ownership

- **Individual Ownership (100% of this repository, verified via `git log`):**
  - Sole author across all tracked commits on `main` (covering `src/`, `train/`, `scripts/`, `configs/`, `tests/`, `infer.py`, and environment setup).
  - Owned end-to-end modular pipeline architecture (`infer.py`, `src/pipeline.py`, `src/factory.py`, `src/config.py`), ASR plug-in abstractions (`ZipFormerASR`, `FileASR` + history audio backfill), native-tool `QwenAgent` & `VLLMAgent` (`MTP2` + prefix caching), deterministic validation & grounding guards (`IdGuard`, mention-aware `DROP_ARGS`, address grounding, repeat cache, 16K context guard), `Qwen3.5-4B` LoRA SFT + MTP checkpoint export (`train/`), held-out dev evaluation & 2×2 ablation harness (`scripts/`), HTML/Streamlit trace inspectors, and unit test suite (`tests/`).
- **Team VN1DC Contributions (External to this repository):**
  - Team VN1DC teammates contributed fine-tuned Vietnamese ZipFormer ASR models/precomputed transcript caches used in `FileASR` experiments, early `Qwen2.5-3B` baseline SFT checkpoints used for v1/v2 benchmarking, and collaborative error analysis that informed the shared held-out-app split and team-best `63.68` submission.

---

## 2. Iterative Public Leaderboard Progression

| Version | ASR | LLM & Serving | Guards & Tooling | Public LB (/100) | Median / p95 / Max Latency |
|---|---|---|---|---:|---|
| **v1 Baseline** | ZipFormer-150M FT | Qwen2.5-3B SFT (Transformers) | JSON ReAct baseline | 21.66 | — (100% completion, 0 system errors) |
| **v2 FileASR** | FileASR cache + ZipFormer fallback | Qwen2.5-3B SFT (Transformers) | Zero-latency transcript lookup | 21.77 | — (`+0.11` over v1) |
| **v3 Qwen3.5 SFT** | FileASR + history backfill | **Qwen3.5-4B LoRA SFT** (Transformers) | Native XML tools, `IdGuard`, `DROP_ARGS`, 8 turns | 57.62 | `11.82 s` / `27.32 s` / `28.87 s` (`+35.85` over v2) |
| **v4 vLLM + MTP2** | FileASR + history backfill | **Qwen3.5-4B LoRA SFT** (**vLLM 0.32 + MTP2**) | Prefix cache, mention-aware `DROP_ARGS`, `IdGuard` | **58.91** | **`4.32 s` / `8.45 s` / `12.56 s`** (`+1.29` over v3; `0` samples `≥25 s`) |
| **Individual Peak** | Team ASR + pipeline | Qwen3.5-4B SFT + vLLM MTP2 | Refined individual submission | **61.15** | Personal best Public LB |
| **Team VN1DC Peak** | Team VN1DC ASR ensemble | Team VN1DC best pipeline | Collaborative team submission | **63.68** | Team best Public LB |

---

## 3. Controlled 2×2 Dev Ablation (219 Held-Out-App Samples)

Evaluated on a leak-free held-out split (`219` samples touching unseen apps `exchange_rate`, `flights`, `gold_price`, `lottery`) using the identical `Qwen3.5-4B` merged SFT checkpoint, `22 s` soft budget, greedy decoding (`temp=0`), and single RTX 3090 Ti:

| Arm | Serving Backend | `DROP_ARGS` Policy | Official Score | State Hash Match | Tool-Call F1 | p50 / p95 Latency | Budget Stops | `ask_missing_info` | Out-of-Scope |
|---|---|---|---:|---:|---:|---|---:|---:|---:|
| **A** | Transformers (`QwenAgent`) | Unconditional (v3) | 54.07 | 63.93% (140/219) | 71.82% | `19.49 s` / `24.30 s` | 31 | 81.48% (22/27) | 75.00% (6/8) |
| **B** | Transformers (`QwenAgent`) | Mention-aware (v4) | 54.13 | 63.93% (140/219) | 72.30% | `19.63 s` / `24.23 s` | 30 | 77.78% (21/27) | 75.00% (6/8) |
| **D** | **vLLM 0.32 + MTP2 + Prefix Cache** | Unconditional (v3) | 65.11 | 74.89% (164/219) | 79.10% | `5.16 s` / `8.83 s` | **0** | **92.59% (25/27)** | **87.50% (7/8)** |
| **C** | **vLLM 0.32 + MTP2 + Prefix Cache** | **Mention-aware (v4)** | **65.75** | **75.80% (166/219)** | **79.46%** | **`5.19 s` / `8.83 s`** | **0** | **92.59% (25/27)** | **87.50% (7/8)** |

### Key Takeaways

- **Serving optimization unlocks accuracy under latency caps:** Switching from Transformers to `vLLM 0.32` (MTP2 + prefix caching) cut median latency **3.75×** (`19.63 s → 5.19 s`), eliminated all `30–31` budget timeouts, and raised official dev score by **`+11.62`** points (`54.13 → 65.75`).
- **Mention-aware guards reduce false drops:** Keeping optional parameters when explicitly mentioned in user speech added **`+0.64`** points on vLLM (`65.11 → 65.75`, `0` spurious drops) while preserving zero schema rejections in execution.
