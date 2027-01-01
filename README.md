<div align="center">
  <h1>LifeMate Agent</h1>
  <p>
    Modular Vietnamese voice-to-action tool-use agent (&lt;5B Qwen3.5 LoRA SFT, vLLM MTP2, deterministic guards).<br />
    Built with <strong>Team VN1DC</strong> for the <a href="https://challenge.zalo.ai/">Zalo AI Challenge 2026</a> (<a href="https://challenge.zalo.ai/portal/lifemate">LifeMate Track</a>).
  </p>
  <p>
    <a href="docs/architecture.md">Architecture</a> ·
    <a href="docs/usage.md">Usage</a> ·
    <a href="docs/contributions.md">Contributions</a>
  </p>
  <p>
    <a href="https://github.com/onecot/lifemate-agent/actions/workflows/ci.yml"><img src="https://github.com/onecot/lifemate-agent/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
    <a href="#results"><img src="https://img.shields.io/badge/Public%20LB-61.15%20%2F%20100-1d4ed8?style=flat" alt="Public LB: 61.15 / 100" /></a>
    <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat" alt="Python 3.10+" />
    <a href="#quickstart--testing"><img src="https://img.shields.io/badge/Unit%20Tests-44-047857?style=flat" alt="44 Unit Tests" /></a>
    <a href="docs/architecture.md"><img src="https://img.shields.io/badge/LLM-Qwen3.5--4B%20%7C%20vLLM%20MTP2-111827?style=flat" alt="Qwen3.5-4B | vLLM MTP2" /></a>
  </p>
</div>

## Overview

Turns Vietnamese voice requests into validated multi-step tool calls inside a stateful app sandbox (`ToolEnv`).

- **Scoring:** Exact final app-state hash match × Tool-Call F1 × 100 (wrong `state_hash` scores 0).
- **Constraints:** `< 6B` total params (`< 5B` LLM), `≤ 16K` context, `≤ 30 s/sample`, offline greedy decoding on 1× NVIDIA A30.
- **Stack:** `ZipFormer-150M` ASR, `Qwen3.5-4B` LoRA SFT (native XML tools), `vLLM 0.32` (`MTP2` + prefix cache), and deterministic pre-execution guards.

---

## Results

- **61.15 / 100** — Personal Public LB peak (**63.68** Team VN1DC best, 634 samples)
- **58.91 / 100** — Tracked v4 benchmark (**4.32 s** median, **12.56 s** max, **0** failures)
- **65.75 / 100** — Held-out dev ablation (n=219; **3.75×** faster than Transformers, **0** timeouts)

![Public LB & Dev Ablation](docs/assets/results.png)

> Full v1→v4 progression, 2×2 dev ablation, and git-verified individual vs. team ownership: **[docs/contributions.md](docs/contributions.md)**

---

## Architecture

![LifeMate Pipeline](docs/assets/architecture.png)

- **Plug-in stages:** Swap ASR (`ZipFormer` / `FileASR`) and LLM (`Transformers` / `vLLM`) via YAML without touching [infer.py](infer.py).
- **Train/infer parity:** Shared native XML tool schema and chat template across `train/qwen35_format.py` and `src/llm/prompt.py`.
- **Pre-execution guards:** `IdGuard`, address grounding, and mention-aware `DROP_ARGS` reject bad IDs and schema drift before `env.call()`.

> Full system design, guard rules, and SFT details: **[docs/architecture.md](docs/architecture.md)**

---

## Demo (Synthetic Offline Examples)

| Spoken Input (VI / EN) | Guarded Agent Calls | Outcome |
|---|---|---|
| *"Đặt báo thức 6 rưỡi sáng mai và xem thời tiết Hà Nội"*<br>Set a 6:30 AM alarm tomorrow & check Hanoi weather | `alarm.create(time="06:30", date="2026-11-03")`<br>`weather.get_forecast(date="2026-11-03", location="Hà Nội")` | Mention-aware guard keeps `location` → valid `state_hash` |
| *"Nhắn cho Minh nhé"*<br>Text Minh *(missing contact ID & content)* | `IdGuard` blocks invented ID →<br>`sys.ask_missing_info(...)` | Asks for missing details instead of corrupting state |

---

## Quickstart & Testing

Run the standalone unit test suite (no GPU or competition data needed):

```bash
python -m unittest discover -s tests -v
```

Run an offline dry-run with dummy ASR/LLM plug-ins *(requires local `Dataset/` layout)*:

```bash
python infer.py --config configs/default.yaml --limit 3
```

> Environment setup (`scripts/setup_env.sh`), LoRA SFT, MTP2 export, vLLM serving, and trace UI: **[docs/usage.md](docs/usage.md)**

---

## Repo Map

```text
lifemate-agent/
├── src/            # Modular plug-ins: asr/, llm/, validator/, utils/, pipeline.py
├── train/          # Qwen3.5-4B LoRA SFT, shared XML formatter, adapter export
├── scripts/        # Env setup, checkpoint tools, local eval, 2x2 ablation, trace UI
├── configs/        # Dry-run, v3/v4 inference, and A/B/C/D dev ablation YAMLs
├── tests/          # Stdlib unit tests (ReAct loop, guards, grounding, prompt parity)
├── docs/           # architecture.md, usage.md, contributions.md & vector assets/
└── infer.py        # CLI entry point (per-sample ToolEnv replay)
```
