# Usage Guide

## 1. Environment & Project-Local Cache

All Hugging Face caches and model weights stay inside the repository directory (`.cache/huggingface/` and `checkpoints/`), configured before any ML library import by [src/utils/paths.py](../src/utils/paths.py).

```bash
# Create self-contained project-local virtual environments
./scripts/setup_env.sh               # .venv (Python 3.10: Transformers, ASR, SFT, UI)
WITH_VLLM=1 ./scripts/setup_env.sh   # also .venv-vllm (Linux/CUDA Python 3.12: vLLM 0.32)

# Optional: export project-local HF_HOME for external CLI tools
source env.sh
```

| Environment | Requirements File | Key Packages |
|---|---|---|
| Standard Python (3.10–3.12+) | *(stdlib only)* | Unit tests, dry-run inference, config/trace utilities (`scripts/make_ui.py`) |
| Main / Transformers / ASR | [requirements.txt](../requirements.txt) | `torch==2.6.0`, `transformers==5.20.2`, `peft`, `torchaudio`, `soundfile`, `sentencepiece`, `num2words` |
| vLLM Serving (Linux/CUDA) | [requirements-vllm.txt](../requirements-vllm.txt) | `vllm==0.32.0`, `torch==2.13.0`, `transformers==5.19.0`, `flashinfer-python` |

---

## 2. Offline Dry-Run & Unit Tests

Run the full unit test suite without GPU weights or competition data:

```bash
python -m unittest discover -s tests -v
```

Smoke-test the end-to-end pipeline using `DummyASR` and `DummyAgent` (requires a local split directory matching the LifeMate `Dataset/` layout):

```bash
python infer.py --config configs/default.yaml --limit 3
```

---

## 3. Checkpoints & Model Setup

Expected local checkpoint layout (gitignored):

```text
checkpoints/
├── asr/
│   ├── zipformer-150m-cr-ctc-rnnt-6000h/   # jit_script.pt, bpe.model
│   └── zipformer-ft/                       # fine-tuned jit_script.pt (optional)
└── llm/
    ├── Qwen3.5-4B/                         # base weights
    └── qwen3.5_sft_v1/merged/              # merged LoRA + restored MTP head
```

Download and verify models before running real inference:

```bash
python scripts/download_models.py --config configs/experiment_real.yaml
python scripts/check_models.py --config configs/experiment_real.yaml
```

---

## 4. Training & Checkpoint Export (`train/`)

### Dry-Run Dataset Verification (No GPU Required)

```bash
python train/sft_qwen35.py \
  --model checkpoints/llm/Qwen3.5-4B \
  --output-dir outputs/sft_dryrun \
  --dry-run
```

### LoRA SFT Training (Single 24 GB GPU)

```bash
python train/sft_qwen35.py \
  --model checkpoints/llm/Qwen3.5-4B \
  --output-dir checkpoints/llm/qwen3.5_sft_v1 \
  --epochs 2 \
  --lr 1e-4 \
  --rank 16 \
  --lora-alpha 32 \
  --lora-dropout 0.05 \
  --batch-size 1 \
  --grad-accum 8 \
  --max-seq-length 16384 \
  --bf16
```

Use `--load-in-4bit` for QLoRA when VRAM is constrained.

### Merge Adapter & Restore MTP Head for vLLM

```bash
# 1. Merge LoRA into standalone safetensors
python train/export_model.py \
  --base checkpoints/llm/Qwen3.5-4B \
  --adapter checkpoints/llm/qwen3.5_sft_v1 \
  --output checkpoints/llm/qwen3.5_sft_v1/merged \
  --check

# 2. Restore mtp.* tensors from base Qwen3.5-4B for vLLM MTP2 speculative decoding
python scripts/prepare_mtp_checkpoint.py \
  --base checkpoints/llm/Qwen3.5-4B \
  --merged checkpoints/llm/qwen3.5_sft_v1/merged
```

---

## 5. Inference, Local Evaluation & Trace Inspector

### Full Inference (`v4`: vLLM MTP2 + Prefix Caching)

```bash
python infer.py --config configs/exp_v4_vllm.yaml
```

For Transformers-only inference (without vLLM):

```bash
python infer.py --config configs/exp_v3_qwen35_sft.yaml
```

### Held-Out Dev Evaluation & 2×2 Ablation

Build the 219-sample held-out-app dev set, score predictions locally, or run the full A/B/C/D ablation matrix (`Transformers` vs `vLLM MTP2` × unconditional vs mention-aware `DROP_ARGS`):

```bash
python scripts/prepare_dev_eval.py
python scripts/eval_local.py \
  --submission outputs/submission_dev.jsonl \
  --gold outputs/dev_eval/dev/dev.jsonl \
  --dataset-root Dataset

# Full 2x2 ablation + aggregation
bash scripts/run_dev_ablation.sh
python scripts/summarize_ablation.py
```

### Static HTML Trace Inspector

Generate a self-contained HTML trace viewer for local error analysis (output goes to gitignored `reports/ui/`):

```bash
python scripts/make_ui.py \
  --submission outputs/submission_public_v4_vllm.jsonl \
  --trace outputs/submission_public_v4_vllm.trace.jsonl \
  --output reports/ui/inspect.html
```
