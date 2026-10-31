#!/usr/bin/env bash
# Launch the LifeMate Qwen3.5 SFT with the shared transformers-5 environment.
#
#   nohup bash train/launch_sft.sh > outputs/sft_qwen35.log 2>&1 &
#
# Any extra arguments are passed through, e.g. --load-in-4bit or --limit 8.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export PYTHONPATH="/path/to/ZaloAI/env/qwen35-py310-tfm5.20:/path/to/ZaloAI/env/venv-se-py310-torch2.6/lib/python3.10/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY="/path/to/ZaloAI/env/conda-zac-py310-torch2.6-tfm5.20/bin/python"
MODEL="${TANLM_QWEN35_MODEL:-/path/to/ZaloAI/env/hf_cache/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a}"

exec "$PY" train/sft_qwen35.py \
  --model "$MODEL" \
  --output-dir checkpoints/llm/qwen3.5_sft_v1 \
  --epochs 2 \
  --lr 1e-4 \
  --rank 16 \
  --lora-alpha 32 \
  --lora-dropout 0.05 \
  --batch-size 1 \
  --grad-accum 8 \
  --max-seq-length 16384 \
  --bf16 \
  "$@"
