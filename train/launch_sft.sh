#!/usr/bin/env bash
# Launch the LifeMate Qwen3.5 SFT with the shared transformers-5 environment.
#
#   nohup bash train/launch_sft.sh > outputs/sft_qwen35.log 2>&1 &
#
# Any extra arguments are passed through, e.g. --load-in-4bit or --limit 8.
#
# Overridable environment variables (all optional):
#   TANLM_ROOT        project root (default: parent of this script's directory)
#   TANLM_ENV_ROOT    directory holding the shared envs (default: $TANLM_ROOT/../env)
#   TANLM_PY          python executable for training
#   TANLM_QWEN35_MODEL  local Qwen3.5-4B snapshot directory
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TANLM_ROOT="${TANLM_ROOT:-$ROOT}"
export TANLM_ROOT
cd "$TANLM_ROOT"

ENV_ROOT="${TANLM_ENV_ROOT:-$TANLM_ROOT/../env}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HOME="${HF_HOME:-$TANLM_ROOT/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PY="${TANLM_PY:-$TANLM_ROOT/.venv/bin/python}"
if [[ ! -x "$PY" && -x "$ENV_ROOT/conda-zac-py310-torch2.6-tfm5.20/bin/python" ]]; then
  echo "Local .venv not found; falling back to $ENV_ROOT/conda-zac-py310-torch2.6-tfm5.20" >&2
  PY="$ENV_ROOT/conda-zac-py310-torch2.6-tfm5.20/bin/python"
  export PYTHONPATH="$ENV_ROOT/qwen35-py310-tfm5.20:$ENV_ROOT/venv-se-py310-torch2.6/lib/python3.10/site-packages${PYTHONPATH:+:$PYTHONPATH}"
fi
MODEL="${TANLM_QWEN35_MODEL:-$ENV_ROOT/hf_cache/hub/models--Qwen--Qwen3.5-4B/snapshots/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a}"

if [[ ! -x "$PY" ]]; then
  echo "python not found: $PY (set TANLM_PY or TANLM_ENV_ROOT)" >&2
  exit 1
fi
if [[ ! -d "$MODEL" ]]; then
  echo "Qwen3.5-4B snapshot not found: $MODEL (set TANLM_QWEN35_MODEL)" >&2
  exit 1
fi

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
