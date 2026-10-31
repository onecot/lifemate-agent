#!/usr/bin/env bash
# Wait for the running Qwen3.5 SFT to finish, then merge the LoRA adapter.
#
#   nohup bash scripts/wait_and_export.sh > outputs/wait_and_export.log 2>&1 &
#
# The watcher only exits successfully when adapter_model.safetensors exists and
# train/export_model.py --check reports a loadable config.
#
# Overridable environment variables (all optional):
#   TANLM_ROOT      project root (default: parent of this script's directory)
#   TANLM_ENV_ROOT  directory holding the shared envs (default: $TANLM_ROOT/../env)
#   TANLM_PY        python executable used to merge the adapter
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TANLM_ROOT="${TANLM_ROOT:-$ROOT}"
export TANLM_ROOT
cd "$TANLM_ROOT"

ENV_ROOT="${TANLM_ENV_ROOT:-$TANLM_ROOT/../env}"
PID_FILE="$TANLM_ROOT/outputs/sft_qwen35.pid"
ADAPTER="$TANLM_ROOT/checkpoints/llm/qwen3.5_sft_v1"
MERGED="$ADAPTER/merged"

if [[ ! -f "$PID_FILE" ]]; then
  echo "missing PID file: $PID_FILE" >&2
  exit 1
fi
PID="$(cat "$PID_FILE")"

echo "waiting for SFT PID $PID ..."
while kill -0 "$PID" 2>/dev/null; do
  sleep 60
done

if [[ ! -f "$ADAPTER/adapter_model.safetensors" || ! -f "$ADAPTER/adapter_config.json" ]]; then
  echo "training finished without a saved adapter in $ADAPTER" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HOME="${HF_HOME:-$TANLM_ROOT/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export PYTHONPATH="$ENV_ROOT/qwen35-py310-tfm5.20:$ENV_ROOT/venv-se-py310-torch2.6/lib/python3.10/site-packages${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1

PY="${TANLM_PY:-$ENV_ROOT/conda-zac-py310-torch2.6-tfm5.20/bin/python}"

if [[ ! -x "$PY" ]]; then
  echo "python not found: $PY (set TANLM_PY or TANLM_ENV_ROOT)" >&2
  exit 1
fi

echo "exporting $ADAPTER -> $MERGED ..."
"$PY" train/export_model.py \
  --adapter "$ADAPTER" \
  --output "$MERGED" \
  --check

echo "export done: $MERGED"
