#!/usr/bin/env bash
# Retry only the vLLM arms, keeping the original configs and policy settings.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TANLM_ROOT="${TANLM_ROOT:-$ROOT}"
export TANLM_ROOT
cd "$TANLM_ROOT"
ENV_ROOT="${TANLM_ENV_ROOT:-$TANLM_ROOT/../env}"
TF_PY="${TANLM_TF_PY:-$ENV_ROOT/conda-zac-py310-torch2.6-tfm5.20/bin/python}"
TF_PYTHONPATH="$ENV_ROOT/qwen35-py310-tfm5.20:$ENV_ROOT/venv-se-py310-torch2.6/lib/python3.10/site-packages"
VLLM_PY="${TANLM_VLLM_PY:-$ENV_ROOT/vllm-py312/cpython-3.12.12-linux-x86_64-gnu/bin/python}"

for _py in "$TF_PY" "$VLLM_PY"; do
  if [[ ! -x "$_py" ]]; then
    echo "python not found: $_py (set TANLM_ENV_ROOT or TANLM_TF_PY/TANLM_VLLM_PY)" >&2
    exit 1
  fi
done

RETRY_TAG="${RETRY_TAG:-retry}"

run_arm() {
  local arm="$1" config="$2" dir="outputs/ablation/${1}_${RETRY_TAG}"
  local log="${dir}/run.log" started ended inference_status evaluator_status
  mkdir -p "$dir"
  started="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf '[%s] START %s config=%s interpreter=%s\n' \
    "$started" "$arm" "$config" "$VLLM_PY"
  printf 'command: %s infer.py --config %s --split dev --dataset-root outputs/dev_eval --output %s/submission.jsonl --trace-output %s/trace.jsonl\n' \
    "$VLLM_PY" "$config" "$dir" "$dir" >> "$log"
  printf 'started_utc=%s\n' "$started" >> "$log"

  if env PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    TOKENIZERS_PARALLELISM=false "$VLLM_PY" infer.py --config "$config" \
    --split dev --dataset-root outputs/dev_eval \
    --output "$dir/submission.jsonl" --trace-output "$dir/trace.jsonl" \
    >> "$log" 2>&1; then
    inference_status=0
  else
    inference_status=$?
  fi
  ended="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'inference_exit=%s\nended_utc=%s\n' "$inference_status" "$ended" >> "$log"

  if [[ -f "$dir/submission.jsonl" ]]; then
    if env PYTHONPATH="$TF_PYTHONPATH" PYTHONDONTWRITEBYTECODE=1 \
      "$TF_PY" scripts/eval_local.py --submission "$dir/submission.jsonl" \
      --labels outputs/dev_eval/dev/dev.jsonl --split dev \
      --dataset-root outputs/dev_eval --out "$dir/eval.json" --show-errors 0 \
      >> "$log" 2>&1; then
      evaluator_status=0
    else
      evaluator_status=$?
    fi
    printf 'evaluator_exit=%s\n' "$evaluator_status" >> "$log"
  else
    evaluator_status=127
    printf 'evaluator_not_run=missing_submission\n' >> "$log"
  fi
  printf '[%s] DONE %s inference_exit=%s evaluator_exit=%s\n' \
    "$ended" "$arm" "$inference_status" "$evaluator_status"
}

printf 'vLLM retry driver started UTC=%s revision=%s\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(git rev-parse HEAD)"
run_arm C_vllm_v4 configs/ablation_dev_C.yaml
run_arm D_vllm_v3 configs/ablation_dev_D.yaml
printf 'vLLM retry driver completed UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
