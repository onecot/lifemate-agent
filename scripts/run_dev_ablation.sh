#!/usr/bin/env bash
# Run the controlled A/B/C/D Dev matrix sequentially on the single GPU.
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

run_arm() {
  local arm="$1" backend="$2" config="$3" interpreter="$4"
  local dir="outputs/ablation/${arm}"
  local log="${dir}/run.log"
  local start end status eval_status
  mkdir -p "$dir"
  start="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf '[%s] START %s backend=%s config=%s interpreter=%s\n' \
    "$start" "$arm" "$backend" "$config" "$interpreter"
  printf 'command: %s infer.py --config %s --split dev --dataset-root %s --output %s/submission.jsonl --trace-output %s/trace.jsonl\n' \
    "$interpreter" "$config" "$DATA_ROOT" "$dir" "$dir" >> "$log"
  printf 'started_utc=%s\n' "$start" >> "$log"

  if [[ "$backend" == "transformers" ]]; then
    env PYTHONPATH="$TF_PYTHONPATH" PYTHONDONTWRITEBYTECODE=1 \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false \
      "$interpreter" infer.py --config "$config" --split dev \
      --dataset-root "$DATA_ROOT" --output "$dir/submission.jsonl" \
      --trace-output "$dir/trace.jsonl" >> "$log" 2>&1
    status=$?
  else
    env PYTHONDONTWRITEBYTECODE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
      TOKENIZERS_PARALLELISM=false "$interpreter" infer.py \
      --config "$config" --split dev --dataset-root "$DATA_ROOT" \
      --output "$dir/submission.jsonl" --trace-output "$dir/trace.jsonl" \
      >> "$log" 2>&1
    status=$?
  fi
  end="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'inference_exit=%s\nended_utc=%s\n' "$status" "$end" >> "$log"

  if [[ -f "$dir/submission.jsonl" ]]; then
    env PYTHONPATH="$TF_PYTHONPATH" PYTHONDONTWRITEBYTECODE=1 \
      "$TF_PY" scripts/eval_local.py --submission "$dir/submission.jsonl" \
      --labels "$LABELS" --split dev --dataset-root "$DATA_ROOT" \
      --out "$dir/eval.json" --show-errors 0 >> "$log" 2>&1
    eval_status=$?
    printf 'evaluator_exit=%s\n' "$eval_status" >> "$log"
  else
    printf 'evaluator_not_run=missing_submission\n' >> "$log"
    eval_status=127
  fi
  printf '[%s] DONE %s inference_exit=%s evaluator_exit=%s\n' \
    "$end" "$arm" "$status" "$eval_status"
  return 0
}

printf 'Dev ablation driver started UTC=%s revision=%s\n' \
  "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$(git rev-parse HEAD)"
run_arm A_transformers_v3 transformers configs/ablation_dev_A.yaml "$TF_PY"
run_arm B_transformers_v4 transformers configs/ablation_dev_B.yaml "$TF_PY"
run_arm C_vllm_v4 vllm configs/ablation_dev_C.yaml "$VLLM_PY"
run_arm D_vllm_v3 vllm configs/ablation_dev_D.yaml "$VLLM_PY"
printf 'Dev ablation matrix completed UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
