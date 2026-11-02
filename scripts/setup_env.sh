#!/usr/bin/env bash
# Create self-contained environments inside tanlm/.
#
#   ./scripts/setup_env.sh                 # Python 3.10: transformers + ASR + UI
#   WITH_VLLM=1 ./scripts/setup_env.sh     # also Python 3.12: vLLM serving
#
# Nothing outside tanlm/ is written.  Python interpreters themselves are
# supplied by the host; packages live in tanlm/.venv and tanlm/.venv-vllm.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
VENV="${VENV:-$ROOT/.venv}"
WITH_VLLM="${WITH_VLLM:-0}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$ROOT/.cache/pip}"
mkdir -p "$PIP_CACHE_DIR"

if [[ "$WITH_VLLM" == "1" && "$(uname -s)" != "Linux" ]]; then
  echo "vLLM/CUDA serving is Linux-only; on macOS use requirements.txt only." >&2
  exit 1
fi

if ! "$PYTHON" -c 'import sys; raise SystemExit(not ((3, 10) <= sys.version_info[:2] <= (3, 12)))'; then
  echo "Main env needs Python 3.10-3.12; got: $("$PYTHON" -V 2>&1)" >&2
  exit 1
fi

bootstrap_pip() {
  local target="$1"
  local host="$2"
  # Avoid ensurepip on NFS: use the host pip's --python target support when
  # available, then fall back to the venv's own ensurepip.
  if ! "$target" -m pip --version >/dev/null 2>&1; then
    if "$host" -m pip --python "$target" --version >/dev/null 2>&1; then
      "$host" -m pip --python "$target" install --upgrade pip setuptools wheel
    else
      "$target" -m ensurepip --upgrade
      "$target" -m pip install --upgrade pip setuptools wheel
    fi
  fi
}

echo "[1/2] main env: $VENV"
"$PYTHON" -m venv --clear --without-pip "$VENV"
bootstrap_pip "$VENV/bin/python" "$PYTHON"
"$VENV/bin/python" -m pip install -r "$ROOT/requirements.txt"

if [[ "$WITH_VLLM" == "1" ]]; then
  PY312="${PY312:-}"
  if [[ -z "$PY312" ]]; then
    for candidate in \
      "$ROOT/../env/vllm-py312/cpython-3.12.12-linux-x86_64-gnu/bin/python" \
      "python3.12" \
      "python3"; do
      if command -v "$candidate" >/dev/null 2>&1; then
        PY312="$candidate"
        break
      fi
    done
  fi
  if [[ -z "$PY312" ]]; then
    echo "No Python 3.12 interpreter found for vLLM; set PY312=/path/to/python3.12" >&2
    exit 1
  fi
  if ! "$PY312" -c 'import sys; raise SystemExit(sys.version_info[:2] != (3, 12))'; then
    echo "vLLM needs Python 3.12, got: $("$PY312" -V 2>&1)" >&2
    exit 1
  fi
  if [[ "$(uname -s)" != "Linux" ]]; then
    echo "vLLM/CUDA serving is Linux-only; use requirements.txt on macOS." >&2
    exit 1
  fi
  VLLM_VENV="$ROOT/.venv-vllm"
  echo "[2/2] vLLM env: $VLLM_VENV (using $PY312)"
  "$PY312" -m venv --clear --without-pip "$VLLM_VENV"
  bootstrap_pip "$VLLM_VENV/bin/python" "$PY312"
  "$VLLM_VENV/bin/python" -m pip install -r "$ROOT/requirements-vllm.txt"
else
  echo "[2/2] vLLM env skipped (set WITH_VLLM=1 to install it)"
fi

echo
echo "Done."
echo "  main : $VENV/bin/python"
echo "  vllm : $ROOT/.venv-vllm/bin/python (if WITH_VLLM=1)"
