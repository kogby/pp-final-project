#!/bin/bash
# One-time setup on a GB10 (DGX Spark, Ubuntu, CUDA at /usr/local/cuda). No sudo needed.
#   bash scripts/gb10/setup.sh
# Safe to rerun: finished steps are skipped. If the box already has a CUDA llama-server,
# the model or a Python env, export LLAMA_BIN / AGENTSCHED_MODEL / PY first and those
# steps are skipped. The model download is the slow part (5 GB; 25-60 min on a slow
# link) and resumes if interrupted.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
LLAMA=data/llama.cpp-cuda
LLAMA_TAG=b12110      # commit cd959bae9, the build used on the Macs

echo "== 1/5 llama.cpp with CUDA ($LLAMA_TAG)"
if [ -n "${LLAMA_BIN:-}" ]; then
  echo "LLAMA_BIN set: using the llama-server in $LLAMA_BIN, not building"
elif [ ! -x "$LLAMA/build/bin/llama-server" ]; then
  [ -d "$LLAMA" ] || git clone --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$LLAMA"
  # The web UI is off: the prebuilt UI download does not match this commit and breaks the build.
  cmake -S "$LLAMA" -B "$LLAMA/build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 \
    -DCMAKE_CUDA_COMPILER="${CUDACXX:-/usr/local/cuda/bin/nvcc}" -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DCMAKE_BUILD_TYPE=Release
  cmake --build "$LLAMA/build" -j "$(nproc)" --target llama-server
fi
SERVER="${LLAMA_BIN:-$LLAMA/build/bin}/llama-server"
"$SERVER" --version 2>&1 | grep -E "^version|built with" || true
"$SERVER" --version 2>&1 | grep -q cd959ba || \
  echo "NOTE: this llama-server is not commit cd959bae9 ($LLAMA_TAG); slot save/restore may behave differently"

echo "== 2/5 Python environment"
if [ -n "${PY:-}" ]; then
  echo "PY set: using $PY"
elif command -v uv > /dev/null; then
  uv sync --extra dev
elif [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv && .venv/bin/pip install -q -e ".[dev]"
fi
PY=${PY:-.venv/bin/python}

echo "== 3/5 tool workspace and kernels"
"$PY" -m agentsched.toolsuite setup

echo "== 4/5 model"
if [ -n "${AGENTSCHED_MODEL:-}" ]; then
  python3 scripts/gb10/download_model.py --check "$AGENTSCHED_MODEL"
else
  python3 scripts/gb10/download_model.py data/models/Qwen3-8B-Q4_K_M.gguf
fi

echo "== 5/5 checks"
"$PY" -m pytest -q tests
[ -f data/tracelab/steps.parquet ] || echo "MISSING data/tracelab/steps.parquet (it ships with the repo; did the clone finish?)"
echo SETUP_DONE
