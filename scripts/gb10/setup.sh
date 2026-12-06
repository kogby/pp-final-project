#!/bin/bash
# One-time setup on a GB10 (DGX Spark, Ubuntu, CUDA at /usr/local/cuda). No sudo needed.
#   bash scripts/gb10/setup.sh
# Safe to rerun: finished steps are skipped. The model download is the slow part
# (5 GB; 25-60 min on a slow link) and resumes if interrupted.
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
cd "$REPO"
LLAMA=data/llama.cpp-cuda
LLAMA_TAG=b12110      # commit cd959bae9, the build used on the Macs

echo "== 1/5 llama.cpp with CUDA ($LLAMA_TAG)"
if [ ! -x "$LLAMA/build/bin/llama-server" ]; then
  [ -d "$LLAMA" ] || git clone --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$LLAMA"
  # The web UI is off: the prebuilt UI download does not match this commit and breaks the build.
  cmake -S "$LLAMA" -B "$LLAMA/build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121 \
    -DCMAKE_CUDA_COMPILER="${CUDACXX:-/usr/local/cuda/bin/nvcc}" -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF -DCMAKE_BUILD_TYPE=Release
  cmake --build "$LLAMA/build" -j "$(nproc)" --target llama-server
fi
"$LLAMA/build/bin/llama-server" --version 2>&1 | head -1

echo "== 2/5 Python environment"
if command -v uv > /dev/null; then
  uv sync --extra dev
elif [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv && .venv/bin/pip install -q -e ".[dev]"
fi

echo "== 3/5 tool workspace and kernels"
.venv/bin/python -m agentsched.toolsuite setup

echo "== 4/5 model"
python3 scripts/gb10/download_model.py data/models/Qwen3-8B-Q4_K_M.gguf

echo "== 5/5 checks"
.venv/bin/python -m pytest -q tests
if [ -f data/tracelab/steps.parquet ]; then
  echo "trace: data/tracelab/steps.parquet found"
else
  echo "MISSING data/tracelab/steps.parquet: get it from Kogby (it is not in the public repo)"
fi
echo SETUP_DONE
