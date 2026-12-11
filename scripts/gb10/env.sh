# Environment for running experiments on a GB10 (DGX Spark). Source it from bash:
#   source scripts/gb10/env.sh
# By default everything lives inside the repo: llama.cpp in data/llama.cpp-cuda, the model
# in data/models (the default AGENTSCHED_MODEL path), Python in .venv, logs in logs/.

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
# Already have these on the box? Point at them instead of building/downloading:
#   LLAMA_BIN=dir with llama-server, AGENTSCHED_MODEL=path to the .gguf, PY=python with the deps
export PATH="${LLAMA_BIN:-$REPO/data/llama.cpp-cuda/build/bin}:$PATH"
export PY=${PY:-$REPO/.venv/bin/python}
export AGENTSCHED_PORT=${AGENTSCHED_PORT:-8199}       # 8080 is often taken on shared boxes
export MPLCONFIGDIR=${MPLCONFIGDIR:-$REPO/data/.mpl}
