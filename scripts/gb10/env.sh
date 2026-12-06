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

# Shared E3 settings. Runs you compare must use the same max --n, --reqs and --seed,
# because those pick the replayed requests.
COMMON="--policies naive --offload resident drop lru tool oracle --tau 2 --reqs 2 --seed 0"

# launch TAG [scaling.py args...]: start one E3 run in the background (survives ssh drops).
launch() {
  mkdir -p "$REPO/logs"
  (cd "$REPO" && setsid nohup scripts/gb10/run_e3.sh "$@" > "logs/$1.log" 2>&1 < /dev/null &)
  echo "started $1  ->  tail -f $REPO/logs/$1.log"
}
