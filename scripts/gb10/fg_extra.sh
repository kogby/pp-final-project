#!/bin/bash
# Steps added to fg.sh after its first GB10 run: real tools and chunk overhead. About 25 min.
#   source scripts/gb10/env.sh && (setsid nohup scripts/gb10/fg_extra.sh > logs/fg_extra.log 2>&1 < /dev/null &)
# Results: results/tool_vs_llm/NVIDIA-GB10-real/, results/chunk_overhead/NVIDIA-GB10/
set -u
source "$(dirname "$0")/env.sh"
cd "$REPO" && mkdir -p logs
if ss -ltn | grep -q ":$AGENTSCHED_PORT "; then
  echo "port $AGENTSCHED_PORT is busy: another run is going; aborting"; exit 1
fi
"$PY" -m agentsched.toolsuite setup || echo "FAILED toolsuite setup"
"$PY" experiments/tool_vs_llm.py --threads 4 --tools grep compile build test --tag real \
  || echo "FAILED tool_vs_llm real"
"$PY" experiments/chunk_overhead.py || echo "FAILED chunk_overhead"
echo EXTRA_DONE
