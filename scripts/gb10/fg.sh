#!/bin/bash
# How background LLM work slows CPU tools on the GB10 (mirrors the M4 checks). About 35 min.
# The foreground rounds moved to fg2.sh.
#   source scripts/gb10/env.sh && (setsid nohup scripts/gb10/fg.sh > logs/fg.log 2>&1 < /dev/null &)
# Results: results/{tool_vs_llm,chunk_overhead,power_check}/NVIDIA-GB10*/
set -u
source "$(dirname "$0")/env.sh"
cd "$REPO" && mkdir -p logs
if ss -ltn | grep -q ":$AGENTSCHED_PORT "; then
  echo "port $AGENTSCHED_PORT is busy: another run is going; aborting"; exit 1
fi
snap() { echo "== $1 $(date)"; uptime; ps -eo user,pcpu,comm --sort=-pcpu | head -4; }

# 1. Does background LLM work slow CPU tools here? (~10 min)
snap tool_vs_llm
"$PY" experiments/tool_vs_llm.py || echo "FAILED tool_vs_llm"
# 1b. Same for real programs: rg, clang++, cmake build, pytest (~20 min)
"$PY" -m agentsched.toolsuite setup || echo "FAILED toolsuite setup"
"$PY" experiments/tool_vs_llm.py --threads 4 --tools grep compile build test --tag real \
  || echo "FAILED tool_vs_llm real"
# 1c. Cost of decoding in 8/32-token chunks vs one request (~3 min)
"$PY" experiments/chunk_overhead.py || echo "FAILED chunk_overhead"
# 2. Do CPU clocks drop when the GPU is busy? (~2 min)
snap power_check
"$PY" experiments/power_check.py || echo "FAILED power_check"
snap done
echo FG_DONE
