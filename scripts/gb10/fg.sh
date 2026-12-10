#!/bin/bash
# Foreground/background study on the GB10 (mirrors the M4 runs). About 2 h.
#   source scripts/gb10/env.sh && (setsid nohup scripts/gb10/fg.sh > logs/fg.log 2>&1 < /dev/null &)
# Results: results/{tool_vs_llm,power_check,foreground}/NVIDIA-GB10*/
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
# 3. Latency/throughput frontier, 3 paired rounds with rotated order (~15 min each)
P=(naive fg-lane-hold fg-protect-prefill fg-busy-50 fg-busy-25 fg-lane-protect)
FG="--fg-reqs 2 --ctx 4096 --max-out 192 --max-tool-s 30 --gap-cap 10"
for r in 0 1 2; do
  snap "fg round $r"
  order=("${P[@]:$r}" "${P[@]:0:$r}")
  "$PY" experiments/foreground.py --bg 3 $FG --policies "${order[@]}" --tag "fg-r$r" \
    || echo "FAILED fg-r$r"
done
# 4. More background agents, one round (~25 min)
snap "fg bg7"
"$PY" experiments/foreground.py --bg 7 $FG --policies "${P[@]}" --tag fg-bg7 || echo "FAILED fg-bg7"
snap done
echo FG_DONE
