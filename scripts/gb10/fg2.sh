#!/bin/bash
# Foreground/background study, fixed policies (no background tool holding; same requests
# as the M4). About 3 h.
#   source scripts/gb10/env.sh && (setsid nohup scripts/gb10/fg2.sh > logs/fg2.log 2>&1 < /dev/null &)
# Results: results/foreground/NVIDIA-GB10-fg2-r{0,1,2}/,
#          results/interference/NVIDIA-GB10-{threadcap,real}/
set -u
source "$(dirname "$0")/env.sh"
cd "$REPO" && mkdir -p logs
if ss -ltn | grep -q ":$AGENTSCHED_PORT "; then
  echo "port $AGENTSCHED_PORT is busy: another run is going; aborting"; exit 1
fi
snap() { echo "== $1 $(date)"; uptime; ps -eo user,pcpu,comm --sort=-pcpu | head -4; }

# 1. Latency/throughput frontier, 3 paired rounds with rotated order (~40 min each).
#    Each round replays a different request sample (--seed = round); every policy is
#    compared with naive and alone on the same sample, so rounds stay comparable.
P=(naive fg-lane fg-busy-50 fg-busy-25 fg-gang-50 fg-lane-protect)
FG="--fg-reqs 2 --ctx 4096 --max-out 192 --max-tool-s 30 --gap-cap 10"
for r in 0 1 2; do
  snap "fg2 round $r"
  order=("${P[@]:$r}" "${P[@]:0:$r}")
  "$PY" experiments/foreground.py --bg 3 $FG --policies "${order[@]}" --seed "$r" --tag "fg2-r$r" \
    || echo "FAILED fg2-r$r"
done
# 2. Running a bandwidth-heavy tool on fewer threads (same work) next to decode:
#    does limiting its share raise combined progress? (~25 min)
snap threadcap
"$PY" experiments/interference.py --tools stream stream-4 stream-2 stream-1 --batch 1 4 \
  --rounds 3 --tag threadcap || echo "FAILED threadcap"
# 3. Real-tool profiles, both directions: tool slowdown and decode slowdown (~25 min).
#    Uses the workspace from `toolsuite setup` (fg.sh step 1b).
snap real
"$PY" -m agentsched.toolsuite setup || echo "FAILED toolsuite setup"
"$PY" experiments/interference.py --tools grep compile build test --batch 1 4 \
  --rounds 3 --tag real || echo "FAILED real profiles"
snap done
echo FG2_DONE
