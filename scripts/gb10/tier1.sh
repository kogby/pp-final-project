#!/bin/bash
# Priority 1 of GB10_HANDOFF.md: tool-time cap x oversubscription, one run after another.
#   setsid nohup scripts/gb10/tier1.sh > logs/tier1.log 2>&1 < /dev/null &
source "$(dirname "$0")/env.sh"
cd "$REPO" && mkdir -p logs
for cap in 30 120 600; do
  scripts/gb10/run_e3.sh "e3-tool$cap" --ctx 32768 --slots 2 --n 2 3 4 6 --max-tool-s "$cap" \
    --human-cap 120 --gap-cap 120 $COMMON > "logs/e3-tool$cap.log" 2>&1
done
echo TIER1_DONE
