#!/bin/bash
# One E3 (offload) sweep with machine-load snapshots before and after.
# Usually started through `launch` (see env.sh):
#   source scripts/gb10/env.sh && launch TAG [scaling.py args...]
# Results: results/scaling/NVIDIA-GB10-TAG/
set -u
TAG=$1; shift
source "$(dirname "$0")/env.sh"
cd "$REPO"
if ss -ltn | grep -q ":$AGENTSCHED_PORT "; then
  echo "port $AGENTSCHED_PORT is busy: another run (maybe someone else's) is going; aborting"
  exit 1
fi
snap() {
  echo "== $1 $(date)"; uptime
  ps -eo user,pcpu,pmem,comm --sort=-pcpu | head -6
  nvidia-smi --query-compute-apps=pid,process_name --format=csv,noheader
  free -g | head -2
}
snap before
.venv/bin/python experiments/scaling.py --tag "$TAG" "$@" || echo "E3_FAILED $TAG"
snap after
echo "leftover slot files: $(ls data/slots 2>/dev/null | wc -l)"
echo "DONE $TAG"
