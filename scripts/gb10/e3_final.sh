#!/bin/bash
# E3 follow-ups for the final report, one run after another:
#  1. e3-ref-s0: a no-capacity-limit reference with the e3-tool120 settings and requests
#     (seed 0, max N 6) but S=6, so N=4 and N=6 keep every agent resident;
#  2. e3-rep-s1/s2: the headline cells (S=2, N=4/6, resident/drop/tool) on other request
#     samples, since each E3 cell ran once;
#  3. e3-ref-s1/s2: the S=6 reference for those samples.
#   setsid nohup scripts/gb10/e3_final.sh > logs/e3_final.log 2>&1 < /dev/null &
source "$(dirname "$0")/env.sh"
cd "$REPO" && mkdir -p logs
E3="--ctx 32768 --max-tool-s 120 --human-cap 120 --gap-cap 120 --policies naive --tau 2 --reqs 2 --n 4 6"
scripts/gb10/run_e3.sh e3-ref-s0 $E3 --seed 0 --slots 6 --offload resident > logs/e3-ref-s0.log 2>&1
for s in 1 2; do
  scripts/gb10/run_e3.sh "e3-rep-s$s" $E3 --seed "$s" --slots 2 --offload resident drop tool \
    > "logs/e3-rep-s$s.log" 2>&1
done
for s in 1 2; do
  scripts/gb10/run_e3.sh "e3-ref-s$s" $E3 --seed "$s" --slots 6 --offload resident --no-ideal \
    > "logs/e3-ref-s$s.log" 2>&1
done
echo E3_FINAL_DONE
