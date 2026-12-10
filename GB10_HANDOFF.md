# GB10 handoff: foreground/background runs (v2)

## Latest: rerun only the real-tool profiles (~25 min)

`fg2.sh` step 3 had two bugs in `interference.py`: `build` was never cleaned (a no-op after
the first run) and `grep` ran once for 0.06 s (no decode samples). Both are fixed, so:

```bash
git pull && source scripts/gb10/env.sh
rm -rf results/interference/NVIDIA-GB10-real
(setsid nohup "$PY" experiments/interference.py --tools grep compile build test --batch 1 4 \
   --rounds 3 --tag real > logs/real2.log 2>&1 < /dev/null &)
# then: git add results/interference/NVIDIA-GB10-real && git commit -m "GB10 real-tool profiles, fixed" && git push
```

## Stop the old run, keep its first half

The `fg-*` policies in `fg.sh` held background CPU tools for as long as the foreground was
busy, which is nearly all the time, so background agents starved (0 heavy tools finished,
on the M4 too). Steps 1–2 of `fg.sh` (tool_vs_llm, real tools, chunk overhead,
power_check) are unaffected and worth keeping; its foreground rounds are not.

```bash
pkill -f scripts/gb10/fg.sh; pkill -f experiments/foreground.py; pkill -f llama-server
git add results/tool_vs_llm results/chunk_overhead results/power_check
git commit -m "GB10 tool-vs-LLM, chunk overhead and power runs" && git pull --rebase && git push
```

(Don't commit `results/foreground/NVIDIA-GB10-fg-*`; delete them.)

## Run v2 (about 3–3.5 h, no root)

```bash
git pull
source scripts/gb10/env.sh
(setsid nohup scripts/gb10/fg2.sh > logs/fg2.log 2>&1 < /dev/null &)
tail -f logs/fg2.log                        # ends with FG2_DONE; failed steps print FAILED
```

Make sure nobody else is using the GPU (`nvidia-smi`). Afterwards:

```bash
$PY experiments/frontier.py NVIDIA-GB10 fg2
git add results/foreground results/interference && git commit -m "GB10 foreground v2 and thread-cap runs" && git push
```

## What changed

- **`compile` uses g++ where clang++ is missing** (`$CXX` overrides), so step 3 runs on the GB10.

- **No background tool holding.** All `fg-*` variants only limit background *GPU* work
  while the foreground runs a heavy tool; background CPU tools always run.
  `fg-lane-hold` is gone; `fg-lane` is LLM priority only.
- **Same requests as the M4.** Requests are picked with the M4 LLM rates on every machine
  (before, the GB10 picked different ones).
- **Total work.** `summary.csv` now also has `total_work_per_s` (foreground + background)
  and `bg_heavy_tools_done`, and `frontier.py` reports total work vs naive.

## What it runs

| step | script | time | question |
|---|---|---|---|
| 1 | `experiments/foreground.py --bg 3`, 3 rounds, `--seed` 0/1/2 | ~2 h | Latency/throughput trade-off, same settings and requests as the M4; each round a different request sample |
| 2 | `experiments/interference.py --tools stream stream-4 stream-2 stream-1 --tag threadcap` | ~25 min | Running the bandwidth kernel on fewer threads (same work) next to decode: does limiting its share raise combined progress? |
| 3 | `experiments/interference.py --tools grep compile build test --tag real` | ~25 min | Real-tool profiles in both directions: how much each tool is slowed and how much it slows decode |

Policies in step 1 (rotated order each round):

| policy | background LLM work while the foreground runs a heavy tool |
|---|---|
| `naive` | no limits, and no LLM priority |
| `fg-lane` | unlimited (the foreground only gets LLM priority) |
| `fg-busy-50`, `fg-busy-25` | GPU busy at most 50% / 25% of the time |
| `fg-gang-50` | as `fg-busy-50`, but background chunks run as one batch |
| `fg-lane-protect` | none |
