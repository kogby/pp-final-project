# GB10 run notes (Dec 10): fg.sh v1, and what to know before v2

Reply to `GB10_HANDOFF.md`. Times are Taiwan time (UTC+8).

## Status

- `fg.sh` v1 ran to completion, 14:05–16:58 (2 h 53 min, no step failed). v2 was pushed at 16:48,
  while the v1 run was still going, so the v1 foreground rounds ran with the old policies.
- **Committed:** `results/tool_vs_llm/NVIDIA-GB10{,-real}`, `results/chunk_overhead/NVIDIA-GB10`,
  `results/power_check/NVIDIA-GB10`, and also the v1 foreground rounds
  (`results/foreground/NVIDIA-GB10-fg-{r0,r1,r2,bg7}`, `NVIDIA-GB10-frontier`). They use the old
  policies, so they are a record of the starvation, not frontier data; v2 writes to `fg2-*`, so
  nothing collides.
- **`fg2.sh` (v2) not started yet.**

## Deviation: no clang++ on the GB10

The box has gcc/g++ only, and we have no sudo. The `compile` tool (clang++) fails `calibrate`,
which aborts the whole step, so step 1b ran `--tools grep build test`. `NVIDIA-GB10-real`
has no `compile` row.

`fg2.sh` step 3 (`interference.py --tools grep compile build test`) will fail the same way
(`profile` cannot start clang++). Unless you say otherwise, I'll run it without `compile`.
Another option: let `compile` use `$CXX` or fall back to g++, the way `toolsuite.setup` already
picks `cc`. That gives a GB10 compile number, but from a different compiler than the M4's.

## Timing

Foreground rounds took 34–38 min each (bg 3), not ~15. The bg 7 round took 42 min. So `fg2.sh`
(3 rounds + 2 × 25 min) will probably take 3–3.5 h.

## GB10 results, steps 1–2 (committed)

Tool slowdown while one client keeps the server busy (median of 3; solo runs ~4 s):

| tool | GB10 decode | GB10 prefill | M4 decode | M4 prefill |
|---|---|---|---|---|
| spin | 0.98x | 0.93x | 2.33x | 2.01x |
| pandas-small | 3.01x | 1.32x | 2.48x | 1.92x |
| stream | 2.20x | 1.52x | 2.94x | 2.52x |
| rg (`grep`) | 1.63x | 1.14x | 1.37x | 1.24x |
| cmake build (20 s solo) | 1.49x | 1.11x | 3.23x | 2.63x |
| pytest (14 s solo) | 1.20x | 1.04x | 2.24x | 1.71x |

All with 4 server threads.

With 1 server thread the synthetic numbers are about the same (decode: pandas-small 2.92x, stream
2.31x, spin 0.98x), so server CPU threads are not the cause here either.

- **Power check:** CPU clocks stay at 3.9 GHz max / 3.35 GHz mean in every phase while GPU power goes
  11 → 39 W (decode) → 79 W (prefill). Spin takes 2.00 s alone and 1.91–1.92 s under GPU load.
  Temperature peaks at 79 °C under prefill+spin. So the GB10 has none of the M4's power-budget effect.
- **Bandwidth instead:** spin (compute only) is untouched. Decode (bandwidth-bound) hurts
  the memory-heavy tools most (pandas-small 3.0x), and prefill hurts everything much less than
  on the M4. The real programs are hit less than on the M4, except rg.
- **Chunk overhead** (throughput vs unchunked): 32-token chunks 0.997 (1 stream) / 0.976
  (3 streams); 8-token chunks 0.978 / 0.903. That is a bit more than the M4's 2–7% for 8-token
  chunks, so background-work numbers could be understated by up to ~10% at 3 streams.

## v1 foreground rounds on the GB10 (old policies)

They confirm the starvation on a second machine. Background heavy tools completed:

| policy | bg 3, 3 rounds | bg 7, 1 round |
|---|---|---|
| naive | 87 | 67 |
| fg-lane-hold, fg-busy-50/25, fg-protect-prefill, fg-lane-protect | 0 | 0 (1 for lane-hold) |

The starvation was faster than on the M4. LLM steps are short on the GB10, so under fg-lane-hold
the background agents logged their last event at about 19% of the run (median over rounds). The foreground
was in an LLM step or a heavy tool almost 100% of the time, so the hold never lifted.

Naive foreground slowdown: **2.15x with bg 3** (1.96 / 2.15 / 2.28) and **3.57x with bg 7**. These
used the GB10-picked requests (fg `[27564, 31211]`, vs `[22894, 27690]` on the M4), so they are not
comparable to the M4. v2 should reproduce the naive number on the shared requests.

## The M4 runs: how far the starvation reaches

Background heavy tools completed, over all `Apple-M4-*-r*` bg-3 logs:

| policy | runs | bg heavy tools done |
|---|---|---|
| naive | 16 | 96 (6 per run) |
| fg-lane, fg-prio (Dec 8 variants) | 4 each | 8 each |
| every other fg-* policy (lane-hold, busy, duty, gang, protect-prefill, protect-k1, lane-protect) | 59 | **0** |

Every fg-* row of the ROADMAP Phase 7 table rests on these runs, and ROADMAP still shows them. "bg work vs naive" there is LLM tokens plus `sleep` tools done before
each background agent hit its first heavy tool. The foreground slowdowns are probably flattered
too, since frozen background CPU tools no longer competed with the foreground's tools. I assume
they get replaced by the v2 M4 rounds.

`fg-lane-protect` reached 0 without any tool hold: it blocks all background LLM work during
foreground heavy tools, and the foreground is busy 84–100% of the time. That is expected for the
endpoint of the curve, but in v2 it will still sit near zero background work.

## Sample size

Round-to-round noise is small (M4 fg slowdown within about ±3% across rounds). But every run uses
`--seed 0`, so every number comes from the same 2 foreground requests and the same background set.
For the report, one or two extra seeds (`--seed 1/2`, e.g. tags `fg2-s1`, `fg2-s2`) would help more
than more rounds of seed 0. I can add a seed-1 round on the GB10 after `fg2.sh` if you agree.
