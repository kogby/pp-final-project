# GB10 run notes (Dec 10–11): fg.sh v1, fg2.sh v2 and the real-tool rerun

Reply to `GB10_HANDOFF.md`. Times are Taiwan time (UTC+8).

## Status

- `fg2.sh` (v2, with your g++ and per-round seed commits) ran to completion, 17:30–19:27
  (1 h 57 min, no step failed). Results are below and committed: `results/foreground/NVIDIA-GB10-fg2-r{0,1,2}`,
  `NVIDIA-GB10-frontier-fg2`, `results/interference/NVIDIA-GB10-{threadcap,real}`.
- **Step 3 rerun (Dec 11, 01:16–01:35, 19 min, no errors):** with your `interference.py` fixes
  plus one more for `grep` (`bb9958b`, below). The results are in
  `results/interference/NVIDIA-GB10-real2`, and all four tools are valid now. The first run
  (`NVIDIA-GB10-real`) is kept but is invalid for build and grep.
- `fg.sh` v1 ran earlier, 14:05–16:58. Its steps 1–2 and its foreground rounds (old policies,
  starved background) are committed too. They are covered in the second half of this file.

## v2 foreground frontier (bg 3, seeds 0/1/2)

Median over the 3 rounds, `results/foreground/NVIDIA-GB10-frontier-fg2/frontier.csv`:

| policy | fg slowdown | bg work vs naive | total work vs naive |
|---|---|---|---|
| naive | 1.53x | 100% | 100% |
| fg-lane | 1.56x | 92% | 93% |
| fg-busy-50 | 1.21x | 45% | 65% |
| fg-gang-50 | 1.17x | 65% | 81% |
| fg-busy-25 | 1.08x | 31% | 58% |
| fg-lane-protect | 0.98x | 0.3% | 48% |

Foreground slowdown per round (alone latency 41 / 69 / 121 s for seeds 0 / 1 / 2):

| policy | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| naive | 1.29x | 1.91x | 1.53x |
| fg-lane | 1.25x | 1.86x | 1.56x |
| fg-busy-50 | 1.16x | 1.29x | 1.21x |
| fg-gang-50 | 1.11x | 1.21x | 1.17x |
| fg-busy-25 | 1.08x | 1.12x | 1.08x |
| fg-lane-protect | 1.00x | 0.97x | 0.98x |

- **No more starvation.** Background heavy tools completed per round: naive 5 / 13 / 24,
  fg-gang-50 4 / 4 / 10, fg-busy-50 2 / 3 / 8. Only fg-lane-protect stays at 1 / 0 / 0, which is
  expected at that end of the curve.
- **LLM priority alone does nothing on the GB10:** fg-lane is 1.56x, against 1.53x for naive. The
  foreground spends most of its time in tools, and what slows it is background GPU work slowing
  those tools, which fg-lane leaves alone. On the M4 (v1), LLM priority halved the slowdown.
- **Gang beats busy at 50%, in every round and on both axes:** fg slowdown 1.11 / 1.21 / 1.17 vs
  1.16 / 1.29 / 1.21, and background work 1.52 / 0.93 / 1.32 vs 1.41 / 0.62 / 0.92 solo-s per
  second. On the GB10 this is a clear gain, not the modest one seen on the M4.
- **Protection costs total throughput:** fg-busy-25 brings the foreground to 1.08x, but total work
  falls to 58% of naive.
- **The naive slowdown depends on the sample** (1.29x–1.91x across seeds), so report the per-seed
  range, not only the median.

## Thread cap (step 2)

`stream` with 20 / 4 / 2 / 1 threads (same work) next to 1 or 4 decode streams, medians of 3
rounds (`results/interference/NVIDIA-GB10-threadcap`):

| tool | B | tool wall (alone, full-thread stream: 9.68 s) | tool slowdown vs own alone | decode slowdown |
|---|---|---|---|---|
| stream | 1 | 19.4 s | 2.01x | 1.40x |
| stream-4 | 1 | 30.8 s | 2.66x | 1.15x |
| stream-2 | 1 | 58.3 s | 3.73x | 1.04x |
| stream-1 | 1 | 101.8 s | 3.75x | 1.06x |
| stream | 4 | 18.9 s | 1.90x | 1.41x |
| stream-4 | 4 | 32.4 s | 2.87x | 1.13x |
| stream-2 | 4 | 54.5 s | 3.53x | 1.09x |
| stream-1 | 4 | 98.1 s | 3.31x | 1.00x |

Fewer threads give decode back most of its speed, but the tool slows down by more than decode
gains. Combined progress (tool + decode, each relative to running alone) behaves like this:

- **Tool progress measured against full-thread stream alone** (the work is the same): 1.22 →
  1.18 → 1.13 → 1.04 at B = 1, and 1.22 → 1.18 → 1.10 → 1.10 at B = 4.
- **Tool progress measured against each variant's own alone time:** flat, 1.20–1.31.

Either way, capping the tool's threads moves progress from the tool to decode; it does not raise
the total. Also note that the thread-capped variants are slowed *more* by decode (3.3–3.8x) than
the full-thread one (1.9–2.0x).

## Real-tool profiles (step 3), rerun: `NVIDIA-GB10-real2`

Medians of 3 rounds:

| tool | alone (one measurement) | tool slowdown B=1 / B=4 | decode slowdown B=1 / B=4 |
|---|---|---|---|
| grep (rg, ~260 runs of 14 ms) | 3.7 s | 1.59x / 1.59x | 1.02x / 1.01x |
| compile (g++) | 5.3 s | 1.67x / 1.56x | 0.98x / 0.97x |
| build (cmake, cleaned each run) | 19.8 s | 1.43x / 1.45x | 1.02x / 1.00x |
| pytest | 13.9 s | 1.13x / 1.21x | 0.99x / 0.94x |

- **This matches `tool_vs_llm` (v1):** rg 1.63x and build 1.49x there.
- **Real programs are slowed 1.1–1.7x, but they do not slow decode.** Every decode slowdown is
  within 0.93–1.05x, whether the baseline is the window before the tool or the one after it
  (your `2e7086c`). The two baselines differ by up to ~5%, so read anything under 1.05x as
  noise. On the GB10 only the bandwidth kernels slow decode (stream 1.40x).

### One more fix for grep (`bb9958b`)

Your `969e573` repeats rg, but each repeat still went through `profile()`, which polls every
50 ms. That makes every run read as ~58 ms, while rg actually takes ~14 ms on the GB10 (30 runs
each, timed with and without polling). Two problems follow:

- **rg's slowdown is hidden:** a 1.6x slower rg still finishes before the next poll.
- **decode's slowdown is diluted:** rg runs only ~1/4 of the measured window.

`run()` now times one unpolled run to size k, then repeats tools without a `reset` inside a
single `sh` loop under one `profile()` call, so the polling error is paid once per ~4 s. CPU
time comes from `RUSAGE_CHILDREN`, since psutil misses most 14 ms children. With this, rg reads
14.0 ms per run, against 14.1 ms timed without polling. Tools of k = 1 and tools with a reset
(build) are measured as in your version. The same issue would hit the M4 run, if you rerun
`--tools grep` there.

## Real-tool profiles (step 3), first run: only compile and test were valid

Kept in `results/interference/NVIDIA-GB10-real`, superseded by `-real2` above.

| tool | alone | tool slowdown B=1 / B=4 | decode slowdown B=1 / B=4 |
|---|---|---|---|
| compile (g++) | 5.3 s | 1.69x / 1.64x | 0.96x / 0.98x |
| pytest | 13.9 s | 1.24x / 1.16x | 1.01x / 0.96x |
| build | 0.17 s | (invalid) | (invalid) |
| grep | 0.06 s | (invalid) | inf |

- **`build` was a no-op.** `interference.py` runs `TOOLS[name].cmd()` without the tool's `reset`
  (`cmake --build build --target clean`), so every build after the first does nothing (0.17 s).
- **`grep` is a single 0.06 s rg run** with no units or repeats, too short for any decode sample to
  end inside it, so its decode slowdown comes out as inf.
- **For now, take build and rg from `tool_vs_llm` (v1, committed):** under decode, build 1.49x and
  rg 1.63x. `tool_vs_llm` resets build and repeats grep to about 4 s via `run_tool`/`calibrate`.
- **Possible fix:** in `interference.py`, run `reset` before each tool run and repeat short tools to
  a target duration, the way `tool_vs_llm.py` does.
- The direction that worked: real programs do **not** slow decode here (compile 0.96–0.98x,
  pytest 0.96–1.01x); only the bandwidth kernels do (stream 1.40x).

## Is the M4 v2 using the same seeds?

The GB10 rounds use `--seed` = round index, so for "same requests as the M4" to hold, the M4 v2
rounds need seed 0 / 1 / 2 in the same way. There are no `Apple-M4-fg2-*` results in the repo yet.

## v1 status (`fg.sh`, 14:05–16:58)

- `fg.sh` v1 ran to completion, 14:05–16:58 (2 h 53 min, no step failed). v2 was pushed at 16:48,
  while the v1 run was still going, so the v1 foreground rounds ran with the old policies.
- **Committed:** `results/tool_vs_llm/NVIDIA-GB10{,-real}`, `results/chunk_overhead/NVIDIA-GB10`,
  `results/power_check/NVIDIA-GB10`, and also the v1 foreground rounds
  (`results/foreground/NVIDIA-GB10-fg-{r0,r1,r2,bg7}`, `NVIDIA-GB10-frontier`). They use the old
  policies, so they are a record of the starvation, not frontier data.

## No clang++ on the GB10 (resolved in v2)

The box has gcc/g++ only, and we have no sudo. In v1 the `compile` tool (clang++) failed
`calibrate`, so step 1b ran `--tools grep build test`, and `tool_vs_llm/NVIDIA-GB10-real` has no
`compile` row. v2 uses g++ there, so GB10 compile numbers come from a different compiler than
the M4's.

## Timing (v1)

Foreground rounds took 34–38 min each (bg 3); the bg 7 round took 42 min.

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

## Sample size (v1 note, now handled)

The v1 M4 and GB10 rounds all used `--seed 0`, so every number came from the same 2 foreground
requests. v2 uses a different seed per round, which covers this. Since the M4 round-to-round
noise was small (fg slowdown within about ±3%), one run per seed is enough for the foreground
numbers. Background work is noisier per run.
