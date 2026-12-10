# Roadmap

Status as of Nov 20. Milestone report due **Nov 23**, final report **Dec 10**, poster **Dec 11**.
Check items off as they land; each item names the script that produces its result.

## Phase 1 — Workload model (Nov 9–20)

- [x] Load TraceLab v0.0.1 into a per-step table (`agentsched/traces.py`)
- [x] Request shape, tool categories, latency tail (`experiments/workload.py`)
- [x] Single-agent headroom vs idle cap, cloud LLM times
- [x] Headroom with local LLM times: M4 and GB10 rows in `results/workload/headroom.csv`.
      GB10 (Dec 9): tool share 33–44%, one-step bound 1.08x, unlimited 1.22–1.24x. A faster
      LLM raises the tool share, but overlap within one agent still has a low ceiling
- [ ] Reconcile tool share with the proposal table (32% there vs ~50% here; definition differs)

Findings so far (30 min idle cap): 41.5k requests, 8.6 steps and 10.4 tool calls per
request, 38% call no tool. 3.1% of calls exceed 60 s and hold 84% of tool time.
One-step headroom bound 1.06x, unlimited 1.20x. Median end-of-request context is
147k tokens, well beyond what a local 8B model holds, so replay must rescale context.

## Phase 2 — LLM rates (Nov 20–22)

- [x] `llama-bench` prefill/decode rate vs context and batch size (`experiments/llm_rates.py`) — M4
- [x] Fit `LocalLLM` per (model, ctx) → `results/llm_rates/rates.csv`; headroom rows added
- [x] Batched decode step time vs N × context (`llama-batched-bench`) — M4, N ≤ 4
- [x] GB10 (Dec 9): decode 46 -> 24 tok/s and prefill 3,662 -> 1,637 tok/s from 0 -> 32k
      context. Batching 16 sequences gives 9.2x aggregate decode at 1k context (410 tok/s)
      but only 4.1x at 8k and 2.8x at 16k, because each step reads every sequence's KV
- [ ] Repeat on M5 Pro (`uv run experiments/llm_rates.py`)

M4 findings (Qwen3-8B Q4_K_M): decode 19.1 → 11.2 tok/s and prefill 195 → 76 tok/s from 0 → 16k
context. Batching 4 agents only doubles aggregate decode (18 → 36.5 tok/s at 1k ctx; 11.1 → 21.9
at 8k). With local LLM times the single-agent bound is 1.05–1.07x one-step, 1.11–1.17x unlimited.

## Phase 3 — Tool data cards (Nov 21–26)

- [x] Tool suite (`agentsched/toolsuite.py`): `rg`, `clang` build, `pytest`, `pandas`, and
      synthetic tools (sleep, CPU loop, bandwidth kernel)
- [x] Profiler (`agentsched/profile.py`): CPU %, RSS, wall time, sampled during a run
- [x] Interference matrix: tool slowdown under decode, decode slowdown under tool
      (`experiments/interference.py`; measurements paired in time to cancel drift)
- [x] Rerun on a machine with active cooling: GB10, Dec 4 (1 round) and Dec 6 (3 rounds,
      `--rounds 3 --pin spin=17`; `results/interference/NVIDIA-GB10/`)

M4 data cards (preliminary): interference is two-way and asymmetric. `stream` (bandwidth hog)
slows decode 2.1–2.3x; `pandas` (random access, 1 core) slows 2.6–2.9x
under decode (2x even at 0.85 GB, so not just capacity) while slowing decode only ~1.2x.
`spin` (pure CPU) and `sleep` do not interact. A scheduler must treat these differently.
These M4 cards ran `stream` and `spin` for a fixed 5 s, so their own slowdown reads 1.0x
by construction; since Dec 2 they do fixed work and the cards must be rerun.

GB10 data cards (Dec 6; 3 rounds, median with [min–max]; fixed-work stand-ins; Qwen3-8B
Q4_K_M on CUDA; B = 1, 4, 8 decoding; `spin` pinned to big core cpu17). `stream` (15 cores,
128 GB/s alone) slows decode 1.45–1.56x [1.31–1.69] and is itself slowed 1.79–2.00x
[1.73–2.22]. `pandas` and `pandas-small` are slowed 1.86–2.26x [1.70–2.64] while decode stays
within 5%. `spin` stays near 1.0x except a reproducible 1.10x at B=4 (unexplained; not core
type, since all big cores run it at the same speed). Noise: the `sleep` control moves decode
0.98–1.05x, with a ~2% upward bias at B=1, and the B=8 decode baseline swings about ±10%
between cells, so at B=8 only `stream` clears the noise. `stream`'s own slowdown falls with B
(2.00 -> 1.92 -> 1.79x), consistent with decode reading the weights about 41 times/s at B=1
(~200 GB/s) but about 22 times/s at B=8; the `pandas` trend with B flips between rounds.
The Dec 4 single round is kept as `cards_dec4_single.csv`.
- [x] Map trace calls to suite tools (`TOOLMIX` in `agentsched/replay.py`); work-matched:
      a call of recorded duration D runs the k units of fixed work whose calibrated alone
      time s0 + k*u is closest to D (`toolsuite.Cost`); calls under s0 + u/2 become sleeps
- [x] Fixed-work stand-ins with fine units (Dec 2): `spin` 10 ms, `stream` 3.3 ms,
      `pandas-small` 0.33 s per unit on M5 Pro, all units in one process. Before, every
      call ran at least one 5 s (spin, stream) or 2.6 s (pandas) run, so a 0.08 s trace call
      replayed as 5 s, and spin/stream never stretched under contention
- [x] Real-program tools (`grep`, `compile`, `build`, `test`; `toolsuite setup` clones llama.cpp
      and more-itertools into `data/workspace/`): M4 slowdowns under LLM load in Phase 7

Bandwidth note (M4, 120 GB/s peak): one CPU thread running a STREAM triad reaches 78 GB/s,
ten threads 91 GB/s. A single CPU tool can take most of the bandwidth decode needs.

## Phase 4 — Replay runtime (Nov 22–27)

- [x] `agentsched/replay.py`: asyncio, N sessions, each step = `llama-server` request with
      the trace's new/output token counts (`ignore_eos`, `n_predict`), then the mapped tool
- [x] Event log per agent (step start/end, tool start/end) → timeline plot (`experiments/timeline.py`)
- [x] Correctness: decoded tokens per step identical alone vs in a group (checked every run,
      `tokens_match_solo` in summary.csv); smoke test passes at N=1,2 for Naive and Stagger
- [x] **Ideal**: one Solo pass gives each request's isolated time (`experiments/scaling.py`)

## Phase 5 — Scaling study (Nov 26–Dec 2)

- [x] GB10 (Dec 9): N = 1/2/4/8/12, 8k context, 24 requests, caps 120 s
      (`results/scaling/NVIDIA-GB10-nsweep/`, figure `scaling.png` from
      `experiments/scaling_plots.py`). Every run `tokens_match_solo`
- [ ] Same sweep on the M5 Pro (N = 1/2/4 at 8k)
- [x] Metric: throughput (requests / makespan) is set by the longest agent, so we pair each
      request with its own Solo time: slowdown = time with N agents / time alone

GB10 findings. **Decode bandwidth stops scaling, not KV capacity.** KV is 1.2 GB per agent
against 121 GB of memory. The median request slowdown under Naive is:

| N | 2 | 4 | 8 | 12 |
|---|---|---|---|---|
| median slowdown | 1.12x | 1.41x | 2.76x | 3.51x |

From N=1 to N=12, decode time per request grows 44 -> 139 s and prefill 8.6 -> 20 s,
while tool time stays at 40–55 s. This matches the rate sweep: at 8k context, batching 8
sequences gives only 3.3x aggregate decode, because every step reads every sequence's KV.
Tools are slowed too (stream 1.8–2.0x, pandas-small 1.1–1.9x, spin 1.0x), but they are a
small share of each request.

## Phase 6 — Tool-aware scheduler (Nov 30–Dec 5)

- [x] **Selective** (`replay.Selective`): Stagger that pauses decode only for tools whose data
      card slows decode (`stream` on GB10)
- [ ] Admission limit and core placement (the offload study's resident mode is an admission limit)
- [x] Compared against Naive, Stagger and Ideal on GB10 (same N sweep, Dec 9)

Targets:

- **Recover ≥50% of the Naive–Ideal p95 gap at N≥8: not met.** Selective recovers 0%.
- **Match Stagger p95 with ≥20% more throughput: partly met.** Selective beats Stagger on
  both measures but by less than 20%:

| N | Selective throughput vs Stagger | Selective p95 vs Stagger |
|---|---|---|
| 8 | +13% | −15% |
| 12 | +15% | −18% |

Why. Stagger pauses decode for every tool: it adds 37–49 s of waiting per request at
N = 8–12 and is worse than Naive from N=4 on. Selective waits only 3.5–4 s per request and
tracks Naive within 1–2%. The Naive–Ideal gap comes from agents sharing GPU decode
bandwidth (above). A policy that only changes when tools run cannot recover it. Ideal
assumes each agent decodes alone, which N agents on one GPU cannot reach. Capacity is the
real limit only when KV does not fit: Phase 7 shows that when it does not, moving idle
agents' KV gains 1.5–3x in p95.

## Phase 7 — KV offload when N agents share S slots (Dec 2–8)

- [x] `SlotPool` in `agentsched/replay.py`: modes resident (admission limit), drop
      (evict and re-prefill), lru (Hibana-style save/restore), tool (evict by tool category,
      shell after tau), oracle (knows tool durations, prefetches)
- [x] E1 `experiments/offload_bench.py`, M5 Pro and GB10. GB10 at 32k: re-prefill 14.1 s
      vs save 1.77 s + restore 0.38 s; a save or restore stalls every slot while it runs
- [x] E3 on GB10, Dec 7–8: 32k, S=2, N = 2/3/4/6, 12 requests, one scenario axis at a time
      (tool cap, human/gap cap, 8k context, tau), plus S=4 with N up to 12.
      Results are in `results/scaling/NVIDIA-GB10-e3-*/`, with every row in
      `GB10_E3_summary.csv`. Figures: `results/scaling/gb10_*_{makespan,p95}.png`
      (`experiments/e3_plots.py`). Run log: `results/scaling/GB10_RUNLOG.md`

GB10 E3 findings:

- **Offload pays once N/S reaches 2.** With S=2, p95 request time improves 1.5–2x at N=4
  and 1.7–2x at N=6. It reaches 3x when human waits are capped at 600 s.
- **Longer idle time gives a larger gain.** For tool mode at N=6:
  - tool cap 30 / 120 / 600 s gives 1.66 / 1.75 / 1.96x;
  - human cap 30 / 120 / 600 s gives 1.39 / 1.75 / 3.04x.
- **Makespan only moves at N/S = 3** (1.35–1.6x). Run alone, the six agents take 102–389 s,
  so the longest agent sets the makespan at N ≤ 4.
- **Moving KV beats recomputing it at long context with frequent evictions.**
  - At S=4, N=12, drop improves p95 by 1.14x and tool by 1.95x.
  - With the human cap at 30 s, drop gives no gain (0.98x).
  - At 8k context, drop matches offload.
- **The tool policy moves about 3x less data than LRU.** Its p95 is better where evictions
  are frequent (S=4, N=12: 1.95 vs 1.59x; human cap 30 s: 1.39 vs 1.24x), and it stays
  within a few percent of the oracle.
- **Tau of 1, 2 or 4 s makes no difference.**
- **Transfer stalls are small:** 4–84 s per run, under 10% of makespan.

How much to trust these: each cell ran once. The three tau runs act as repeats of tool mode
and agree within 1–5%, so differences under about 10% (for example tool vs lru vs oracle at
S=2) are not conclusive. Twelve requests per run make p95 close to the slowest request.

## Phase 7 — Where scheduling pays (Dec 8–)

The throughput story alone leaves a scheduler little to do, for two reasons:

1. **Workload.** Tool time is concentrated (`experiments/strata.py`): 58% of requests are
   tool-free chats with 11% of active time, while the balanced and tool-bound strata (21% of
   requests) hold 65% of active time, 96% of shell time and 92% of idle-KV time. The E3
   sampler (tools >= 1, <= 12 steps) keeps only 16% of shell time. Sample by stratum or by
   time (`scaling.py --where/--by-time/--synth`), and report every stratum with its weight.
2. **Hardware.** Co-running a tool and decode progresses at 1/s_tool + 1/s_decode. That is
   above 1 for every GB10 card (stream ~1.19, pandas ~1.45), so pausing either side loses
   throughput; the simulator agrees (stagger worse than naive in every stratum, worst for
   tool-bound mixes). Interference still costs as much as batching (naive 1.44x vs Ideal for
   balanced mixes at N = 8), but time-shifting cannot recover it.

Settings where a scheduler has real room:

- [x] **Foreground + background agents on a shared SoC** (M4, Dec 8–9). One interactive agent
      (agent 0, measured by latency vs alone) and 3 background agents that loop (measured by
      work done). Paired runs, order rotated per round (`experiments/foreground.py`; combined
      by `experiments/frontier.py` into `results/foreground/Apple-M4-frontier/`):

| policy | fg slowdown | bg work vs naive |
|---|---|---|
| naive | 3.86x | 100% |
| fg-lane-hold (LLM priority) | 1.84x | 88% |
| fg-duty-50 / 25 (start-window cap) | 1.68x / 1.60x | 76% / 62% |
| fg-busy-50 (measured busy cap) | 1.36x | 43% |
| fg-protect-prefill | 1.28x | 40% |
| fg-busy-25 | 1.23x | 21% |
| fg-lane-protect (block all) | 1.18x | 16% |

  - LLM priority alone halves the slowdown. The rest is background GPU work slowing the
    foreground's CPU tools (`experiments/tool_vs_llm.py`: 2.3–2.5x under continuous decode,
    not caused by server CPU threads).
  - Cause: shared power budget. `experiments/power_check.py` shows P-core clocks falling
    4.0 -> 3.4 -> 2.6 GHz as GPU power rises 0 -> 13 -> 17 W (decode, prefill); spin slows to
    match. Prefill draws the most, so blocking only prefill keeps most of the protection.
  - Capping the GPU's measured busy fraction moves smoothly along the curve; capping only
    when work may start saturates at ~1.6x. Letting one background agent run (k1) loses
    the protection entirely.
  - Ganged bursts (`fg-gang-50`: throttled background decode runs as one batch) give more
    background work at the same foreground slowdown (median 54% vs 41% for fg-busy-50, 3
    paired rounds, +1 to +18 points per round); at 25% there is nothing to batch. A modest gain.
  - Real programs suffer as much or more (`tool_vs_llm.py --tag real`, solo -> under decode /
    prefill): cmake build 17.8 s -> 3.23x / 2.63x, pytest 2.24x / 1.71x, clang++ 1.72x / 1.66x,
    rg 1.37x / 1.24x. So the synthetic stand-ins understate the effect, if anything.
  - Heat explains why short tests show less (`experiments/heat_check.py`): spin under continuous
    prefill is 1.66x in the first two minutes, ~2.0x from minute 3 on, and back to 1.04x after.
  - Chunked decode is cheap (`experiments/chunk_overhead.py`): 32-token chunks cost 0–4% of
    decode throughput, 8-token chunks 2–7%, so background-work numbers are understated by at most ~7%.
- [ ] Same study on the GB10 (`scripts/gb10/fg.sh`, see `GB10_HANDOFF.md`). The GB10 cards
      suggest the conflict there is memory bandwidth (pandas, stream), not clocks (spin).
- [x] Ideal at N = 1 (GB10 N sweep): Naive/Stagger/Selective slowdown 0.993–1.000 vs Solo.
- Not pursued: core placement (on the GB10 the conflict is bandwidth, which placement does not
  change); M5 Pro runs (no access).

Removed: the fluid simulator (`agentsched/sim.py`, `experiments/sim_policies.py`) is
superseded by hardware runs, and `experiments/capacity.py` was never run.

## Stretch

- [ ] Speculation in batch slack (canonicalized outcomes, isolated workspace copies)
- [ ] Online policy sensing contention from decode latency

## Open questions

- E3 counts the whole recorded shell time as tool work, but part of it is a human approving
  the call (Codex reports execution time: long `exec_command` calls ran ~0 s and waited the
  rest; Claude Code Bash cannot run past 600 s, yet 68% of its >60 s time is beyond that).
  Splitting the two would move time from tool work to human wait.

- Measurement hygiene on laptops: run under `caffeinate -i` (a smoke run was invalidated by
  sleep), plug in, close other apps, and let the machine cool between sweeps. The M4 Air
  dropped from 19 to ~8 tok/s decode after ~40 min of load.

- This laptop is an M4 / 16 GB, not the M5 Pro / 24 GB in the proposal. Run M-series numbers
  on whichever machine the final report will cite.
