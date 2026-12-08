# Roadmap

Status as of Nov 20. Milestone report due **Nov 23**, final report **Dec 10**, poster **Dec 11**.
Check items off as they land; each item names the script that produces its result.

## Phase 1 — Workload model (Nov 9–20)

- [x] Load TraceLab v0.0.1 into a per-step table (`agentsched/traces.py`)
- [x] Request shape, tool categories, latency tail (`experiments/workload.py`)
- [x] Single-agent headroom vs idle cap, cloud LLM times
- [ ] Headroom with local LLM times (needs Phase 2 rates)
- [ ] Reconcile tool share with the proposal table (32% there vs ~50% here; definition differs)

Findings so far (30 min idle cap): 41.5k requests, 8.6 steps and 10.4 tool calls per
request, 38% call no tool. 3.1% of calls exceed 60 s and hold 84% of tool time.
One-step headroom bound 1.06x, unlimited 1.20x. Median end-of-request context is
147k tokens, well beyond what a local 8B model holds, so replay must rescale context.

## Phase 2 — LLM rates (Nov 20–22)

- [x] `llama-bench` prefill/decode rate vs context and batch size (`experiments/llm_rates.py`) — M4
- [x] Fit `LocalLLM` per (model, ctx) → `results/llm_rates/rates.csv`; headroom rows added
- [x] Batched decode step time vs N × context (`llama-batched-bench`) — M4, N ≤ 4
- [ ] Repeat on M5 Pro and GB10 (full sweep: `uv run experiments/llm_rates.py`)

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
- [ ] Real-program tools (`grep`, `compile`, `build`, `test`) need `toolsuite setup`, which
      clones llama.cpp and more-itertools into `data/workspace/` (not yet run)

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

- [ ] Sweep N for **Solo**, **Naive**, **Stagger** on M-series and GB10 (`experiments/scaling.py`)
- [ ] Throughput, p95 active time, scaling efficiency, recovered gap
- [ ] Identify the limit per machine: KV capacity vs bandwidth

## Phase 6 — Tool-aware scheduler (Nov 30–Dec 5)

- [ ] Policy using data cards: pause or throttle decode only for heavy tools; admission limit;
      core placement on GB10
- [ ] Compare against Naive, Stagger, Ideal. Targets: recover ≥50% of the Naive–Ideal gap in
      p95 active time at N≥8 on GB10; match Stagger p95 with ≥20% more throughput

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

- [x] **Foreground + background agents** (weighted objective). One interactive agent, others
      fill its gaps. Tool-aware actions from the cards: suspend background bandwidth-heavy
      tools (SIGSTOP) while the foreground generates; hold background decode while the
      foreground runs a decode-sensitive tool. Simulator, 3 background agents: foreground
      latency 1.34x -> 1.16x keeping 89% of background work; strict priority gives 1.22x at
      74%. On a discrete GPU the tool-aware actions would not exist. Code:
      `replay.Foreground`, `experiments/foreground.py`.
- [ ] Measure it on hardware (`experiments/foreground.py --bg 3 7`).
- [ ] **Memory capacity** (`experiments/capacity.py`): k memory-heavy tools next to decode,
      together vs one by one, with paging counters. Past the knee co-running should be below
      1 and admission control (or offloading idle KV) should win. Strongest on 16–24 GB Macs.
- [ ] **Rate control** (`stream-1/2/4` in the cards): if decode slowdown is concave in the
      tool's bandwidth, throttling heavy tools beats both co-running and pausing.
- [ ] Validate the simulator against replay logs before quoting its numbers.

Simulator: `agentsched/sim.py`, `experiments/sim_policies.py {throughput,foreground}`.

## Stretch

- [ ] Speculation in batch slack (canonicalized outcomes, isolated workspace copies)
- [ ] Online policy sensing contention from decode latency

## Open questions

- Measurement hygiene on laptops: run under `caffeinate -i` (a smoke run was invalidated by
  sleep), plug in, close other apps, and let the machine cool between sweeps. The M4 Air
  dropped from 19 to ~8 tok/s decode after ~40 min of load.

- This laptop is an M4 / 16 GB, not the M5 Pro / 24 GB in the proposal. Run M-series numbers
  on whichever machine the final report will cite.
