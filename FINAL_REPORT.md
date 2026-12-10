# Final report plan

This is the structure and the argument of the final report (`docs/final.html`) and the poster.
The report is due Dec 10 and the poster session is Dec 11. Every number below comes from a
committed result, and each claim names its source, so the report can be written section by
section from this file.

## Thesis

One coding agent leaves little to parallelize: its own loop can gain at most 1.24x. So the way
to use a unified-memory machine is to run N agents on it. Whether a scheduler can then beat
running everything as soon as it is ready (Naive) depends on which resource binds.

- **Shared resources (memory bandwidth on the GB10, the power budget on the M4).**
  - Running a tool and decode together makes more total progress than running them in turn,
    for every tool we measured.
  - So a policy that only changes *when* work runs cannot raise throughput. It can only move
    progress between agents, buying one agent's latency with total work.
  - This is the foreground/background study.
- **Discrete resources (KV-cache slots).**
  - An agent waiting on a tool or a human holds a slot and does nothing with it.
  - A scheduler that knows which agents are idle, and for how long, can move their KV out. That
    improves both latency and throughput.
  - This is the KV offload study.

The two scheduler studies are two cases of one model, and the second gives direct evidence
for the first: every foreground policy lowers total work. Both run on the same replay runtime,
traces, tool data cards and GB10.

## Results, in order

Each step motivates the next one.

### R1. One agent cannot use the machine

- **Claim:** overlapping one agent's LLM steps with its tool calls gains at most 1.05–1.24x.
- **Evidence:**
  - TraceLab, 41.5k requests. Headroom bound with cloud LLM times: 1.06x one-step, 1.20x
    unlimited.
  - With local LLM times on the M4: 1.05–1.07x one-step, 1.11–1.17x unlimited.
  - On the GB10: tool share 33–44%, 1.08x one-step, 1.22–1.24x unlimited. A faster LLM raises the
    tool share, but the ceiling stays low.
- **Source:** `results/workload/headroom.csv`, `headroom_vs_cap.png`.
- **Consequence:** we run N independent agents instead (the proposal's fallback plan).

### R2. N agents are limited by decode bandwidth, not KV capacity

- **Claim:** batching N agents shares the weight reads, but every decode step also reads every
  agent's KV, so per-agent speed falls as N grows.
- **Evidence:**
  - Median request slowdown under Naive (GB10, 8k context):

    | N | 2 | 4 | 8 | 12 |
    |---|---|---|---|---|
    | median slowdown | 1.12x | 1.41x | 2.76x | 3.51x |

  - From N = 1 to 12, decode time per request grows 44 → 139 s and prefill 8.6 → 20 s, while
    tool time stays at 40–55 s.
  - Batching 16 sequences gives 9.2x aggregate decode at 1k context, but only 4.1x at 8k and
    2.8x at 16k.
  - KV is 1.2 GB per agent at 8k, against 121 GB of memory.
- **Source:** `results/scaling/NVIDIA-GB10-nsweep/` (`scaling.png`),
  `results/llm_rates/batched_NVIDIA-GB10.png`.
- **Correctness:** every run has `tokens_match_solo` = True.

### R3. Interference is two-way, asymmetric, and its cause depends on the platform

- **Claim:** tools and decode slow each other, by different amounts, and for a different
  reason on each machine.
- **Synthetic tools, GB10:**
  - `stream` slows decode 1.45–1.56x and is itself slowed 1.79–2.00x.
  - `pandas` is slowed 1.86–2.26x, while decode stays within 5%.
  - `spin` (pure CPU) stays near 1.0x.
- **Real programs, GB10 (`real2`, B = 1 / 4):**

  | tool | slowed by decode |
  |---|---|
  | rg | 1.59x / 1.59x |
  | g++ | 1.67x / 1.56x |
  | cmake build | 1.43x / 1.45x |
  | pytest | 1.13x / 1.21x |

  None of them slows decode: 0.94–1.03x, which is within the noise. The baseline is the mean of
  the decode windows before and after each tool (Ethan's `1539523`). Only bandwidth kernels slow
  decode.
- **Real programs, M4 (`Apple-M4-real`; rg from `Apple-M4-real-grep`; B = 1 / 4):**

  | tool | slowed by decode |
  |---|---|
  | g++ | 1.90x / 1.57x |
  | cmake build | 2.92x / 2.80x |
  | pytest | 2.02x / 1.72x |
  | rg | 1.24x / 1.32x |

  Decode moves 0.90–1.12x.
- **Cause, M4: shared power budget.**
  - P-core clocks fall 4.0 → 3.4 → 2.6 GHz as GPU power rises 0 → 13 → 17 W (idle, decode,
    prefill).
  - Even `spin` slows 2.3x under decode.
- **Cause, GB10: memory bandwidth.**
  - Clocks stay at 3.9 GHz while GPU power goes 11 → 39 → 79 W.
  - `spin` is untouched (2.00 s alone, 1.91 s under load). Memory-heavy tools suffer most
    (pandas-small 3.0x under decode).
- **Source:** `results/interference/NVIDIA-GB10{,-real2}/cards.png`,
  `results/tool_vs_llm/*/runs.csv`, `results/power_check/*/phases.csv`, `GB10_RUN_NOTES.md`.

### R4. Consequence: time-shifting cannot raise throughput on shared resources

- **Claim:** progress when a tool and decode share the machine is 1/s_tool + 1/s_decode. If it
  is above 1, pausing either side loses work.
- **Combined progress on the GB10:**

  | tool | combined progress |
  |---|---|
  | synthetic stream | ~1.19 |
  | synthetic pandas | ~1.45 |
  | rg (real2, B = 1) | 1.60 |
  | g++ (real2, B = 1) | 1.64 |
  | cmake build (real2, B = 1) | 1.70 |
  | pytest (real2, B = 1) | 1.92 |

  On the M4 (real programs, B = 1): rg 1.71, g++ 1.53, pytest 1.49, cmake build 1.24. So the
  rule holds on both machines.

- **The policies agree:**
  - Stagger (pause decode during every tool) is worse than Naive from N = 4 on.
  - Selective (pause only for tools whose data card says they hurt decode) stays within 1–2%
    of Naive.
  - Against Stagger at N = 8–12, Selective has 13–15% more throughput and 15–18% lower p95.
- **Capping a tool's threads only moves progress from the tool to decode:** total progress
  goes 1.22 → 1.04 as `stream` drops from 20 to 1 thread.
- **R6 confirms it:** every foreground policy lowers total work.
- **Source:** ROADMAP Phase 6 and Phase 7, `results/interference/NVIDIA-GB10-threadcap/`.

### R5. When capacity binds, a tool-aware scheduler wins on latency and throughput (KV offload)

- **Setting:** N agents share S KV slots (32k context). An agent that is waiting on a tool or a
  human holds a slot it does not use.
- **SlotPool modes:**
  - resident: an admission limit;
  - drop: evict and re-prefill;
  - lru: save/restore, Hibana-style;
  - tool: evict by tool category;
  - oracle: knows tool durations and prefetches.
- **E1 (GB10, 32k):** re-prefill takes 14.1 s, while save takes 1.77 s and restore 0.38 s. A save
  or restore stalls every slot while it runs.
- **E3 sweeps (GB10, seed 0, one run per cell):**
  - **p95:** in this sample offload pays from N/S = 2, with p95 1.5–2x better at N = 4. The
    repeats below show that this part depends on the sample. The gain grows with idle time
    (tool mode, N = 6): tool cap 30 / 120 / 600 s gives 1.66 / 1.75 / 1.96x, and human cap
    30 / 120 / 600 s gives 1.39 / 1.75 / 3.04x.
  - **Makespan:** at N/S = 3, makespan improves 1.35–1.6x. Below that, the longest agent sets
    it.
  - **Move vs recompute:** moving beats recomputing at 32k with frequent evictions. At S = 4,
    N = 12, the tool mode gains 1.95x where drop gains 1.14x. At 8k context, drop matches
    offload.
  - **Tool vs lru vs oracle:** tool moves about 3x less data than lru and stays within a few
    percent of oracle.
  - **Robustness:** tau of 1 / 2 / 4 s makes no difference. Transfer stalls take 4–84 s per run,
    under 10% of makespan.
- **Repeats and the recovered gap (Dec 11):**
  - **Setup:**
    - The headline cells (S = 2, N = 4/6, resident/drop/tool) were rerun on two more request
      samples (seeds 1 and 2).
    - Every sample also got a reference run with S = 6, so every agent stays resident. This is
      the proposal's Ideal redefined as "enough memory".
    - Recovered gap = (offload − S=2 resident) / (all resident − S=2 resident).
  - **Throughput at N = 6 (N/S = 3), tool mode, in requests per minute:**

    | seed | S=2 resident | all resident | tool | gain vs resident | recovered |
    |---|---|---|---|---|---|
    | 0 | 0.79 | 1.06 | 1.10 | 1.39x | 115% |
    | 1 | 1.01 | 1.38 | 1.32 | 1.31x | 85% |
    | 2 | 0.71 | 0.95 | 0.92 | 1.29x | 89% |

    Drop gains 1.25–1.35x and recovers 73–103%. Tool's p95 at N = 6 is 1.75 / 1.37 / 1.13x
    better than resident.
  - **At N/S = 2 the gain depends on the sample.**
    - At N = 4, tool's p95 gain is 1.50 / 1.29 / 0.84x, and its throughput gain is
      1.00 / 1.03 / 1.30x.
    - In seed 2 the all-resident run has a *worse* p95 (454 s) than S = 2 resident (351 s).
      With 8 requests, p95 is the slowest request, and its time is set by how many agents share
      decode bandwidth, not by slots.
  - **Moving beats recomputing at N = 6 in every sample:**
    - Tool's p95 is 7–15% lower than drop's: 362 vs 390, 262 vs 306 and 549 vs 606 s.
    - Its throughput is about 3% higher.
    - At N = 4 the two are within 7%.
  - **The comparisons are paired:**
    - Seed 0's reference uses the Dec 7 requests, and its solo times are within 3% for 11 of 12
      requests (one is 16% faster).
    - Seeds 1 and 2 ran their S = 2 and S = 6 cells on the same day.
  - **Why so much is recovered:** decode bandwidth (R2). In seed 0, six 32k agents decoding
    together run at 15.4 tok/s each, against about 27 with two slots. So waiting for a slot costs
    about as much as sharing bandwidth with all six. This ties R5 back to R2.
  - **For the report:** the robust offload result is throughput at N/S = 3 (1.3–1.4x, 85–115% of
    the capacity gap). p95 at N/S = 2 depends on the sample.
- **Why offload does not care about the human-approval confound:** recorded shell time
  includes humans approving calls. The KV is idle either way.
- **Source:** `results/offload/NVIDIA-GB10/e1.png`, `results/scaling/GB10_E3_summary.csv`,
  `results/scaling/gb10_{toolcap,humancap,ctx}_p95.png`.

### R6. When the objective is latency, the scheduler trades total work for it (foreground)

- **Setting:**
  - Agent 0 is interactive. It is measured by its slowdown against running alone.
  - Three background agents loop. They are measured by the work they complete.
  - Runs are paired, the policy order rotates, and each round uses a different seed.
- **GB10 v2, median over seeds 0 / 1 / 2:**

  | policy | fg slowdown | bg work vs naive | total work vs naive |
  |---|---|---|---|
  | naive | 1.53x | 100% | 100% |
  | fg-lane (LLM priority) | 1.56x | 92% | 93% |
  | fg-busy-50 | 1.21x | 45% | 65% |
  | fg-gang-50 | 1.17x | 65% | 81% |
  | fg-busy-25 | 1.08x | 31% | 58% |
  | fg-lane-protect | 0.98x | 0.3% | 48% |

- **M4 v2 (Ethan), median over the same seeds and the same requests per seed:**

  | policy | fg slowdown | bg work vs naive | total work vs naive |
  |---|---|---|---|
  | naive | 2.91x | 100% | 100% |
  | fg-lane (LLM priority) | 1.69x | 67% | 96% |
  | fg-busy-50 | 1.28x | 30% | 76% |
  | fg-gang-50 | 1.22x | 32% | 81% |
  | fg-busy-25 | 1.17x | 24% | 75% |
  | fg-lane-protect | 1.04x | 2% | 66% |

  This supersedes the M4 table in ROADMAP Phase 7, whose v1 runs starved the background
  agents.
- **Platform dependence (R3 explains it):**
  - On the same requests, naive hurts the foreground about twice as much on the M4 (2.91x)
    as on the GB10 (1.53x).
  - LLM priority alone (fg-lane) cuts the M4 slowdown from 2.91x to 1.69x and keeps 96% of
    total work. On the GB10 it does nothing (1.53x → 1.56x).
  - Beyond that, throttling background GPU work is what helps on both machines.
- **Every policy lowers total work on both machines** (48–96% of naive), as R4 predicts.
- **Gang vs busy at 50%:**
  - On the GB10, gang wins in every round on both axes.
  - On the M4, gang wins in 2 of 3 rounds (medians 1.22x vs 1.28x, 32% vs 30%); in seed 0
    busy wins on both.
  - Total work is 81% vs 65% on the GB10 and 81% vs 76% on the M4.
- **Naive foreground slowdown depends on the sample:** 1.29–1.91x on the GB10 and 2.63–3.40x
  on the M4, so the report gives the ranges.
- **Source:** `results/foreground/{NVIDIA-GB10,Apple-M4}-frontier-fg2/frontier.png`,
  `GB10_RUN_NOTES.md`.

## Report sections (course template)

1. **Summary.** The thesis in one paragraph, plus the two headline numbers:
   - offload: at N/S = 3, throughput 1.3–1.4x over an admission limit, recovering 85–115% of
    the capacity gap across 3 request samples;
   - foreground: on the GB10, 1.53x → 1.17x while keeping 65% of background work; on the M4,
    LLM priority alone takes 2.91x → 1.69x.
2. **Background.**
   - The agent loop, and the TraceLab workload (strata: 58% of requests are tool-free chats with
     11% of active time).
   - Unified memory.
   - What is expensive:
     - decode is bandwidth-bound;
     - KV is 144 KiB per token for Qwen3-8B (4.5 GiB at 32k);
     - prefill after long tool output.
   - Dependencies: a chain within one agent, independence across agents.
3. **Approach.**
   - The replay runtime: asyncio, one `llama-server` with continuous batching, trace token
     counts, and tools work-matched to recorded durations. Correctness is checked by
     `tokens_match_solo`.
   - Tool data cards.
   - The policies: Naive, Stagger, Selective, Ideal; the SlotPool modes; the Foreground
     policies.
   - Platforms.
   - Measurement hygiene:
     - paired rounds with rotated order;
     - drift cancelled by pairing in time;
     - `caffeinate` on laptops;
     - a run log on the shared GB10.
4. **Results.** R1–R6 above.
5. **Discussion.**
   - What limits speedup: bandwidth on the GB10, power on the M4, capacity only when slots are
     scarce.
   - Whether the machine choice was sound.
   - Threats to validity (below).
6. **Future work.**
   - Combine the two: offload background agents' KV during their tools, so the foreground
     agent always has a slot.
   - Move the policies into the engine (TokenSpeed).
   - An online policy that senses contention from decode latency.
7. **References.**
8. **List of work by each student and distribution of credit** (to fill, below).

## Figures

Main figures for the report and the poster:

1. `results/workload/headroom_vs_cap.png`: the single-agent ceiling (R1).
2. `results/scaling/NVIDIA-GB10-nsweep/scaling.png`: slowdown vs N for Naive, Stagger,
   Selective and Ideal (R2, R4).
3. `results/llm_rates/batched_NVIDIA-GB10.png`: aggregate decode vs batch and context (R2).
4. `results/interference/NVIDIA-GB10-real2/cards.png` and the synthetic cards: two-way
   interference (R3).
5. A combined-progress bar chart per tool, with the line at 1. **New figure, to make (R4).**
6. `results/offload/NVIDIA-GB10/e1.png`: move vs recompute (R5).
7. `results/scaling/gb10_humancap_p95.png` (or toolcap): offload gain vs idle time (R5).
8. `results/foreground/NVIDIA-GB10-frontier-fg2/frontier.png` and
   `results/foreground/Apple-M4-frontier-fg2/frontier.png`: the frontier on both machines (R6).
9. A timeline of N replayed agents, from `experiments/timeline.py` (poster).

## Proposal targets: what the report says

- **Recover ≥ 50% of the Naive–Ideal p95 gap at N ≥ 8: not met** by time-shifting policies
  (Selective recovers 0%).
  - The reason is R4: Ideal assumes every agent has the bandwidth to itself.
  - With Ideal defined as "enough memory for every agent", offload at N/S = 3 recovers 85–115%
    of the throughput gap across three request samples (R5). On p95 it recovers 83–106% in
    seeds 0 and 1. Seed 2 has almost no p95 gap to recover.
- **Match Stagger's p95 with ≥ 20% more throughput: partly met.** Selective has 13–15% more
  throughput, with better p95.
- **Two platforms, same engine:** the GB10 is complete. The Mac side is split across two
  laptops: the M4 (16 GB) for the tool cards and the foreground study, and the M5 Pro (24 GB)
  for E1. Say so in the setup.
- **Hope-to-achieve (speculation, online policy): not done.** Move them to future work.

## Experiments: status

| experiment | machine | status |
|---|---|---|
| E3 reference, S = 6, seed 0 (`e3-ref-s0`) | GB10 | done (Dec 11 02:31–03:28, Taiwan time) |
| E3 repeats, S = 2, N = 4/6, resident/drop/tool, seeds 1 and 2 (`e3-rep-s1/s2`) | GB10 | done (03:28–06:28) |
| E3 references, S = 6, seeds 1 and 2 (`e3-ref-s1/s2`) | GB10 | done (06:28–07:07) |
| Foreground v2, seeds 0/1/2 | M4 | done (Ethan, `Apple-M4-fg2-r*`, `Apple-M4-frontier-fg2`) |
| Real-tool profiles with the grep fix | M4 | done (Ethan, `Apple-M4-real`, `Apple-M4-real-grep`) |
| Reduced E3 + `llm_rates` | M5 Pro | optional; shows a capacity limit that is real |

## Threats to validity (state them in the report)

- **E3 sample size:** each cell has 8–12 requests, so p95 is close to the slowest request.
  - The seed 1/2 repeats show that throughput at N/S = 3 holds across samples, while p95 at
    N/S = 2 does not.
  - The cap and tau sweeps are seed 0 only.
- **Why limit S on a 128 GB machine:** with Qwen3-8B on the GB10, S = 2 or 4 is imposed by us.
  Give a capacity table:
  - KV is 144 KiB per token, so 4.5 GiB per agent at 32k.
  - A 24 GB Mac holds about 2–3 such agents next to the weights.
  - On the GB10, larger models or 128k contexts leave a similar number of slots.
- **Workload weighting:**
  - Tool time is concentrated: the balanced and tool-bound strata (21% of requests) hold 65% of
    active time and 92% of idle-KV time.
  - The E3 sampler keeps 16% of shell time.
  - So report which sample each experiment uses.
- **Shell time includes humans approving calls.** That inflates tool work in the tool cards
  and the foreground study, but not offload's idle time.
- **Chunked decode** understates background work by up to ~10% at 3 streams on the GB10.
- **Compilers differ:** the GB10 compiles with g++, the M4 with clang++.
- **Superseded results are kept in the repo and labelled:**
  - `results/foreground/*-fg-*` (v1, starved background);
  - `results/interference/NVIDIA-GB10-real` (build and grep invalid);
  - the M4 table in ROADMAP Phase 7.

## Work by each student (to fill)

Course requirement. A first guess from the history, for Jerry and Ethan to correct:

- **Jerry (chinjuic):**
  - headroom analysis and the pivot to N agents;
  - KV offload: SlotPool, E1 `offload_bench.py`, E3 runs and plots;
  - GB10 setup and the GB10 runs.
- **Ethan (ethanchi):**
  - the replay runtime and policies;
  - tool data cards and real-program tools;
  - the foreground/background study (`foreground.py`, `frontier.py`);
  - power, heat and chunk-overhead checks; workload strata.
- **Distribution of credit:** 50% / 50% (to confirm).
