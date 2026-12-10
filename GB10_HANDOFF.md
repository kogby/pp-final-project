# GB10 handoff: foreground/background runs

One script, about 2 h, no root needed. It repeats on the GB10 the M4 study that the
report's scheduling section rests on, so we can say whether the effect and the fix carry
over to a machine with a separate power budget and active cooling.

## Run

```bash
cd pp-final-project && git pull
source scripts/gb10/env.sh
uv sync --extra dev                         # or your existing .venv; PY is set by env.sh
(setsid nohup scripts/gb10/fg.sh > logs/fg.log 2>&1 < /dev/null &)
tail -f logs/fg.log                         # ends with FG_DONE; any step that fails prints FAILED
```

**Already ran an earlier `fg.sh`?** Run only the steps added since (1b, 1c; about 25 min):

```bash
(setsid nohup scripts/gb10/fg_extra.sh > logs/fg_extra.log 2>&1 < /dev/null &)
tail -f logs/fg_extra.log                   # ends with EXTRA_DONE
```

Before starting, make sure nobody else is using the GPU (`nvidia-smi`) and the port is free
(the script checks the port). Afterwards:

```bash
$PY experiments/frontier.py NVIDIA-GB10 fg       # writes results/foreground/NVIDIA-GB10-frontier/
git add results/tool_vs_llm results/chunk_overhead results/power_check results/foreground && git commit -m "GB10 foreground runs" && git push
```

If you only have time for part of it, steps 1, 1b and 3 matter most.

## What it runs

| step | script | time | question |
|---|---|---|---|
| 1 | `experiments/tool_vs_llm.py` | ~10 min | How much does background decode or prefill slow `spin`, `pandas-small` and `stream`? |
| 1b | `experiments/tool_vs_llm.py --tools grep compile build test --tag real` | ~20 min | The same for real programs (rg, clang++, cmake build, pytest); runs `toolsuite setup` first, which clones llama.cpp and more-itertools into `data/workspace/` |
| 1c | `experiments/chunk_overhead.py` | ~3 min | How much decoding in 8- or 32-token chunks costs vs one request |
| 2 | `experiments/power_check.py` | ~2 min | Do CPU clocks drop while the GPU works? (cpufreq, temperature, `nvidia-smi` power) |
| 3 | `experiments/foreground.py --bg 3`, 3 rounds | ~45 min | The latency/throughput frontier, same settings as the M4 |
| 4 | `experiments/foreground.py --bg 7`, 1 round | ~25 min | Does it hold with more background agents? |

Step 3 runs six policies in a rotated order each round:

| policy | what it does while the foreground agent runs a heavy CPU tool |
|---|---|
| `naive` | nothing; everything co-runs |
| `fg-lane-hold` | nothing extra (the foreground still gets LLM priority) |
| `fg-protect-prefill` | background agents may decode but not prefill |
| `fg-busy-50`, `fg-busy-25` | background LLM work may keep the GPU busy at most 50% / 25% of the time |
| `fg-lane-protect` | no background LLM work at all |

## What we found on the M4 (for comparison)

Medians over 3–9 paired runs, 3 background agents (`results/foreground/Apple-M4-frontier/`):

| policy | fg slowdown | bg work vs naive |
|---|---|---|
| naive | 3.86x | 100% |
| fg-lane-hold | 1.84x | 88% |
| fg-busy-50 | 1.36x | 43% |
| fg-protect-prefill | 1.28x | 40% |
| fg-busy-25 | 1.23x | 21% |
| fg-lane-protect | 1.18x | 16% |

LLM priority alone halves the foreground slowdown. The rest comes from background GPU work
slowing the foreground's CPU tools: on the M4 the GPU takes the shared power budget and the
CPU's performance cores drop from 4.0 to 2.6 GHz (`results/power_check/Apple-M4/`). Capping
the GPU's busy time moves smoothly along the curve.

## What to expect on the GB10

The GB10 data cards point to a different cause: `spin` is not slowed by decode, but
`pandas-small` is slowed 1.9–2.3x and `stream` 1.8–2.0x, so here the conflict is memory
bandwidth, not clocks. Either outcome is useful for the report:

- **Protection helps here too, for the memory-bound tools:** the scheduler carries over,
  and the reason differs by machine.
- **Protection does little:** the effect is specific to small fanless SoCs.

## Notes

- Results land in `results/<study>/NVIDIA-GB10*/`. `tool_vs_llm` also writes
  `server_t*.log`, and `foreground` writes a `log_<policy>_bg<k>.csv` per run; commit all of them.
- Each `foreground.py` round prints a table at the end. `fg_slowdown` is foreground latency
  vs running alone; `bg_work_per_s` is background progress (solo-seconds of work per second).
- Background-work numbers for the strongest policies are noisy in short runs (background
  agents may finish few steps); the foreground numbers are stable.
