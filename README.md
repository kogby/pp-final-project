# Scheduling Concurrent Coding Agents on Unified-Memory Hardware

15-418/618 Fall 2026 final project. Jerry Chen, Ethan Chiu.
Project page: https://kogby.github.io/pp-final-project/

Several coding agents replay real sessions from the TraceLab trace against one local
llama-server, while a scheduling policy decides when each agent's model work runs and
whose KV cache stays in memory. We ran everything on an Apple M4 MacBook Air (16 GB)
and an NVIDIA GB10 (DGX Spark, 128 GB).

## Layout

```
agentsched/    replay runtime, policies, KV offloading, tools, trace loading
experiments/   one script per study; each writes results/<study>/<host>[-tag]/
results/       the CSVs behind every number in the report
scripts/gb10/  setup on a GB10 (llama.cpp with CUDA, model download)
docs/          project website
```

## Setup

```bash
uv sync --extra dev
brew install llama.cpp                   # on the GB10: bash scripts/gb10/setup.sh
uv run python -m agentsched.toolsuite setup    # tool workspace and the memory-streaming kernel
gh release download v0.0.1 -R uw-syfi/TraceLab -D data/tracelab -p '*.duckdb'
uvx --from huggingface_hub hf download Qwen/Qwen3-8B-GGUF Qwen3-8B-Q4_K_M.gguf --local-dir data/models
```

Set `AGENTSCHED_MODEL=/path/to/model.gguf` if the weights are elsewhere. On laptops run
plugged in under `caffeinate -i`, and let the machine cool between runs.

## Reproducing the report

| Report result | Command |
|---|---|
| Trace statistics, headroom, request groups | `uv run experiments/workload.py` |
| Model speed | `uv run experiments/llm_rates.py` |
| Interference profiles | `uv run experiments/interference.py --tag cards3` (on the GB10 add `--pin spin=17`), plus `--tools grep compile build test --tag real` |
| Limiting a tool's threads | `uv run experiments/interference.py --tools stream stream-4 stream-2 stream-1 --tag threadcap` |
| Equal agents, all in memory | `uv run experiments/scaling.py --n 1 2 4 8 12 --policies naive stagger selective --tag nsweep` |
| Equal agents, not all in memory | `uv run experiments/scaling.py --ctx 32768 --slots 2 --n 2 3 4 6 --offload resident drop lru tool oracle --tag e3-tool120` |
| (longest human wait 30 s / 600 s) | same, with `--human-cap 30 --gap-cap 30 --tag e3-human30` or `600` |
| (other request samples) | `--seed 1` or `2`, `--n 4 6 --offload resident drop tool --tag e3-rep-s1`; reference with every agent in memory: `--slots 6 --offload resident --tag e3-ref-s1` |
| Prioritizing one interactive agent | `uv run experiments/foreground.py --seed 0 --tag fg2-r0` (seeds 0, 1, 2) |
| Tools under model work | `uv run experiments/tool_vs_llm.py`, plus `--threads 4 --tools grep compile build test --tag real` |
| Power and heat (M4) | `sudo -v && uv run experiments/power_check.py`, then `--heat` |
| Overheads | `uv run experiments/overheads.py` |
| Tests | `uv run pytest -q` |

Policy names in the results files map to the report as: `naive` Unscheduled, `stagger`
Always-pause, `selective` Selective-pause, `fg-lane` LLM priority, `fg-busy-50` / `fg-busy-25`
GPU cap 50% / 25%, `fg-gang-50` Batched GPU cap 50%, `fg-lane-protect` Block background LLM.
Offload modes: `resident` Keep-resident, `drop` Drop-and-recompute, `lru` LRU offload,
`tool` Tool-aware offload, `oracle` Oracle offload.
