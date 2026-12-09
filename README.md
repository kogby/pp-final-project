# Scheduling Concurrent Coding Agents on Unified-Memory Hardware

15-418/618 Fall 2026 final project. Jerry Chen, Ethan Chiu.
Project page: https://kogby.github.io/pp-final-project/ · Plan: [ROADMAP.md](ROADMAP.md)

## Layout

```
agentsched/    library: trace loading, headroom, tools, plotting (later: replay, schedulers)
experiments/   one script per study; each writes results/<study>/
results/       CSVs and figures (committed)
data/          traces and model weights (gitignored)
docs/          project website (GitHub Pages)
```

## Setup

```bash
uv sync --extra dev
brew install llama.cpp                     # or build with CUDA on the GB10
gh release download v0.0.1 -R uw-syfi/TraceLab -D data/tracelab -p '*.duckdb'
uvx --from huggingface_hub hf download Qwen/Qwen3-8B-GGUF Qwen3-8B-Q4_K_M.gguf --local-dir data/models
```

## Run

```bash
uv run experiments/workload.py                      # trace workload model + headroom
caffeinate -i uv run experiments/llm_rates.py       # prefill/decode/batched rates
caffeinate -i uv run experiments/interference.py    # tool data cards
caffeinate -i uv run experiments/scaling.py --n 1 2 4 8   # Solo/Naive/Stagger/Ideal sweep
caffeinate -i uv run experiments/offload_bench.py      # KV save/restore vs re-prefill (E1)
caffeinate -i uv run experiments/scaling.py --ctx 32768 --slots 2 --n 2 3 4 6 \
    --policies naive --offload resident drop lru tool oracle --human-cap 120 --gap-cap 120
sudo -v && caffeinate -i uv run experiments/power_check.py   # macOS; no sudo on Linux
caffeinate -i uv run experiments/tool_vs_llm.py      # CPU tools under background decode/prefill
caffeinate -i uv run experiments/foreground.py --bg 3 --tag r0   # fg latency vs bg work
uv run experiments/frontier.py <host> <tag>          # combine paired foreground rounds
uv run experiments/timeline.py results/scaling/<host>/log_naive_N4.csv
uv run pytest -q tests
```

Set `AGENTSCHED_MODEL=/path/to/model.gguf` if the weights are not in `data/models/`.
On a GB10 (DGX Spark), set up with `scripts/gb10/setup.sh`, then `source scripts/gb10/env.sh`
and start offload sweeps with `launch TAG [scaling.py args]`; plot them with
`experiments/e3_plots.py`. GB10 results and findings are in ROADMAP Phase 7. Foreground runs on the GB10: `GB10_HANDOFF.md`.
Results are written per host (`results/<study>/<host>/`). On laptops, run plugged in under
`caffeinate`, and let the machine cool between sweeps.

## Deadlines

| Item | Due |
|---|---|
| Milestone report | Mon Nov 23 |
| Final report | Thu Dec 10 |
| Poster session | Fri Dec 11 |
