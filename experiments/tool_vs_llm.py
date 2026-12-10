"""How much does LLM work slow a CPU tool, and through which resource?

    caffeinate -i uv run experiments/tool_vs_llm.py --threads 4 1
    caffeinate -i uv run experiments/tool_vs_llm.py --threads 4 --tools grep compile build test \
        --tag real          # real programs (needs `python -m agentsched.toolsuite setup`)

Times each tool alone, then while one background client keeps the server busy with
  decode   long generations from a short prompt (bandwidth-bound GPU work)
  prefill  fresh 4k-token prompts, one token out (compute-bound GPU work)
for each llama-server CPU thread count. If the slowdown follows --threads, the
cause is CPU cores (on Apple silicon the server's threads take the performance
cores and push tools to efficiency cores); if it stays, it is the shared memory
system. Writes results/tool_vs_llm/<host>/runs.csv.
"""

from __future__ import annotations

import argparse
import asyncio
import random
import time

import pandas as pd

from agentsched.llm import Client, server
from agentsched.profile import host
from agentsched.replay import run_tool
from agentsched.toolsuite import calibrate
from agentsched.traces import ROOT


async def load(url: str, mode: str, stop: asyncio.Event) -> None:
    c = Client(url)
    rng = random.Random(1)
    while not stop.is_set():
        if mode == "decode":
            await c.complete([rng.randrange(1000, 30000) for _ in range(64)], 256, slot=0)
        else:
            await c.complete([rng.randrange(1000, 30000) for _ in range(4000)], 1, slot=0)
    await c.close()


async def timed(tool: str, reps: int, units: int) -> list[float]:
    out = []
    for _ in range(reps):
        t = time.perf_counter()
        await run_tool(tool, units)
        out.append(time.perf_counter() - t)
    return out


async def session(url: str, mode: str, tools: dict, reps: int) -> list[dict]:
    stop = asyncio.Event()
    bg = asyncio.create_task(load(url, mode, stop)) if mode != "none" else None
    if bg:
        await asyncio.sleep(3)
    rows = []
    for tool, units in tools.items():
        for s in await timed(tool, reps, units):
            rows.append({"mode": mode, "tool": tool, "wall_s": s})
    stop.set()
    if bg:
        await bg
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, nargs="+", default=[4, 1])
    ap.add_argument("--tools", nargs="+", default=["spin", "pandas-small", "stream"])
    ap.add_argument("--seconds", type=float, default=4.0, help="target solo duration per tool run")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    out = ROOT / "results/tool_vs_llm" / (host() + (f"-{a.tag}" if a.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    cost = calibrate(set(a.tools))
    units = {t: max(1, round((a.seconds - cost[t].s0) / cost[t].u)) for t in a.tools}
    rows = []
    for th in a.threads:
        with server(1, 8192, log=out / f"server_t{th}.log", extra=("-t", str(th))) as url:
            for mode in ("none", "decode", "prefill", "none"):
                for r in asyncio.run(session(url, mode, units, a.reps)):
                    rows.append({"threads": th, **r})
                pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
    d = pd.DataFrame(rows)
    alone = d[d["mode"] == "none"].groupby(["threads", "tool"]).wall_s.median()
    d["slowdown"] = d.wall_s / [alone[(t, k)] for t, k in zip(d.threads, d.tool)]
    d.to_csv(out / "runs.csv", index=False)
    print(d[d["mode"] != "none"].groupby(["threads", "mode", "tool"]).slowdown.median()
          .unstack().round(2).to_string())
    print("units:", units, "solo s:", d[d["mode"] == "none"].groupby("tool").wall_s.median().round(2).to_dict())

if __name__ == "__main__":
    main()
