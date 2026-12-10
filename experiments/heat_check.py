"""Does the tool slowdown under GPU load grow as the machine heats up? (no root needed)

    caffeinate -i uv run experiments/heat_check.py

Times a ~2 s spin back to back: 60 s alone, then LOAD_S of continuous background
prefill, then 90 s alone again. A short power_check from a cool start showed 1.35x under
prefill; long replays showed 2-2.5x. If slowdown climbs over the loaded window, heat
(a shrinking power budget) explains the gap. Writes results/heat_check/<host>/runs.csv.
"""

from __future__ import annotations

import asyncio
import sys
import time

import pandas as pd

from agentsched.llm import server
from agentsched.profile import host
from agentsched.replay import run_tool
from agentsched.toolsuite import calibrate
from agentsched.traces import ROOT

sys.path.insert(0, str(ROOT / "experiments"))
from tool_vs_llm import load  # noqa: E402

LOAD_S = 480


async def spins(phase: str, seconds: float, units: int, t_start: float, rows: list) -> None:
    t0 = time.time()
    while time.time() - t0 < seconds:
        s = time.perf_counter()
        await run_tool("spin", units)
        rows.append({"phase": phase, "t": time.time() - t_start, "spin_s": time.perf_counter() - s})
        print(rows[-1], flush=True)


async def go(url: str, units: int) -> list:
    rows: list = []
    t = time.time()
    await spins("alone", 60, units, t, rows)
    stop = asyncio.Event()
    bg = asyncio.create_task(load(url, "prefill", stop))
    await asyncio.sleep(2)
    await spins("prefill", LOAD_S, units, t, rows)
    stop.set()
    await bg
    await spins("after", 90, units, t, rows)
    return rows


def main() -> None:
    out = ROOT / "results/heat_check" / host()
    out.mkdir(parents=True, exist_ok=True)
    cost = calibrate({"spin"})
    units = max(1, round(2.0 / cost["spin"].u))
    with server(1, 8192, log=out / "server.log") as url:
        rows = asyncio.run(go(url, units))
    d = pd.DataFrame(rows)
    base = d[d.phase == "alone"].spin_s.median()
    d["slowdown"] = d.spin_s / base
    d.to_csv(out / "runs.csv", index=False)
    d["minute"] = (d.t // 60).astype(int)
    print(d.groupby(["phase", "minute"]).slowdown.median().round(2).to_string())


if __name__ == "__main__":
    main()
