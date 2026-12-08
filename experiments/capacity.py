"""When does sharing unified memory turn co-running into thrashing?

    caffeinate -i uv run experiments/capacity.py --batch 4 --ctx 8192 --k 1 2 3 4

On unified memory, tool RSS and the model + KV cache come out of one pool. While
they fit, running tools next to decode is better than taking turns (both sides
slow by less than 2x). Once they don't, the OS compresses and swaps, and both
sides can slow by much more, so admitting tools one at a time should win.

B hog agents decode continuously with a ctx-token KV each. For each k we run k
memory-heavy tool instances (default `pandas`, 2.4 GB each)
  together:   all k at once, next to decode
  one by one: the same k runs back to back, next to decode
and record wall time, decode rate, and paging counters for each. Alone times
(decode paused) are measured too, so tool-tool and tool-decode effects separate.
Writes results/capacity/<host>/capacity.csv and capacity.png.
"""

from __future__ import annotations

import argparse
import asyncio
import subprocess
import time

import pandas as pd

from agentsched.llm import server
from agentsched.plot import SERIES, plt, save
from agentsched.profile import host, vm_counters
from agentsched.toolsuite import TOOLS
from agentsched.traces import ROOT
from interference import Hogs

PAGE = 16384 if host().startswith("Apple") else 4096


def run_many(cmd: list[str], k: int, together: bool) -> float:
    """Wall time of k runs of cmd, all at once or one after another."""
    t0 = time.perf_counter()
    if together:
        ps = [subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
              for _ in range(k)]
        for p in ps:
            p.wait()
    else:
        for _ in range(k):
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return time.perf_counter() - t0


def paging(before: dict, after: dict) -> float:
    """MiB swapped or paged out between two vm_counters() snapshots."""
    keys = [k for k in ("swapouts", "pageouts", "pswpout") if k in before]
    return sum(after[k] - before[k] for k in keys) * PAGE / 2**20


async def cell(hogs: Hogs, cmd: list[str], k: int, mode: str) -> dict:
    """Run one (k, mode) cell; mode is alone-together, together or one-by-one."""
    decoding = mode != "alone-together"
    if not decoding:
        await hogs.pause()
    else:
        hogs.go.set()
        await asyncio.sleep(2)
    v0, t0 = vm_counters(), time.perf_counter()
    wall = await asyncio.to_thread(run_many, cmd, k, mode != "one-by-one")
    t1 = time.perf_counter()
    row = {"k": k, "mode": mode, "wall_s": wall, "paged_mib": paging(v0, vm_counters()),
           "decode_tps": hogs.rate(t0, t1) if decoding else float("nan")}
    hogs.go.set()
    print(row, flush=True)
    return row


async def measure(url: str, b: int, ks: list[int], cmd: list[str], base: float) -> list[dict]:
    hogs = Hogs(url, b)
    task = asyncio.create_task(hogs.run())
    await hogs.warmed()
    b0 = time.perf_counter()
    await asyncio.sleep(base)
    decode_alone = hogs.rate(b0, time.perf_counter())
    rows = []
    for k in ks:
        for mode in ("alone-together", "together", "one-by-one"):
            rows.append({**await cell(hogs, cmd, k, mode), "decode_tps_alone": decode_alone})
    hogs.stop = True
    await task
    return rows


def figure(d: pd.DataFrame, path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    for (mode, g), c in zip(d.groupby("mode", sort=False), SERIES):
        axes[0].plot(g.k, g.wall_s, "o-", color=c, label=mode)
        if mode != "alone-together":
            axes[1].plot(g.k, g.decode_tps_alone / g.decode_tps, "o-", color=c, label=mode)
    axes[0].set_xlabel("memory-heavy tool runs (k)")
    axes[0].set_ylabel("time to finish all k (s)")
    axes[0].set_title("Tools: together vs one by one")
    axes[1].axhline(1, color="#c3c2b7", lw=1)
    axes[1].set_xlabel("memory-heavy tool runs (k)")
    axes[1].set_ylabel("decode slowdown (x)")
    axes[1].set_title("Decode while the tools run")
    for ax in axes:
        ax.set_ylim(0, None)
        ax.legend()
    save(fig, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tool", default="pandas")
    ap.add_argument("--k", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--batch", type=int, default=4, help="agents decoding")
    ap.add_argument("--ctx", type=int, default=8192, help="KV tokens per decoding agent")
    ap.add_argument("--base", type=float, default=6, help="seconds of decode-only baseline")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    out = ROOT / "results/capacity" / (host() + (f"-{a.tag}" if a.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    cmd = TOOLS[a.tool].cmd()
    with server(a.batch, a.ctx + 4096, log=out / "server.log") as url:
        rows = asyncio.run(measure(url, a.batch, a.k, cmd, a.base))
    d = pd.DataFrame(rows).assign(tool=a.tool, batch=a.batch, ctx=a.ctx)
    d.to_csv(out / "capacity.csv", index=False, float_format="%.3f")
    print(d.round(2).to_string(index=False))
    figure(d, out / "capacity.png")


if __name__ == "__main__":
    main()
