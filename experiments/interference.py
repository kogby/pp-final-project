"""Interference profiles: how much a tool and decode slow each other down.

uv run experiments/interference.py --tools sleep spin stream pandas-small
uv run experiments/interference.py --tools grep compile build test --tag real
uv run experiments/interference.py --tools stream stream-4 stream-2 stream-1 --tag threadcap

tool_slowdown = tool time w/ decode / tool time alone
decode_slowdown = decode tok/s alone / decode tok/s w/ tool
"decode alone" is averaged over windows before + after the tool, to cancel out drift
(the M4 heats up). --pin TOOL=CPU pins a tool with taskset (linux only).
"""

from __future__ import annotations

import argparse
import asyncio
import math
import statistics
import subprocess
import time

import numpy as np
import pandas as pd

from agentsched import ROOT, host
from agentsched.llm import Client, server
from agentsched.toolsuite import TOOLS

CTX = 2048
CHUNK = 16  # small chunks -> finer rate samples
MIN_S = 4.0  # repeat short tools (rg) until they take at least this long
BASE_S = 6.0  # decode-only window before/after each tool


def run(name: str, pins: dict[str, int], k: int | None = None) -> tuple[float, int]:
    # k=None: pick k so the runs last at least MIN_S
    t = TOOLS[name]
    cmd = t.cmd()
    if name in pins:
        cmd = ["taskset", "-c", str(pins[name]), *cmd]

    def once() -> float:
        if t.reset:
            subprocess.run(t.reset, cwd=t.cwd, capture_output=True)
        t0 = time.perf_counter()
        subprocess.run(cmd, cwd=t.cwd, capture_output=True)
        return time.perf_counter() - t0

    if k is None:
        first = once()
        if first >= MIN_S:
            return first, 1
        k = math.ceil(MIN_S / first)
    return sum(once() for _ in range(k)), k


class Decoders:
    """b sequences decoding nonstop, logs (start, end, n_tokens) per request"""

    def __init__(self, url: str, b: int):
        self.c, self.b = Client(url), b
        self.samples: list[tuple[float, float, int]] = []
        self.stop = False
        self.go = asyncio.Event()  # cleared = paused
        self.go.set()
        self.inflight = 0

    async def _one(self, slot: int) -> None:
        ctx = np.random.default_rng(slot).integers(1000, 30000, CTX).tolist()
        while not self.stop:
            await self.go.wait()
            self.inflight += 1
            t0 = time.perf_counter()
            r = await self.c.complete(ctx, CHUNK, slot=slot)
            self.samples.append((t0, time.perf_counter(), r["n_decode"]))
            self.inflight -= 1

    async def pause(self) -> None:
        self.go.clear()
        while self.inflight:
            await asyncio.sleep(0.05)

    def rate(self, t0: float, t1: float) -> float:
        # requests partly inside [t0, t1] count proportionally
        tok = sum(n * max(0.0, min(b, t1) - max(a, t0)) / (b - a)
                  for a, b, n in self.samples if b > a)
        return tok / (t1 - t0)

    async def run(self) -> None:
        await asyncio.gather(*(self._one(i) for i in range(self.b)))
        await self.c.close()


async def measure(url: str, b: int, tools: list[str], pins: dict[str, int]) -> list[dict]:
    dec = Decoders(url, b)
    task = asyncio.create_task(dec.run())
    while len(dec.samples) < 3 * b:  # wait for warmup
        await asyncio.sleep(0.5)
    await asyncio.sleep(3)
    rows = []
    for name in tools:
        await dec.pause()
        alone, k = await asyncio.to_thread(run, name, pins)
        dec.go.set()
        await asyncio.sleep(1)
        b0 = time.perf_counter()
        await asyncio.sleep(BASE_S)
        before = dec.rate(b0, time.perf_counter())
        t0 = time.perf_counter()
        wall, _ = await asyncio.to_thread(run, name, pins, k)
        t1 = time.perf_counter()
        await asyncio.sleep(BASE_S)
        after = dec.rate(t1, time.perf_counter())
        rows.append({"tool": name, "batch": b, "pin": pins.get(name, ""), "tool_wall_s": wall,
                     "tool_wall_paired_alone_s": alone, "decode_tps_alone": (before + after) / 2,
                     "decode_tps_with_tool": dec.rate(t0, t1)})
        print(rows[-1], flush=True)
    dec.stop = True
    await task
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tools", nargs="+", default=["sleep", "spin", "stream", "pandas-small"])
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--rounds", type=int, default=3, help="repeats of every (batch, tool) cell")
    ap.add_argument("--pin", action="append", default=[], metavar="TOOL=CPU")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    pins = {name: int(cpu) for name, _, cpu in (p.partition("=") for p in a.pin)}
    out = ROOT / "results/interference" / (host() + (f"-{a.tag}" if a.tag else ""))
    out.mkdir(parents=True, exist_ok=True)

    alone = {name: statistics.median(run(name, pins)[0] for _ in range(3)) for name in a.tools}
    rows = []
    for r in range(a.rounds):  # rounds on the outside so drift is spread out
        for b in a.batch:
            with server(b, CTX + 4096, log=out / f"server_B{b}_r{r}.log") as url:
                rows += [{"round": r, **row} for row in asyncio.run(measure(url, b, a.tools, pins))]

    cards = pd.DataFrame(rows)
    cards["tool_wall_alone_s"] = cards.tool.map(alone)
    cards["tool_slowdown"] = cards.tool_wall_s / cards.tool_wall_paired_alone_s
    cards["decode_slowdown"] = cards.decode_tps_alone / cards.decode_tps_with_tool
    cards.to_csv(out / "cards.csv", index=False, float_format="%.3f")
    summary = (cards.groupby(["tool", "batch"], sort=False)[["tool_slowdown", "decode_slowdown"]]
               .agg(["median", "min", "max"]))
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(out / "cards_summary.csv", float_format="%.3f")
    print(summary.round(2).to_string())


if __name__ == "__main__":
    main()
