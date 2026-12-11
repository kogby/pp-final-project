"""Interference profiles: how much a tool and batched decode slow each other.

    uv run experiments/interference.py --tools sleep spin stream pandas-small --rounds 3
    uv run experiments/interference.py --tools grep compile build test --rounds 3 --tag real
    uv run experiments/interference.py --tools stream stream-4 stream-2 stream-1 --rounds 3 \
        --tag threadcap

For each batch size B, B agents decode continuously on llama-server. For each tool we
time it alone, measure decode alone, then run both together:
  tool_slowdown   = tool time with decode / tool time alone
  decode_slowdown = decode tokens/s alone / decode tokens/s while the tool runs
Decode alone is measured just before and just after the tool and averaged, so slow drift
(heat on a fanless laptop) cancels. Short tools repeat until one measurement lasts
MIN_S. --pin TOOL=CPU runs a tool under `taskset` (Linux), so on chips with two core
types the alone and loaded runs use the same kind of core.
Writes results/interference/<host>[-tag]/{cards.csv, cards_summary.csv}.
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

CTX = 2048      # context of each decoding agent
CHUNK = 16      # tokens per request, so decode-rate samples are fine-grained
MIN_S = 4.0     # short tools (rg) repeat until one measurement lasts this long
BASE_S = 6.0    # seconds of decode-only measurement before and after each tool


def run(name: str, pins: dict[str, int], k: int | None = None) -> tuple[float, int]:
    """Wall time of k back-to-back runs (k=None: enough runs to last MIN_S), and k."""
    t = TOOLS[name]
    cmd = t.cmd()
    if name in pins:
        cmd = ["taskset", "-c", str(pins[name]), *cmd]

    def once() -> float:
        if t.reset:         # e.g. cmake clean, so every build does the same work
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
    """B agents decoding back to back; records (start, end, tokens) per request."""

    def __init__(self, url: str, b: int):
        self.c, self.b = Client(url), b
        self.samples: list[tuple[float, float, int]] = []
        self.stop = False
        self.go = asyncio.Event()   # cleared = paused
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
        """Decode tokens/s in [t0, t1]; a request counts in proportion to its overlap."""
        tok = sum(n * max(0.0, min(b, t1) - max(a, t0)) / (b - a)
                  for a, b, n in self.samples if b > a)
        return tok / (t1 - t0)

    async def run(self) -> None:
        await asyncio.gather(*(self._one(i) for i in range(self.b)))
        await self.c.close()


async def measure(url: str, b: int, tools: list[str], pins: dict[str, int]) -> list[dict]:
    dec = Decoders(url, b)
    task = asyncio.create_task(dec.run())
    while len(dec.samples) < 3 * b:     # every agent has prefilled and decoded a little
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
    for r in range(a.rounds):           # rounds outermost, so drift spreads across them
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
