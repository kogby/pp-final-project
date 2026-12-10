"""Tool data cards: two-way interference between each tool and batched decode.

    uv run experiments/interference.py --tools sleep spin stream pandas --batch 1 4 \
        --rounds 3 --pin spin=17

For each decode batch size B, B "hog" agents decode continuously on llama-server.
We record the decode rate with no tool, then run each tool and record
  tool_slowdown   = tool wall under decode / tool wall alone
  decode_slowdown = decode tok/s alone / decode tok/s while the tool runs
Rounds are the outer loop (round, then batch, then tool), so drift spreads across
rounds. --pin TOOL=CPU runs that tool under `taskset -c CPU` (Linux only), so on
big.LITTLE chips like GB10 its alone and under-decode runs use the same core type.
Tools shorter than MIN_S (rg) repeat back to back in one shell loop, and `build` is
cleaned before each run, so every measurement does the same work and spans several
decode samples.
Writes results/interference/<host>[-tag]/cards.csv (one row per round and cell),
cards_summary.csv (median, min, max per tool and batch) and a figure.
"""

from __future__ import annotations

import argparse
import asyncio
import math
import platform
import resource
import shutil
import statistics
import subprocess
import time
from dataclasses import replace

import numpy as np
import pandas as pd

from agentsched.llm import Client, server
from agentsched.plot import SERIES, plt, save
from agentsched.profile import Profile, host, profile
from agentsched.toolsuite import TOOLS
from agentsched.traces import ROOT

CTX = 2048      # per-hog context
CHUNK = 16      # tokens per request, so rate samples are fine-grained


def parse_pins(specs: list[str]) -> dict[str, int]:
    """["spin=17"] -> {"spin": 17}."""
    pins = {}
    for s in specs:
        name, _, cpu = s.partition("=")
        if name not in TOOLS or not cpu.isdigit():
            raise ValueError(f"--pin wants TOOL=CPU with a known tool, got {s!r}")
        pins[name] = int(cpu)
    return pins


MIN_S = 4.0     # short tools (rg) repeat until one measurement lasts at least this long


def run(name: str, pins: dict[str, int], k: int | None = None) -> tuple[Profile, int]:
    """Run a tool k times back to back (k=None: enough runs to last MIN_S), resetting it
    before each run (cmake clean, so every build does the same work). Returns a Profile
    of the tool runs only and k.

    profile() polls every 50 ms, so a single run reads at least ~55 ms: rg takes ~15 ms on
    GB10 and would read ~4x too long, hiding its slowdown and diluting decode's. Short
    tools without a reset therefore repeat inside one sh loop under a single profile()."""
    t = TOOLS[name]
    cmd = argv(name, pins)

    def once() -> Profile:
        if t.reset:
            subprocess.run(t.reset, cwd=t.cwd, capture_output=True)
        return profile(cmd, t.cwd)

    if k is None:
        p = once()
        if p.wall_s >= MIN_S:
            return p, 1
        if t.reset:
            subprocess.run(t.reset, cwd=t.cwd, capture_output=True)
        t0 = time.perf_counter()        # size k from a run timed without polling
        subprocess.run(cmd, cwd=t.cwd, capture_output=True)
        k = math.ceil(MIN_S / (time.perf_counter() - t0))
    if k == 1 or t.reset:
        runs = [once() for _ in range(k)]
        top = max(runs, key=lambda p: p.wall_s)
        return replace(top, wall_s=sum(p.wall_s for p in runs)), k
    # psutil misses most ~15 ms children, so take CPU time from the reaped loop instead.
    c0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    p = profile(["sh", "-c", 'for _ in $(seq "$0"); do "$@" >/dev/null 2>&1; done',
                 str(k), *cmd], t.cwd)
    c1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    cpu = (c1.ru_utime - c0.ru_utime) + (c1.ru_stime - c0.ru_stime)
    return replace(p, cpu_s=cpu, cores=cpu / p.wall_s), k


def argv(name: str, pins: dict[str, int]) -> list[str]:
    """The tool's command, under taskset if it is pinned to a CPU."""
    cmd = TOOLS[name].cmd()
    return ["taskset", "-c", str(pins[name]), *cmd] if name in pins else cmd


class Hogs:
    """B agents decoding back to back; records (t_end, tokens, decode_ms) samples."""

    def __init__(self, url: str, b: int):
        self.c = Client(url)
        self.b = b
        self.samples: list[tuple[float, float, int]] = []
        self.stop = False
        self.go = asyncio.Event()   # cleared = paused
        self.go.set()
        self.inflight = 0

    async def _one(self, slot: int) -> None:
        rng = np.random.default_rng(slot)
        ctx = rng.integers(1000, 30000, CTX).tolist()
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
        """Aggregate decode tok/s in [t0, t1]; a request's tokens count in
        proportion to how much of it overlaps the window."""
        tok = sum(n * max(0.0, min(b, t1) - max(a, t0)) / (b - a)
                  for a, b, n in self.samples if b > a)
        return tok / (t1 - t0)

    async def warmed(self, per_agent: int = 2) -> None:
        """Wait until every hog finished its first prefill and a few decodes."""
        while len(self.samples) < self.b * (per_agent + 1):
            await asyncio.sleep(0.5)

    async def run(self) -> None:
        await asyncio.gather(*(self._one(i) for i in range(self.b)))
        await self.c.close()


async def measure(url: str, b: int, tools: list[str], warm: float, base: float,
                  pins: dict[str, int]) -> list[dict]:
    hogs = Hogs(url, b)
    task = asyncio.create_task(hogs.run())
    await hogs.warmed()
    await asyncio.sleep(warm)
    rows = []
    for name in tools:
        # Paired in time: tool alone, decode alone, tool + decode. Drift
        # (thermal throttling on fanless laptops) then cancels in the ratios.
        await hogs.pause()
        alone, k = await asyncio.to_thread(run, name, pins)
        hogs.go.set()
        await asyncio.sleep(1)
        b0 = time.perf_counter()
        await asyncio.sleep(base)
        r_alone = hogs.rate(b0, time.perf_counter())
        t0 = time.perf_counter()
        p, _ = await asyncio.to_thread(run, name, pins, k)
        t1 = time.perf_counter()
        # Decode alone again right after. On a fanless laptop decode drifts slower as it
        # heats, so the window before the tool reads fast and the one after reads slow;
        # their mean brackets the tool window (the sleep control then reads ~1.0).
        await asyncio.sleep(base)
        r_after = hogs.rate(t1, time.perf_counter())
        rows.append({"tool": name, "batch": b, "pin": pins.get(name, ""), "tool_wall_s": p.wall_s,
                     "tool_wall_paired_alone_s": alone.wall_s,
                     "decode_tps_alone": (r_alone + r_after) / 2,
                     "decode_tps_alone_before": r_alone, "decode_tps_alone_after": r_after,
                     "decode_tps_with_tool": hogs.rate(t0, t1)})
        print(rows[-1], flush=True)
    hogs.stop = True
    await task
    return rows


def summarize(cards: pd.DataFrame) -> pd.DataFrame:
    """Median, min and max of both slowdowns per (tool, batch) across rounds."""
    agg = {f"{c}_{f}": (c, f) for c in ("tool_slowdown", "decode_slowdown")
           for f in ("median", "min", "max")}
    return (cards.groupby(["tool", "batch"], sort=False)
            .agg(rounds=("round", "size"), decode_tps_alone_median=("decode_tps_alone", "median"),
                 **agg)
            .reset_index())


def figure(summary: pd.DataFrame, path) -> None:
    """Median per (tool, batch); with several rounds, bars span min to max."""
    rounds = summary.rounds.max()
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for (b, d), c in zip(summary.groupby("batch"), SERIES):
        x, y = d.tool_slowdown_median, d.decode_slowdown_median
        if rounds > 1:
            ax.errorbar(x, y, xerr=[x - d.tool_slowdown_min, d.tool_slowdown_max - x],
                        yerr=[y - d.decode_slowdown_min, d.decode_slowdown_max - y],
                        fmt="none", ecolor=c, elinewidth=1, capsize=2, alpha=0.6, zorder=2)
        ax.scatter(x, y, s=40, color=c, label=f"B={b} decoding",
                   edgecolor="white", linewidth=1.5, zorder=3)
        for r in d.itertuples():
            ax.annotate(r.tool, (r.tool_slowdown_median, r.decode_slowdown_median), xytext=(5, 3),
                        textcoords="offset points", fontsize=8)
    ax.axhline(1, color="#c3c2b7", lw=1)
    ax.axvline(1, color="#c3c2b7", lw=1)
    ax.set_xlabel("tool slowdown under decode (x)")
    ax.set_ylabel("decode slowdown under tool (x)")
    ax.set_title("Interference is two-way and asymmetric")
    ax.legend(title=f"median, bars min-max of {rounds} rounds" if rounds > 1 else None,
              title_fontsize=8)
    save(fig, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tools", nargs="+", default=["sleep", "spin", "stream", "pandas"])
    ap.add_argument("--batch", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--reps", type=int, default=3, help="alone runs per tool")
    ap.add_argument("--warm", type=float, default=3)
    ap.add_argument("--base", type=float, default=6, help="seconds of decode-only baseline")
    ap.add_argument("--rounds", type=int, default=1, help="repeats of every (batch, tool) cell")
    ap.add_argument("--pin", action="append", default=[], metavar="TOOL=CPU",
                    help="run TOOL under taskset -c CPU (Linux; repeatable)")
    ap.add_argument("--tag", default="", help="write to results/interference/<host>-<tag>")
    a = ap.parse_args()
    try:
        pins = parse_pins(a.pin)
    except ValueError as e:
        ap.error(str(e))
    if pins and (platform.system() != "Linux" or shutil.which("taskset") is None):
        ap.error("--pin needs Linux taskset")

    out = ROOT / "results/interference" / (host() + (f"-{a.tag}" if a.tag else ""))
    out.mkdir(parents=True, exist_ok=True)

    alone = {}
    for name in a.tools:
        ps = [run(name, pins)[0] for _ in range(a.reps)]
        alone[name] = {"tool_wall_alone_s": statistics.median(p.wall_s for p in ps),
                       "cores": statistics.median(p.cores for p in ps),
                       "peak_rss_mb": max(p.peak_rss_mb for p in ps)}
        print(name, [round(p.wall_s, 3) for p in ps], alone[name], flush=True)

    rows = []
    for r in range(a.rounds):
        for b in a.batch:
            print(f"== round {r} B={b}", flush=True)
            with server(b, CTX + 4096, log=out / f"server_B{b}_r{r}.log") as url:
                rows += [{"round": r, **row}
                         for row in asyncio.run(measure(url, b, a.tools, a.warm, a.base, pins))]

    cards = pd.DataFrame(rows)
    cards = cards.join(pd.DataFrame(alone).T, on="tool")
    cards["tool_slowdown"] = cards.tool_wall_s / cards.tool_wall_paired_alone_s
    cards["decode_slowdown"] = cards.decode_tps_alone / cards.decode_tps_with_tool
    cards.to_csv(out / "cards.csv", index=False, float_format="%.3f")
    print(cards.round(2).to_string(index=False))
    summary = summarize(cards)
    summary.to_csv(out / "cards_summary.csv", index=False, float_format="%.3f")
    print(summary.round(2).to_string(index=False))
    figure(summary, out / "cards.png")


if __name__ == "__main__":
    main()
