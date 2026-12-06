"""E1: cost of moving one agent's KV cache to SSD and back, vs recomputing it.

    uv run experiments/offload_bench.py --ctx 1024 4096 16384 32768 --reps 3 [--purge]

One 2-slot llama-server per context length L. Each rep, on fresh random tokens:
  prefill  L tokens into an empty slot 0     -> what Drop pays when the agent returns
  save     slot 0 to data/slots/             -> save_ms, bytes on disk
  restore  into slot 1 (the file is likely still in the page cache: "warm")
  cold     with --purge: drop the OS file cache (`purge` on macOS, drop_caches on
           Linux; run `sudo -v` first), then restore again
  check    next request on slot 1 must reuse the restored prefix (n_prefill small)
Then the stall: slot 1 streams a long decode while slot 0 saves and restores. Slot
actions run on the server's main loop, so the longest gap between streamed tokens
is how long every other agent freezes.

Writes results/offload/<host>/{e1.csv, e1_stall.csv, e1.png}.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import platform
import random
import statistics
import subprocess
import time

import httpx
import pandas as pd

from agentsched.llm import MODEL, SLOT_DIR, Client, server
from agentsched.plot import SERIES, plt, save
from agentsched.profile import host
from agentsched.traces import ROOT

OUT = ROOT / "results/offload"


def fresh(rng: random.Random, n: int) -> list[int]:
    return [rng.randrange(1000, 30000) for _ in range(n)]


def purge() -> bool:
    """Drop the OS file cache so the next restore reads from SSD (needs sudo without a prompt)."""
    if platform.system() == "Darwin":
        cmd = ["sudo", "-n", "purge"]
    else:
        cmd = ["sudo", "-n", "sh", "-c", "sync; echo 3 > /proc/sys/vm/drop_caches"]
    return subprocess.run(cmd, capture_output=True).returncode == 0


async def one_rep(c: Client, L: int, rep: int, do_purge: bool) -> dict:
    rng = random.Random(L * 1000 + rep)
    toks = fresh(rng, L)
    fname = f"e1_{L}_{rep}.bin"
    await c.slot_erase(0)
    await c.slot_erase(1)

    t = time.perf_counter()
    r = await c.complete(toks, 1, slot=0)
    prefill_wall = time.perf_counter() - t
    assert r["n_cached"] == 0, r

    t = time.perf_counter()
    s = await c.slot_save(0, fname)
    save_wall = time.perf_counter() - t

    t = time.perf_counter()
    w = await c.slot_restore(1, fname)
    restore_wall = time.perf_counter() - t

    row = {"ctx": L, "rep": rep, "n_tokens": s["n_tokens"], "bytes": s["bytes"],
           "prefill_ms": r["prefill_ms"], "prefill_wall_ms": prefill_wall * 1000,
           "save_ms": s["ms"], "save_wall_ms": save_wall * 1000,
           "restore_warm_ms": w["ms"], "restore_warm_wall_ms": restore_wall * 1000}

    if do_purge:
        await c.slot_erase(1)
        if purge():
            t = time.perf_counter()
            cold = await c.slot_restore(1, fname)
            row["restore_cold_ms"] = cold["ms"]
            row["restore_cold_wall_ms"] = (time.perf_counter() - t) * 1000
        else:
            print("  purge failed (run `sudo -v` first); skipping cold restore")

    # The restored slot must serve the next step from cache.
    chk = await c.complete(toks + fresh(rng, 16), 1, slot=1)
    row["check_n_cached"] = chk["n_cached"]
    row["check_n_prefill"] = chk["n_prefill"]
    (SLOT_DIR / fname).unlink(missing_ok=True)
    return row


async def stream_gaps(url: str, toks: list[int], n: int, slot: int) -> list[float]:
    """Arrival time of each streamed token of one decode."""
    times = []
    body = {"prompt": toks, "n_predict": n, "ignore_eos": True, "temperature": 0.0,
            "cache_prompt": True, "id_slot": slot, "stream": True,
            "samplers": ["top_k"], "top_k": 1}
    async with httpx.AsyncClient(base_url=url, timeout=None) as h:
        async with h.stream("POST", "/completion", json=body) as resp:
            async for line in resp.aiter_lines():
                if line.startswith("data: "):
                    times.append(time.perf_counter())
                    if json.loads(line[6:]).get("stop"):
                        break
    return times


async def stall(url: str, c: Client, L: int) -> list[dict]:
    """Slot 1 decodes a stream; slot 0 (holding L tokens) saves then restores mid-stream."""
    rng = random.Random(L)
    await c.slot_erase(0)
    await c.slot_erase(1)
    await c.complete(fresh(rng, L), 1, slot=0)
    other = fresh(rng, 512)
    await c.complete(other, 1, slot=1)           # warm slot 1 so the stream is pure decode

    task = asyncio.create_task(stream_gaps(url, other, 400, slot=1))
    await asyncio.sleep(3.0)
    events = []
    for action in ("save", "restore"):
        t0 = time.perf_counter()
        if action == "save":
            await c.slot_save(0, "e1_stall.bin")
        else:
            await c.slot_erase(0)
            await c.slot_restore(0, "e1_stall.bin")
        events.append((action, t0, time.perf_counter()))
        await asyncio.sleep(2.0)
    times = await task
    (SLOT_DIR / "e1_stall.bin").unlink(missing_ok=True)

    gaps = [(b, (b - a) * 1000) for a, b in zip(times, times[1:])]
    base = statistics.median(g for _, g in gaps)
    rows = []
    for action, t0, t1 in events:
        # Gaps whose closing token arrived during or just after the action.
        inside = [g for tb, g in gaps if t0 <= tb <= t1 + 0.5]
        rows.append({"ctx": L, "action": action, "action_ms": (t1 - t0) * 1000,
                     "base_gap_ms": base, "max_gap_ms": max(inside, default=float("nan"))})
    return rows


async def bench(url: str, L: int, reps: int, do_purge: bool):
    c = Client(url)
    rows = []
    try:
        for rep in range(reps):
            row = await one_rep(c, L, rep, do_purge)
            print({k: round(v, 1) if isinstance(v, float) else v for k, v in row.items()},
                  flush=True)
            rows.append(row)
        st = await stall(url, c, L)
        for r in st:
            print({k: round(v, 1) if isinstance(v, float) else v for k, v in r.items()},
                  flush=True)
    finally:
        await c.close()
    return rows, st


def ticks(ax, ctx) -> None:
    ax.set_xscale("log", base=2)
    ax.set_xticks(ctx / 1024, [f"{c // 1024}k" for c in ctx])
    ax.minorticks_off()


def figure(df: pd.DataFrame, tag: str) -> None:
    g = df.groupby("ctx").median(numeric_only=True)
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    ax = axes[0]
    cols = [("prefill_ms", "re-prefill (Drop)"), ("save_ms", "save"),
            ("restore_warm_ms", "restore, page cache"), ("restore_cold_ms", "restore, SSD")]
    for (col, label), color in zip(cols, SERIES):
        if col in g:
            ax.plot(g.index / 1024, g[col] / 1000, "o-", color=color, label=label)
    ticks(ax, g.index)
    ax.set_yscale("log")
    ax.set_xlabel("context (k tokens)")
    ax.set_ylabel("seconds")
    ax.set_title("Recompute vs move one agent's KV")
    ax.legend()
    ax = axes[1]
    ax.plot(g.index / 1024, g.bytes / g.save_ms / 1e6, "o-", color=SERIES[1], label="save")
    ax.plot(g.index / 1024, g.bytes / g.restore_warm_ms / 1e6, "o-", color=SERIES[2],
            label="restore, page cache")
    if "restore_cold_ms" in g:
        ax.plot(g.index / 1024, g.bytes / g.restore_cold_ms / 1e6, "o-", color=SERIES[3],
                label="restore, SSD")
    ticks(ax, g.index)
    ax.set_xlabel("context (k tokens)")
    ax.set_ylabel("GB/s")
    ax.set_title("Effective transfer rate")
    ax.set_ylim(0, None)
    ax.legend()
    save(fig, OUT / tag / "e1.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, nargs="+", default=[1024, 4096, 16384, 32768])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--purge", action="store_true", help="also time a cold restore (sudo -n)")
    ap.add_argument("--cache-type", default="f16", help="KV cache type, e.g. f16 or q8_0")
    ap.add_argument("--tag", default="")
    ap.add_argument("--plot-only", action="store_true", help="redraw e1.png from e1.csv")
    a = ap.parse_args()

    tag = host() + (f"-{a.tag}" if a.tag else "")
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    if a.plot_only:
        figure(pd.read_csv(out / "e1.csv"), tag)
        return
    extra = ("-ctk", a.cache_type, "-ctv", a.cache_type)
    rows, stalls = [], []
    for L in a.ctx:
        print(f"== ctx {L}", flush=True)
        with server(2, L + 1024, slot_save_path=SLOT_DIR, extra=extra,
                    log=out / f"server_e1_{L}.log") as url:
            r, s = asyncio.run(bench(url, L, a.reps, a.purge))
        rows += r
        stalls += s
        df = pd.DataFrame(rows).assign(cache_type=a.cache_type, model=MODEL.name)
        df.to_csv(out / "e1.csv", index=False)
        pd.DataFrame(stalls).to_csv(out / "e1_stall.csv", index=False)

    g = df.groupby("ctx").median(numeric_only=True)
    g["recompute_over_restore"] = g.prefill_ms / g.restore_warm_ms
    g["breakeven_s"] = (g.save_ms + g.restore_warm_ms) / 1000
    print(g[["bytes", "prefill_ms", "save_ms", "restore_warm_ms", "recompute_over_restore", "breakeven_s",
             "check_n_prefill"]].round(1).to_string())
    figure(df, tag)


if __name__ == "__main__":
    main()
