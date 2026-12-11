"""What the replay's mechanisms cost: chunked decode, and moving a KV cache out and back.

    uv run experiments/overheads.py

chunks   The replay decodes in chunks (32 tokens, 8 for background agents) so a policy
         can hold an agent between them. Each chunk is a separate request. For 1 and 3
         streams on a 2k-token cached context, decode 256 tokens per stream in one
         request or in chunks, and record the total tokens/s.
kv_copy  For each context length L on a 2-slot server: prefill L tokens (what Drop pays
         when the agent returns), save the slot to disk, restore it into the other slot,
         and check that the next request reuses the restored cache.
kv_stall Slot 1 streams a long decode while slot 0 saves and restores. Slot actions run
         on the server's main loop, so the longest gap between streamed tokens is how
         long every other agent freezes.
Writes results/overheads/<host>/{chunks,kv_copy,kv_stall}.csv.
"""

from __future__ import annotations

import asyncio
import json
import random
import statistics
import time

import httpx
import pandas as pd

from agentsched import ROOT, host
from agentsched.llm import SLOT_DIR, Client, server

CHUNK_CTX, CHUNK_OUT = 2048, 256
KV_CTX = [1024, 4096, 16384, 32768]


def fresh(rng: random.Random, n: int) -> list[int]:
    return [rng.randrange(1000, 30000) for _ in range(n)]


async def chunked(url: str, streams: int, chunk: int | None, seed: int) -> float:
    rng = random.Random(seed)
    cs = [Client(url) for _ in range(streams)]
    ctxs = [fresh(rng, CHUNK_CTX) for _ in range(streams)]
    await asyncio.gather(*(c.complete(x, 0, slot=i) for i, (c, x) in enumerate(zip(cs, ctxs))))

    async def one(c: Client, slot: int, toks: list[int]) -> None:
        left = CHUNK_OUT
        while left > 0:
            n = left if chunk is None else min(chunk, left)
            r = await c.complete(toks, n, slot=slot)
            toks = toks + (r["tokens"] or [1000] * n)
            left -= n

    t = time.perf_counter()
    await asyncio.gather(*(one(c, i, x) for i, (c, x) in enumerate(zip(cs, ctxs))))
    dt = time.perf_counter() - t
    for c in cs:
        await c.close()
    return streams * CHUNK_OUT / dt


async def kv_copy(c: Client, L: int, rep: int) -> dict:
    rng = random.Random(L * 1000 + rep)
    toks = fresh(rng, L)
    fname = f"kv_{L}_{rep}.bin"
    await c.slot_erase(0)
    await c.slot_erase(1)
    r = await c.complete(toks, 1, slot=0)
    t = time.perf_counter()
    s = await c.slot_save(0, fname)
    save_s = time.perf_counter() - t
    t = time.perf_counter()
    await c.slot_restore(1, fname)
    restore_s = time.perf_counter() - t
    chk = await c.complete(toks + fresh(rng, 16), 1, slot=1)
    (SLOT_DIR / fname).unlink(missing_ok=True)
    return {"ctx": L, "rep": rep, "bytes": s["bytes"], "prefill_ms": r["prefill_ms"],
            "save_wall_ms": save_s * 1000, "restore_warm_wall_ms": restore_s * 1000,
            "check_n_prefill": chk["n_prefill"]}


async def token_times(url: str, toks: list[int], n: int, slot: int) -> list[float]:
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


async def kv_stall(url: str, c: Client, L: int) -> list[dict]:
    rng = random.Random(L)
    await c.slot_erase(0)
    await c.slot_erase(1)
    await c.complete(fresh(rng, L), 1, slot=0)
    other = fresh(rng, 512)
    await c.complete(other, 1, slot=1)          # warm slot 1 so its stream is pure decode
    task = asyncio.create_task(token_times(url, other, 400, slot=1))
    await asyncio.sleep(3.0)
    events = []
    for action in ("save", "restore"):
        t0 = time.perf_counter()
        if action == "save":
            await c.slot_save(0, "stall.bin")
        else:
            await c.slot_erase(0)
            await c.slot_restore(0, "stall.bin")
        events.append((action, t0, time.perf_counter()))
        await asyncio.sleep(2.0)
    times = await task
    (SLOT_DIR / "stall.bin").unlink(missing_ok=True)
    gaps = [(b, (b - a) * 1000) for a, b in zip(times, times[1:])]
    base = statistics.median(g for _, g in gaps)
    return [{"ctx": L, "action": action, "action_ms": (t1 - t0) * 1000, "base_gap_ms": base,
             "max_gap_ms": max((g for tb, g in gaps if t0 <= tb <= t1 + 0.5), default=None)}
            for action, t0, t1 in events]


async def kv_bench(url: str, L: int) -> tuple[list[dict], list[dict]]:
    c = Client(url)
    try:
        copies = [await kv_copy(c, L, rep) for rep in range(3)]
        return copies, await kv_stall(url, c, L)
    finally:
        await c.close()


def main() -> None:
    out = ROOT / "results/overheads" / host()
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    with server(4, CHUNK_CTX + CHUNK_OUT + 64, log=out / "server_chunks.log") as url:
        for rep in range(3):
            for b in (1, 3):
                for chunk in (None, 32, 8):
                    tps = asyncio.run(chunked(url, b, chunk, seed=rep * 10 + b))
                    rows.append({"rep": rep, "streams": b, "chunk": chunk or 0, "tok_s": tps})
    d = pd.DataFrame(rows)
    d.to_csv(out / "chunks.csv", index=False)
    m = d.groupby(["streams", "chunk"]).tok_s.median().unstack()
    print("decode rate relative to one request:\n", m.div(m[0], axis=0).round(3).to_string())

    copies, stalls = [], []
    for L in KV_CTX:
        with server(2, L + 1024, slot_save_path=SLOT_DIR, log=out / f"server_kv_{L}.log") as url:
            c, s = asyncio.run(kv_bench(url, L))
        copies += c
        stalls += s
    pd.DataFrame(copies).to_csv(out / "kv_copy.csv", index=False)
    pd.DataFrame(stalls).to_csv(out / "kv_stall.csv", index=False)
    print(pd.DataFrame(copies).groupby("ctx").median(numeric_only=True).round(1).to_string())
    print(pd.DataFrame(stalls).round(1).to_string(index=False))


if __name__ == "__main__":
    main()
