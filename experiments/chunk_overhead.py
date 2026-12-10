"""What does decoding in chunks cost? (milestone concern: chunked decode overhead)

    caffeinate -i uv run experiments/chunk_overhead.py

The replay decodes in chunks so a policy can pause an agent between them: 32 tokens by
default, 8 for background agents in the foreground policies. Each chunk is a separate
HTTP request that re-sends the context (cached on the server). For B concurrent streams
on a 2k cached context, decode 256 tokens per stream as one request or in chunks, and
report aggregate tokens/s. Writes results/chunk_overhead/<host>/runs.csv.
"""

from __future__ import annotations

import asyncio
import random
import time

import pandas as pd

from agentsched.llm import Client, server
from agentsched.profile import host
from agentsched.traces import ROOT

CTX, OUT = 2048, 256


async def stream(c: Client, slot: int, ctx: list[int], chunk: int | None) -> None:
    left, toks = OUT, list(ctx)
    while left > 0:
        n = left if chunk is None else min(chunk, left)
        r = await c.complete(toks, n, slot=slot)
        toks += r["tokens"] or [1000] * n
        left -= n


async def trial(url: str, b: int, chunk: int | None, seed: int) -> float:
    rng = random.Random(seed)
    cs = [Client(url) for _ in range(b)]
    ctxs = [[rng.randrange(1000, 30000) for _ in range(CTX)] for _ in range(b)]
    await asyncio.gather(*(c.complete(x, 0, slot=i) for i, (c, x) in enumerate(zip(cs, ctxs))))
    t = time.perf_counter()
    await asyncio.gather(*(stream(c, i, x, chunk) for i, (c, x) in enumerate(zip(cs, ctxs))))
    dt = time.perf_counter() - t
    for c in cs:
        await c.close()
    return b * OUT / dt


def main() -> None:
    out = ROOT / "results/chunk_overhead" / host()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with server(4, CTX + OUT + 64, log=out / "server.log") as url:
        for rep in range(3):
            for b in (1, 3):
                for chunk in (None, 32, 8):
                    tps = asyncio.run(trial(url, b, chunk, seed=rep * 10 + b))
                    rows.append({"rep": rep, "streams": b, "chunk": chunk or 0, "tok_s": tps})
                    print(rows[-1], flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(out / "runs.csv", index=False)
    m = d.groupby(["streams", "chunk"]).tok_s.median().unstack()
    print((m.div(m[0], axis=0)).round(3).to_string())


if __name__ == "__main__":
    main()
