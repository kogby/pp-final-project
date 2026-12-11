"""Equal agents sharing one machine: sweep the number of agents under each policy.

    uv run experiments/scaling.py --n 1 2 4 8 12 --policies naive stagger selective \
        --tag nsweep
    uv run experiments/scaling.py --ctx 32768 --slots 2 --n 2 3 4 6 \
        --offload resident drop lru tool oracle --human-cap 120 --gap-cap 120 --tag e3-tool120

Every agent replays the same requests at every N and policy, so runs are comparable.
First one agent replays all requests back to back ("solo"), which gives each request's
time alone. Each run then records throughput, p95 request time and each request's
slowdown (time with N agents / time alone).

With --slots S, the server holds at most S agents' KV caches, and N > S agents share
them under each --offload mode (agentsched.replay.SlotPool). Logs are then named
log_<policy>_<offload>_S<s>_N<n>.csv. With N <= S every mode behaves like resident.
Writes results/scaling/<host>[-tag]/{config.json, summary.csv, slowdown.csv, log_*.csv}.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict

import pandas as pd

from agentsched import ROOT, host
from agentsched.llm import SLOT_DIR, server
from agentsched.replay import POLICIES, TOOL_NAMES, Policy, Shape, SlotPool, build_requests, \
    replay, sample_requests, summarize, tokens_match
from agentsched.toolsuite import calibrate
from agentsched.traces import load_steps

KINDS = ["decode", "prefill", "tool", "wait"]


def slowdown(log: pd.DataFrame, alone: pd.Series) -> dict:
    """Per-request slowdown against the solo run, and where a request's time went."""
    req = log[log.kind == "request"]
    s = (req.t1 - req.t0) / req.rid.map(alone)
    per = (log.t1 - log.t0).groupby(log.kind).sum() / len(req)
    return {"slowdown_median": s.median(), "slowdown_p90": s.quantile(0.9),
            **{f"{k}_s_per_request": per.get(k, 0.0) for k in KINDS}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--policies", nargs="+", default=["naive"], choices=list(POLICIES))
    ap.add_argument("--reqs", type=int, default=2, help="requests per agent")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--max-tool-s", type=float, default=120.0)
    ap.add_argument("--human-cap", type=float, default=120.0,
                    help="replay human waits up to this many seconds")
    ap.add_argument("--gap-cap", type=float, default=120.0,
                    help="replay gaps between a session's requests up to this many seconds")
    ap.add_argument("--slots", type=int, default=None, help="KV caches the server can hold")
    ap.add_argument("--offload", nargs="+", default=["resident"], choices=SlotPool.MODES)
    ap.add_argument("--seed", type=int, default=0, help="picks the replayed requests")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    out = ROOT / "results/scaling" / (host() + (f"-{a.tag}" if a.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    shape = Shape(ctx_cap=a.ctx, max_tool_s=a.max_tool_s, max_new=min(2048, a.ctx // 4),
                  system_tokens=min(2048, a.ctx // 4), max_human_s=a.human_cap,
                  max_gap_s=a.gap_cap)
    steps = load_steps()
    rids = [int(r) for r in sample_requests(steps, max(a.n) * a.reqs, seed=a.seed)]
    tool_s = calibrate(TOOL_NAMES)
    reqs = build_requests(steps, rids, tool_s, shape, a.seed)
    per_agent = [reqs[i * a.reqs:(i + 1) * a.reqs] for i in range(max(a.n))]
    (out / "config.json").write_text(json.dumps(
        {"args": vars(a), "shape": asdict(shape), "request_ids": rids,
         "tool_s": {k: asdict(v) for k, v in tool_s.items()}}, indent=1))

    with server(1, a.ctx, log=out / "server_solo.log") as url:
        solo = asyncio.run(replay(url, [reqs], Policy(), shape))
    solo.to_csv(out / "log_solo.csv", index=False)
    sreq = solo[solo.kind == "request"].set_index("rid")
    alone = sreq.t1 - sreq.t0
    rows, slow = [], []
    for n in a.n:   # the no-contention reference: each request at its solo time
        act = alone[[r.rid for agent in per_agent[:n] for r in agent]]
        rows.append({"policy": "ideal", "agents": n, "requests": len(act),
                     "throughput_rpm": n * 60 / alone.mean(),
                     "active_p50_s": act.median(), "active_p95_s": act.quantile(0.95)})

    for n in a.n:
        slots = min(a.slots or n, n)
        for p in a.policies:
            for mode in a.offload if slots < n else ["resident"]:
                name = f"{p}_N{n}" if a.slots is None else f"{p}_{mode}_S{slots}_N{n}"
                save_path = SLOT_DIR if mode in ("lru", "tool", "oracle") else None
                with server(slots, a.ctx, log=out / f"server_{name}.log",
                            slot_save_path=save_path) as url:
                    log = asyncio.run(replay(url, per_agent[:n], POLICIES[p](), shape,
                                             n_slots=slots, offload=mode))
                log.to_csv(out / f"log_{name}.csv", index=False)
                rows.append({"policy": p, "offload": mode, "slots": slots, **summarize(log),
                             "tokens_match_solo": tokens_match(solo, log)})
                slow.append({"policy": p, "offload": mode, "N": n, **slowdown(log, alone)})
                print(rows[-1], flush=True)
                pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
                pd.DataFrame(slow).to_csv(out / "slowdown.csv", index=False, float_format="%.3f")
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
