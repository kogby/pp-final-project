"""One interactive agent plus background agents: how much background work is free?

    caffeinate -i uv run experiments/foreground.py --seed 0 --tag fg2-r0

The interactive agent (agent 0) replays its requests while background agents repeat
theirs until it finishes. It first replays them alone, which gives its latency baseline
and the token rates used to count work. Work is measured in seconds of running alone:
tokens at the solo rates plus recorded tool time. Requests are picked with the M4 model
speed on every machine, so every machine replays the same requests.
Writes results/foreground/<host>[-tag]/{config.json, summary.csv, log_<policy>_bg<k>.csv}.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict, replace

import pandas as pd

from agentsched import ROOT, host
from agentsched import workloads
from agentsched.llm import server
from agentsched.replay import HEAVY_TOOLS, POLICIES, TOOL_NAMES, Policy, Shape, build_requests, \
    replay
from agentsched.toolsuite import calibrate
from agentsched.traces import load_steps

FG_WHERE = "stratum == 'balanced' and steps <= 15"
BG_WHERE = "stratum in ['balanced', 'tool-bound'] and steps <= 15"


def work_s(log: pd.DataFrame, rates: dict) -> float:
    llm = log[log.kind.isin(["prefill", "decode"])]
    tools = log[log.kind == "tool"]
    return (llm.n_prefill.sum() / rates["prefill_tps"] + llm.n_decode.sum() / rates["decode_tps"]
            + (tools.dur_s.sum() if "dur_s" in tools else 0.0))


def summary(log: pd.DataFrame, rates: dict) -> dict:
    req = log[(log.kind == "request") & (log.agent == 0)]
    lat = req.t1 - req.t0
    span = req.t1.max()
    bg = log[log.agent != 0]
    fg_work, bg_work = work_s(log[log.agent == 0], rates), work_s(bg, rates)
    return {"fg_requests": len(req), "fg_latency_mean_s": lat.mean(),
            "fg_latency_max_s": lat.max(), "fg_span_s": span, "bg_work_s": bg_work,
            "bg_work_per_s": bg_work / span, "total_work_per_s": (fg_work + bg_work) / span,
            "bg_heavy_tools_done": int(bg[bg.kind == "tool"].tool.isin(HEAVY_TOOLS).sum()),
            "bg_requests_done": int((bg.kind == "request").sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bg", type=int, default=3, help="background agents")
    ap.add_argument("--policies", nargs="+", choices=list(POLICIES),
                    default=["naive", "fg-lane", "fg-busy-50", "fg-busy-25", "fg-gang-50",
                             "fg-lane-protect"])
    ap.add_argument("--fg-reqs", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0, help="picks the replayed requests")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    out = ROOT / "results/foreground" / (host() + (f"-{a.tag}" if a.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    steps = load_steps()
    feats = workloads.features(steps, workloads.M4)
    fg_ids = workloads.sample(feats, a.fg_reqs, FG_WHERE, a.seed)
    bg_ids = workloads.sample(feats, 2 * a.bg, BG_WHERE, a.seed + 1, by_time=True)
    shape = Shape(ctx_cap=a.ctx, max_tool_s=30, max_out=192, max_new=min(2048, a.ctx // 4),
                  system_tokens=min(2048, a.ctx // 4), max_gap_s=10)
    tool_s = calibrate(TOOL_NAMES)
    fg = build_requests(steps, fg_ids, tool_s, shape, a.seed)
    bgs = build_requests(steps, bg_ids, tool_s, replace(shape, max_gap_s=0), a.seed + 1)
    (out / "config.json").write_text(json.dumps(
        {"args": vars(a), "fg_ids": fg_ids, "bg_ids": bg_ids, "shape": asdict(shape)}, indent=1))

    with server(1, a.ctx, log=out / "server_alone.log") as url:
        alone = asyncio.run(replay(url, [fg], Policy(), shape))
    alone.to_csv(out / "log_alone.csv", index=False)
    llm = alone[alone.kind.isin(["prefill", "decode"])]
    rates = {"prefill_tps": llm.n_prefill.sum() / (llm.prefill_ms.sum() / 1000),
             "decode_tps": llm.n_decode.sum() / (llm.decode_ms.sum() / 1000)}
    rows = [{"policy": "alone", "bg": 0, **summary(alone, rates)}]

    agents = [fg] + [bgs[2 * i:2 * i + 2] for i in range(a.bg)]
    for p in a.policies:
        with server(a.bg + 1, a.ctx, log=out / f"server_{p}_bg{a.bg}.log") as url:
            log = asyncio.run(replay(url, agents, POLICIES[p](), shape, background=True))
        log.to_csv(out / f"log_{p}_bg{a.bg}.csv", index=False)
        rows.append({"policy": p, "bg": a.bg, **summary(log, rates)})
        print(rows[-1], flush=True)

    d = pd.DataFrame(rows)
    d["fg_slowdown"] = d.fg_latency_mean_s / rows[0]["fg_latency_mean_s"]
    d.to_csv(out / "summary.csv", index=False, float_format="%.3f")
    print(d.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
