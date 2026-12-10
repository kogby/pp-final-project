"""One interactive agent plus background agents: how much background work is free?

    caffeinate -i uv run experiments/foreground.py --bg 3 --policies naive fg-lane fg-busy-25

A developer waits on one foreground agent while background agents (subagents, CI
fixers, batch refactors) use the machine. Throughput favors running everything at
once, but the foreground's latency is what the developer feels. Policies are the
agentsched.replay.foreground() variants: all give the foreground LLM priority and differ
in how much background LLM work may run while the foreground runs a heavy tool.
The foreground replays the same session alone first (its latency baseline and the
solo token rates used to count work in solo-seconds). Requests are picked with the M4
rates on every machine, so all machines replay the same requests.
Writes results/foreground/<host>[-tag]/{summary.csv, log_<policy>_bg<k>.csv, frontier.png}.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict

import pandas as pd

from agentsched import workloads
from agentsched.llm import server
from agentsched.plot import SERIES, plt, save
from agentsched.profile import host
from agentsched.replay import (HEAVY_TOOLS, POLICIES, TOOLMIX, Policy, Shape, build_requests,
                               replay)
from agentsched.toolsuite import calibrate
from agentsched.traces import ROOT, load_steps


def work_s(log: pd.DataFrame, rates: dict) -> float:
    """Completed work in solo-seconds: tokens at solo rates plus recorded tool time."""
    llm = log[log.kind.isin(["prefill", "decode"])]
    tools = log[log.kind == "tool"]
    return (llm.n_prefill.sum() / rates["prefill_tps"] + llm.n_decode.sum() / rates["decode_tps"]
            + (tools.dur_s.sum() if "dur_s" in tools else 0.0))


def fg_bg_summary(log: pd.DataFrame, rates: dict) -> dict:
    req = log[(log.kind == "request") & (log.agent == 0)]
    lat = req.t1 - req.t0
    span = req.t1.max()
    bg = log[log.agent != 0]
    fg_work, bg_work = work_s(log[log.agent == 0], rates), work_s(bg, rates)
    tools = bg[bg.kind == "tool"]
    return {"fg_requests": len(req), "fg_latency_mean_s": lat.mean(), "fg_latency_max_s": lat.max(),
            "fg_span_s": span, "bg_work_s": bg_work, "bg_work_per_s": bg_work / span,
            "total_work_per_s": (fg_work + bg_work) / span,
            "bg_heavy_tools_done": int(tools.tool.isin(HEAVY_TOOLS).sum()),
            "bg_requests_done": int(((log.kind == "request") & (log.agent != 0)).sum())}


def solo_rates(log: pd.DataFrame) -> dict:
    llm = log[log.kind.isin(["prefill", "decode"])]
    return {"prefill_tps": llm.n_prefill.sum() / (llm.prefill_ms.sum() / 1000),
            "decode_tps": llm.n_decode.sum() / (llm.decode_ms.sum() / 1000)}


def figure(d: pd.DataFrame, path) -> None:
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for (k, g), c in zip(d[d.policy != "alone"].groupby("bg"), SERIES):
        ax.plot(g.bg_work_per_s, g.fg_slowdown, "o", color=c, label=f"{k} background agents")
        for r in g.itertuples():
            ax.annotate(r.policy, (r.bg_work_per_s, r.fg_slowdown), xytext=(5, 3),
                        textcoords="offset points", fontsize=8)
    ax.axhline(1, color="#c3c2b7", lw=1)
    ax.set_xlabel("background progress (solo agent-seconds per second)")
    ax.set_ylabel("foreground latency vs alone (x)")
    ax.set_title("Foreground latency vs background work")
    ax.legend()
    save(fig, path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bg", type=int, nargs="+", default=[3])
    ap.add_argument("--policies", nargs="+", default=["naive", "fg-lane", "fg-busy-50", "fg-busy-25", "fg-gang-50",
                             "fg-lane-protect"])
    ap.add_argument("--fg-reqs", type=int, default=3)
    ap.add_argument("--fg-where", default="stratum == 'balanced' and steps <= 15")
    ap.add_argument("--bg-where", default="stratum in ['balanced', 'tool-bound'] and steps <= 15")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--max-out", type=int, default=256)
    ap.add_argument("--max-tool-s", type=float, default=60)
    ap.add_argument("--gap-cap", type=float, default=30, help="foreground think time between requests")
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    out = ROOT / "results/foreground" / (host() + (f"-{a.tag}" if a.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    steps = load_steps()
    feats = workloads.features(steps, workloads.M4)   # same requests on every machine
    fg_ids = workloads.sample(feats, a.fg_reqs, a.fg_where, a.seed)
    bg_ids = workloads.sample(feats, 2 * max(a.bg), a.bg_where, a.seed + 1, by_time=True)
    shape = Shape(ctx_cap=a.ctx, max_tool_s=a.max_tool_s, max_out=a.max_out,
                  max_new=min(2048, a.ctx // 4), system_tokens=min(2048, a.ctx // 4),
                  max_gap_s=a.gap_cap)
    tool_s = calibrate({t for v in TOOLMIX["synthetic"].values() for t in v})
    fg = build_requests(steps, fg_ids, tool_s, shape, "synthetic", a.seed)
    bgs = build_requests(steps, bg_ids, tool_s, Shape(**{**asdict(shape), "max_gap_s": 0}),
                         "synthetic", a.seed + 1)
    (out / "config.json").write_text(json.dumps({"args": vars(a), "fg_ids": fg_ids, "bg_ids": bg_ids,
                                                 "shape": asdict(shape)}, indent=1))

    with server(1, a.ctx, log=out / "server_alone.log") as url:
        alone = asyncio.run(replay(url, [fg], Policy(), shape, a.chunk))
    alone.to_csv(out / "log_alone.csv", index=False)
    rates = solo_rates(alone)
    base = fg_bg_summary(alone, rates)
    rows = [{"policy": "alone", "bg": 0, **base}]
    print(rows[-1], flush=True)

    for k in a.bg:
        agents = [fg] + [bgs[2 * i:2 * i + 2] for i in range(k)]
        for p in a.policies:
            with server(k + 1, a.ctx, log=out / f"server_{p}_bg{k}.log") as url:
                log = asyncio.run(replay(url, agents, POLICIES[p](), shape, a.chunk,
                                         background=True))
            log.to_csv(out / f"log_{p}_bg{k}.csv", index=False)
            rows.append({"policy": p, "bg": k, **fg_bg_summary(log, rates)})
            print(rows[-1], flush=True)
            pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)

    d = pd.DataFrame(rows)
    d["fg_slowdown"] = d.fg_latency_mean_s / base["fg_latency_mean_s"]
    d.to_csv(out / "summary.csv", index=False, float_format="%.3f")
    print(d.round(2).to_string(index=False))
    figure(d, out / "frontier.png")


if __name__ == "__main__":
    main()
