"""Sweep the number of concurrent agents N under each policy.

    uv run experiments/scaling.py --n 1 2 4 --policies naive stagger --reqs 2

Every agent a replays the same request list at every N and policy, so runs are
comparable. "Ideal" comes from one Solo pass over all agents' requests: each
request's isolated active time, with throughput N x solo throughput.
Writes results/scaling/<host>/{summary.csv, log_<policy>_N<n>.csv}.

Oversubscription (E3): fix the KV budget at S slots and run N > S agents under
each offload mode (agentsched.replay.SlotPool), e.g.

    uv run experiments/scaling.py --ctx 32768 --slots 2 --n 2 3 4 6 \
        --offload resident drop lru tool oracle --human-cap 120 --gap-cap 120 --tag e3

Logs are then named log_<policy>_<offload>_S<s>_N<n>.csv. With N <= S every mode
behaves like resident, so only resident runs.

Workload selection (agentsched.workloads): --where picks requests from a stratum
(chat, llm-bound, balanced, tool-bound) or any query over request features, e.g.
--where "tool_share > 0.3 and steps <= 20"; --by-time samples in proportion to active
time; --synth bootstraps new requests from the matching steps, optionally rescaled to
--tool-share. Without these flags the original sampler (tools >= 1, <= --max-steps) runs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict

import pandas as pd

from agentsched.llm import SLOT_DIR, server
from agentsched.profile import host
from agentsched import workloads
from agentsched.replay import POLICIES, TOOLMIX, Policy, Shape, SlotPool, build_requests, \
    replay, sample_requests, summarize, tokens_match
from agentsched.toolsuite import calibrate
from agentsched.traces import ROOT, load_steps


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--policies", nargs="+", default=["naive", "stagger"])
    ap.add_argument("--reqs", type=int, default=2, help="requests per agent")
    ap.add_argument("--mix", default="synthetic", choices=list(TOOLMIX))
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--max-tool-s", type=float, default=30.0)
    ap.add_argument("--max-out", type=int, default=512, help="cap on decoded tokens per step")
    ap.add_argument("--max-steps", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-ideal", action="store_true")
    ap.add_argument("--slots", type=int, default=None,
                    help="KV budget in slots (default: one per agent, no offloading)")
    ap.add_argument("--offload", nargs="+", default=["resident"], choices=SlotPool.MODES)
    ap.add_argument("--tau", type=float, default=2.0, help="offload threshold, seconds")
    ap.add_argument("--human-cap", type=float, default=0.0,
                    help="replay human waits up to this many seconds (0 = drop them)")
    ap.add_argument("--gap-cap", type=float, default=0.0,
                    help="replay gaps between a session's requests up to this many seconds")
    ap.add_argument("--cache-ram", type=int, default=0, help="llama-server RAM prompt cache, MiB")
    ap.add_argument("--tag", default="", help="suffix for the output directory")
    ap.add_argument("--where", default=None, help="stratum name or query over request features")
    ap.add_argument("--by-time", action="store_true", help="sample in proportion to active time")
    ap.add_argument("--max-active-s", type=float, default=None,
                    help="skip requests longer than this (seconds of LLM + tool time)")
    ap.add_argument("--synth", action="store_true", help="bootstrap synthetic requests")
    ap.add_argument("--tool-share", type=float, default=None,
                    help="with --synth: rescale machine-tool time to this share of active time")
    a = ap.parse_args()

    out = ROOT / "results/scaling" / (host() + (f"-{a.tag}" if a.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    shape = Shape(ctx_cap=a.ctx, max_tool_s=a.max_tool_s, max_out=a.max_out,
                  max_new=min(2048, a.ctx // 4), system_tokens=min(2048, a.ctx // 4),
                  max_human_s=a.human_cap, max_gap_s=a.gap_cap)
    nmax = max(a.n)

    steps = load_steps()
    if a.where or a.by_time or a.synth or a.max_active_s:
        feats = workloads.features(steps)
        if a.synth:
            syn = workloads.synthesize(steps, feats, nmax * a.reqs, a.where, a.seed,
                                       tool_share=a.tool_share, max_steps=a.max_steps)
            steps = pd.concat([steps, syn], ignore_index=True)
            rids = sorted(syn.request_id.unique(), reverse=True)
        else:
            rids = workloads.sample(feats, nmax * a.reqs, a.where, a.seed, a.max_active_s,
                                    a.by_time)
    else:
        rids = sample_requests(steps, nmax * a.reqs, seed=a.seed, max_steps=a.max_steps)
    rids = [int(r) for r in rids]
    names = {t for v in TOOLMIX[a.mix].values() for t in v}
    tool_s = calibrate(names)
    reqs = build_requests(steps, rids, tool_s, shape, a.mix, a.seed)
    per_agent = [reqs[i * a.reqs:(i + 1) * a.reqs] for i in range(nmax)]
    (out / "config.json").write_text(json.dumps(
        {"args": vars(a), "shape": asdict(shape), "tool_s": {k: asdict(v) for k, v in tool_s.items()}, "request_ids": rids}, indent=1))

    rows = []
    solo_log = None
    if not a.no_ideal:
        with server(1, a.ctx, log=out / "server_solo.log", cache_ram=a.cache_ram) as url:
            # One agent runs every request back to back: isolated per-request times.
            log = asyncio.run(replay(url, [reqs], Policy(), shape, a.chunk))
        log.to_csv(out / "log_solo.csv", index=False)
        solo_log = log
        solo = log[log.kind == "request"].assign(active=lambda d: d.t1 - d.t0)
        for n in a.n:
            act = solo[solo.rid.isin([r.rid for agent in per_agent[:n] for r in agent])].active
            rows.append({"policy": "ideal", "agents": n, "requests": len(act),
                         "throughput_rpm": n * 60 / solo.active.mean(),
                         "active_p50_s": act.median(), "active_p95_s": act.quantile(0.95)})

    for n in a.n:
        slots = min(a.slots or n, n)
        modes = a.offload if slots < n else ["resident"]
        for p in a.policies:
            for mode in modes:
                name = f"{p}_N{n}" if a.slots is None else f"{p}_{mode}_S{slots}_N{n}"
                save_path = SLOT_DIR if mode in ("lru", "tool", "oracle") else None
                with server(slots, a.ctx, log=out / f"server_{name}.log", cache_ram=a.cache_ram,
                            slot_save_path=save_path) as url:
                    log = asyncio.run(replay(url, per_agent[:n], POLICIES[p](), shape, a.chunk,
                                             n_slots=slots, offload=mode, tau_s=a.tau))
                log.to_csv(out / f"log_{name}.csv", index=False)
                s = {"policy": p, "offload": mode, "slots": slots, **summarize(log)}
                if solo_log is not None:
                    s["tokens_match_solo"] = tokens_match(solo_log, log)
                print(s, flush=True)
                rows.append(s)
                pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)

    df = pd.DataFrame(rows)
    df.to_csv(out / "summary.csv", index=False)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
