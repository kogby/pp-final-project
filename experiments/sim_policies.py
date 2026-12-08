"""Explore policies and workload strata in the fluid simulator (agentsched.sim).

    uv run experiments/sim_policies.py throughput --n 4 8
    uv run experiments/sim_policies.py foreground --bg 3 7

throughput: N peer agents, makespan and p95 latency relative to Ideal, for mixes
            drawn from different strata. Shows that pausing (stagger) never wins
            while co-running efficiency 1/s_tool + 1/s_decode stays above 1.
foreground: one interactive agent plus background agents; foreground latency
            vs background progress for each foreground policy.
Numbers are from an unvalidated model calibrated to the GB10 cards: use them to
choose what to measure, not as results. Writes results/sim/<mode>.csv.
"""

from __future__ import annotations

import argparse
import random

import numpy as np
import pandas as pd

from agentsched import sim, workloads
from agentsched.replay import request_gaps
from agentsched.traces import ROOT, load_steps

OUT = ROOT / "results/sim"
MIXES = {
    "E3 sampler": None,   # tools >= 1 and steps <= 12, uniform
    "uniform": "active_s <= 900",
    "time-weighted": "active_s <= 900",
    "balanced": "stratum == 'balanced' and active_s <= 900",
    "tool-bound": "stratum == 'tool-bound' and active_s <= 900",
}


def throughput(steps, feats, ns, reps, k=2) -> pd.DataFrame:
    rows = []
    for name, where in MIXES.items():
        for rep in range(reps):
            rng = random.Random(rep)
            n = max(ns)
            if where is None:
                tools = steps.groupby("request_id").n_tool_calls.sum()
                pool = feats[(tools.reindex(feats.index) >= 1) & (feats.steps <= 12)]
                ids = rng.sample(list(pool.index), n * k)
            else:
                ids = workloads.sample(feats, n * k, where, rep, by_time=name == "time-weighted")
            ph = {r: sim.phases(steps, r, rng) for r in ids}
            for nn in ns:
                agents = [sum((ph[r] for r in ids[i * k:(i + 1) * k]), []) for i in range(nn)]
                ideal = sim.simulate(agents, ideal=True)
                p95 = lambda res: np.percentile(sum(res["latency"], []), 95)
                row = {"mix": name, "agents": nn, "rep": rep}
                for pol in ("naive", "stagger"):
                    res = sim.simulate(agents, pol)
                    row[pol] = res["makespan_s"] / ideal["makespan_s"]
                    row[pol + "_p95"] = p95(res) / p95(ideal)
                rows.append(row)
    return pd.DataFrame(rows)


def foreground(steps, feats, bgs, reps) -> pd.DataFrame:
    gaps = request_gaps(steps)
    rows = []
    for rep in range(reps):
        rng = random.Random(rep)
        fg_ids = workloads.sample(feats, 3, "stratum == 'balanced' and active_s <= 400", rep)
        fg = sum((sim.phases(steps, r, rng, gap_s=min(gaps.get(r, 0.0), 120)) for r in fg_ids), [])
        bg_ids = workloads.sample(feats, max(bgs), "stratum in ['balanced', 'tool-bound'] and "
                                  "active_s <= 900", 100 + rep, by_time=True)
        bg = [sim.phases(steps, r, rng) for r in bg_ids]
        alone = np.mean(sim.simulate([fg])["latency"][0])
        for k in bgs:
            for pol in ("naive", "fg-suspend", "fg-protect", "fg-prio", "fg-all"):
                res = sim.simulate([fg] + bg[:k], pol, background=True)
                rows.append({"bg": k, "policy": pol, "rep": rep,
                             "fg_slowdown": np.mean(res["latency"][0]) / alone,
                             "bg_work_per_s": res["bg_work_per_s"]})
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["throughput", "foreground"])
    ap.add_argument("--n", type=int, nargs="+", default=[4, 8])
    ap.add_argument("--bg", type=int, nargs="+", default=[3, 7])
    ap.add_argument("--reps", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    steps = load_steps()
    feats = workloads.features(steps)
    if a.mode == "throughput":
        d = throughput(steps, feats, a.n, a.reps)
        print(d.groupby(["agents", "mix"], sort=False)[["naive", "stagger", "naive_p95",
                                                       "stagger_p95"]].mean().round(2).to_string())
    else:
        d = foreground(steps, feats, a.bg, a.reps)
        r = d.groupby(["bg", "policy"], sort=False)[["fg_slowdown", "bg_work_per_s"]].mean()
        r["bg_vs_naive"] = r.bg_work_per_s / r.groupby(level=0).bg_work_per_s.transform("first")
        print(r.round(2).to_string())
    d.to_csv(OUT / f"{a.mode}.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
