"""Figures for the N sweep (Naive / Stagger / Selective vs Ideal).

    uv run experiments/scaling_plots.py results/scaling/NVIDIA-GB10-nsweep

Throughput (requests / makespan) is set by the longest agent and the gaps between its
requests, so it is a poor scaling measure with few agents. This script pairs each
request with its own time in the Solo pass instead: slowdown = time with N agents /
time alone. Writes <dir>/scaling.png (slowdown and p95 vs N, and where each request's
time went) and <dir>/slowdown.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from agentsched.plot import INK2, SERIES, plt, save

POLICIES = ["naive", "stagger", "selective"]
COLOR = dict(zip(POLICIES, SERIES))
PARTS = [("decode", SERIES[0]), ("prefill", SERIES[6]), ("tool", SERIES[1]), ("wait", "#8d8c85")]


def per_request(d: Path) -> pd.DataFrame:
    solo = pd.read_csv(d / "log_solo.csv")
    alone = solo[solo.kind == "request"].set_index("rid").pipe(lambda r: r.t1 - r.t0)
    rows = []
    for f in sorted(d.glob("log_*_N*.csv")):
        policy, n = f.stem[4:].rsplit("_N", 1)
        if policy not in POLICIES:
            continue
        log = pd.read_csv(f)
        req = log[log.kind == "request"]
        dur = (log.t1 - log.t0).groupby(log.kind).sum() / len(req)
        act = req.t1 - req.t0
        rows.append({"policy": policy, "N": int(n),
                     "slowdown_median": (act / req.rid.map(alone)).median(),
                     "slowdown_p90": (act / req.rid.map(alone)).quantile(0.9),
                     **{f"{k}_s_per_request": dur.get(k, 0.0) for k, _ in PARTS}})
    return pd.DataFrame(rows).sort_values(["N", "policy"])


def main() -> None:
    d = Path(sys.argv[1])
    s = pd.read_csv(d / "summary.csv")
    r = per_request(d)
    r.to_csv(d / "slowdown.csv", index=False, float_format="%.3f")
    ns = sorted(r.N.unique())

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    ax = axes[0]
    for p in POLICIES:
        g = r[r.policy == p]
        ax.plot(g.N, g.slowdown_median, "o-", color=COLOR[p], label=p)
    ax.axhline(1, color=INK2, lw=1, ls="--", label="alone")
    ax.set_title("Median request slowdown vs alone (x)")

    ax = axes[1]
    for p in POLICIES + ["ideal"]:
        g = s[s.policy == p].sort_values("agents")
        ax.plot(g.agents, g.active_p95_s, "o--" if p == "ideal" else "o-",
                color=INK2 if p == "ideal" else COLOR[p], label=p)
    ax.set_title("p95 request time (s)")
    ax.set_ylim(0, None)
    for ax in axes[:2]:
        ax.set_xlabel("agents N")
        ax.set_xticks(ns)
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)

    # Where a request's time went, Naive vs Selective vs Stagger side by side per N.
    ax = axes[2]
    w = 0.8 / len(POLICIES)
    x = np.arange(len(ns))
    for k, p in enumerate(POLICIES):
        g = r[r.policy == p].set_index("N").reindex(ns)
        bottom = np.zeros(len(ns))
        for part, c in PARTS:
            v = g[f"{part}_s_per_request"].fillna(0).to_numpy()
            ax.bar(x + (k - 1) * w, v, w, bottom=bottom, color=c, edgecolor="white", linewidth=0.5,
                   label=part if k == 0 else None)
            bottom += v
    ax.set_xticks(x, [f"N={n}" for n in ns])
    ax.set_title("Seconds per request\n(bars: naive | stagger | selective)")
    ax.legend(fontsize=8)
    fig.suptitle(d.name, fontsize=10, y=1.03)
    save(fig, d / "scaling.png")
    print(r.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
