"""Combine paired foreground rounds into one latency/throughput frontier.

    uv run experiments/frontier.py Apple-M4 fg2                 # M4 rounds
    uv run experiments/frontier.py NVIDIA-GB10 fg2              # GB10 rounds (bg 3)

Reads results/foreground/<host>-<tag>-r<k>/summary.csv for each tag. Each round's
background (and total) work is normalized by that round's naive run, so drift between
rounds cancels. Writes results/foreground/<host>-frontier-<tags>/{frontier.csv, frontier.png}.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from statistics import median

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from agentsched.traces import ROOT  # noqa: E402


def main() -> None:
    host, tags = sys.argv[1], sys.argv[2:]
    base = ROOT / "results/foreground"
    pts: dict[str, list[tuple[float, float]]] = defaultdict(list)
    tot: dict[str, list[float]] = defaultdict(list)
    for tag in tags:
        for f in sorted(base.glob(f"{host}-{tag}-r[0-9]/summary.csv")):
            d = pd.read_csv(f).set_index("policy")
            if "naive" not in d.index:
                print("skip (no naive)", f)
                continue
            nb = d.loc["naive", "bg_work_per_s"]
            for p, x in d.drop(index="alone", errors="ignore").iterrows():
                pts[p].append((x.fg_slowdown, x.bg_work_per_s / nb))
                if "total_work_per_s" in d:
                    tot[p].append(x.total_work_per_s / d.loc["naive", "total_work_per_s"])
    out = base / f"{host}-frontier-{'-'.join(tags)}"
    out.mkdir(exist_ok=True)
    rows = [{"policy": p, "runs": len(v), "fg_slowdown_median": median(a for a, _ in v),
             "bg_work_vs_naive_median": median(b for _, b in v),
             "total_work_vs_naive_median": median(tot[p]) if tot[p] else None}
            for p, v in pts.items()]
    t = pd.DataFrame(rows).sort_values("fg_slowdown_median", ascending=False)
    t.round(3).to_csv(out / "frontier.csv", index=False)
    print(t.round(3).to_string(index=False))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for r in t.itertuples():
        fam = "busy" if "busy" in r.policy else "duty" if "duty" in r.policy else "other"
        c = {"busy": "#1f77b4", "duty": "#ff7f0e", "other": "#555555"}[fam]
        ax.scatter([a for a, _ in pts[r.policy]], [b * 100 for _, b in pts[r.policy]],
                   color=c, alpha=0.25, s=15)
        ax.scatter(r.fg_slowdown_median, r.bg_work_vs_naive_median * 100, color=c, s=45)
        ax.annotate(r.policy, (r.fg_slowdown_median, r.bg_work_vs_naive_median * 100),
                    fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.set_xlabel("foreground slowdown vs alone (x)")
    ax.set_ylabel("background work vs naive (%)")
    ax.set_title(f"{host}: foreground latency vs background throughput")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "frontier.png", dpi=150)


if __name__ == "__main__":
    main()
