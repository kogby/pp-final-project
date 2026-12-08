"""Which requests hold the time a scheduler can act on?

    uv run experiments/strata.py

Classifies every TraceLab request into a stratum by tool share (agentsched.workloads)
and reports, per stratum, its share of requests and of each kind of time, using
GB10 and M4 local-LLM speeds. Writes results/workload/strata_<speed>.csv and strata.png.
"""

from __future__ import annotations

import numpy as np

from agentsched import workloads as w
from agentsched.plot import INK2, SERIES, plt, save
from agentsched.traces import ROOT, load_steps

OUT = ROOT / "results/workload"
COLS = {"share_requests": "requests", "share_active_time": "active time",
        "share_shell_time": "shell (CPU) time", "share_idle_kv": "idle KV (token-s)"}


def figure(summary, path) -> None:
    strata = list(summary.index)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    x = np.arange(len(COLS))
    width = 0.8 / len(strata)
    for i, (s, c) in enumerate(zip(strata, SERIES)):
        v = summary.loc[s, list(COLS)].to_numpy() * 100
        bars = ax.bar(x + (i - (len(strata) - 1) / 2) * width, v, width * 0.92, color=c, label=s)
        for b, val in zip(bars, v):
            if val >= 8:
                ax.annotate(f"{val:.0f}", (b.get_x() + b.get_width() / 2, val), xytext=(0, 2),
                            textcoords="offset points", ha="center", fontsize=7, color=INK2)
    ax.set_xticks(x, list(COLS.values()))
    ax.set_ylabel("% of corpus")
    ax.set_title("Most requests are tool-free chats; most tool time is in a few")
    ax.legend(ncol=len(strata), loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.grid(axis="x", visible=False)
    save(fig, path)


def main() -> None:
    steps = load_steps()
    for name, speed in [("gb10", w.GB10), ("m4", w.M4)]:
        f = w.features(steps, speed)
        s = w.summary(f)
        s.to_csv(OUT / f"strata_{name}.csv", float_format="%.4f")
        print(f"== {name} speeds", speed)
        print(s.round(3).T.to_string(), "\n")
        if name == "gb10":
            figure(s, OUT / "strata.png")


if __name__ == "__main__":
    main()
