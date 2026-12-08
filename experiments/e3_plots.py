"""Figures for the E3 offload sweep.

    uv run experiments/e3_plots.py results/scaling/NVIDIA-GB10-e3-tool30
    uv run experiments/e3_plots.py results/scaling/NVIDIA-GB10-e3-tool{30,120,600} \
        --labels "30 s" "120 s" "600 s" --title "tool-time cap" --out results/scaling/gb10_toolcap.png \
        [--metric p95]

For every run directory it writes <dir>/e3.png with three panels: throughput and p95
request time against N for each offload mode (and Ideal, if the run has it), and where
the overhead went at the largest N. With --out and several directories (one scenario
each, run with the same max --n, --reqs and --seed), it also draws each mode's speedup
over resident (makespan, or p95 request time with --metric p95), one panel per N, so
scenarios can be compared side by side. With few agents of uneven length, makespan is
set by the longest agent; p95 shows the gain earlier.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from agentsched.plot import INK2, SERIES, plt, save

MODES = ["resident", "drop", "lru", "tool", "oracle"]
COLOR = dict(zip(MODES, SERIES))
# --metric: summary column, and the figure title. Both are "lower is better" times, so
# the gain over resident is resident / mode.
METRICS = {"makespan": ("makespan_s", "Makespan speedup over keeping every agent resident"),
           "p95": ("active_p95_s", "p95 request-time gain over keeping every agent resident")}


def load(d: Path) -> pd.DataFrame:
    s = pd.read_csv(d / "summary.csv")
    if "tokens_match_solo" in s:
        bad = s[(s.policy != "ideal") & (s.tokens_match_solo.astype(str) == "False")]
        for r in bad.itertuples():
            print(f"WARNING {d.name}: {r.offload} N={r.agents} decoded different tokens than solo")
    return s


def per_run(d: Path, s: pd.DataFrame, policy: str) -> None:
    runs, ideal = s[s.policy == policy], s[s.policy == "ideal"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, col, title in [(axes[0], "throughput_rpm", "Throughput (requests/min)"),
                           (axes[1], "active_p95_s", "p95 request time (s)")]:
        for m in MODES:
            r = runs[runs.offload == m].sort_values("agents")
            if len(r):
                ax.plot(r.agents, r[col], "o-", color=COLOR[m], label=m)
        if len(ideal):
            i = ideal.sort_values("agents")
            ax.plot(i.agents, i[col], "o--", color=INK2, label="ideal")
        ax.set_xlabel("agents N")
        ax.set_title(title)
        ax.set_xticks(sorted(s.agents.unique()))
        ax.set_ylim(0, None)
    axes[0].legend(fontsize=8)

    # Overhead at the largest N, summed over agents (transfer time also stalls everyone).
    ax = axes[2]
    n = runs.agents.max()
    r = runs[runs.agents == n].set_index("offload").reindex([m for m in MODES if m in set(runs.offload)])
    parts = [("prefill_s", "prefill", SERIES[6]),
             (["save_s", "restore_s", "prefetch_s"], "KV save/restore/prefetch", SERIES[3]),
             ("slot_wait_s", "waiting for a slot", "#8d8c85")]
    bottom = np.zeros(len(r))
    for cols, label, c in parts:
        v = r[cols].sum(axis=1).to_numpy() if isinstance(cols, list) else r[cols].to_numpy()
        ax.bar(r.index, v, bottom=bottom, color=c, label=label)
        bottom += v
    ax.set_title(f"Overhead at N={n} (agent-seconds)")
    ax.legend(fontsize=8)
    slots = int(runs.slots.dropna().max()) if "slots" in runs else None
    fig.suptitle(f"{d.name}" + (f"  (S={slots} slots)" if slots else ""), fontsize=10, y=1.03)
    save(fig, d / "e3.png")


def compare(frames: list[pd.DataFrame], labels: list[str], title: str, out: Path,
            policy: str, metric: str = "makespan") -> None:
    col, heading = METRICS[metric]
    # Baseline: resident makespan per (scenario, N). A scenario that ran without resident
    # (e.g. the tau runs, which only run tool) borrows another scenario's resident at the
    # same N; that is only fair when the two differ in nothing the resident run sees.
    base = {(lab, n): g[col].iloc[0] for lab, s in zip(labels, frames)
            for n, g in s[(s.policy == policy) & (s.offload == "resident")].groupby("agents")}
    rows = []
    for lab, s in zip(labels, frames):
        for n, g in s[s.policy == policy].groupby("agents"):
            if (g.offload != "resident").sum() == 0:      # N <= S: only resident ran
                continue
            ref = base.get((lab, n))
            if ref is None:
                other = next((l for l in labels if (l, n) in base), None)
                if other is None:
                    continue
                print(f"note: {lab} N={n} has no resident run; using {other}'s as the baseline")
                ref = base[(other, n)]
            for r in g.itertuples():
                if r.offload != "resident":
                    rows.append({"label": lab, "N": n, "mode": r.offload, "speedup": ref / getattr(r, col)})
    if not rows:
        print("nothing to compare (no N > S runs)")
        return
    df = pd.DataFrame(rows)
    ns = sorted(df.N.unique())
    modes = [m for m in MODES[1:] if m in set(df["mode"])]
    fig, axes = plt.subplots(1, len(ns), figsize=(3.6 * len(ns), 3.4), sharey=True, squeeze=False)
    w = 0.8 / len(modes)
    x = np.arange(len(labels))
    for ax, n in zip(axes[0], ns):
        for k, m in enumerate(modes):
            v = [df[(df.N == n) & (df.label == lab) & (df["mode"] == m)].speedup.mean() for lab in labels]
            ax.bar(x + (k - (len(modes) - 1) / 2) * w, v, w, color=COLOR[m], label=m)
        ax.axhline(1, color=INK2, lw=1)
        ax.set_xticks(x, labels)
        ax.set_title(f"N={n}")
        ax.set_xlabel(title)
    axes[0][0].set_ylabel("gain over resident (x)")
    axes[0][0].legend(fontsize=8)
    fig.suptitle(heading, fontsize=10, y=1.03)
    save(fig, out)
    print(df.pivot_table(index=["N", "mode"], columns="label", values="speedup")[labels].round(2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+", type=Path)
    ap.add_argument("--labels", nargs="+", help="one per directory (default: directory names)")
    ap.add_argument("--title", default="scenario", help="x-axis label of the comparison")
    ap.add_argument("--out", type=Path, help="write the comparison figure here")
    ap.add_argument("--policy", default="naive", help="scheduling policy to plot")
    ap.add_argument("--metric", default="makespan", choices=list(METRICS),
                    help="what the comparison figure compares against resident")
    a = ap.parse_args()
    labels = a.labels or [d.name for d in a.dirs]
    if len(labels) != len(a.dirs):
        ap.error("--labels needs one label per directory")
    frames = [load(d) for d in a.dirs]
    for d, s in zip(a.dirs, frames):
        per_run(d, s, a.policy)
    if a.out:
        compare(frames, labels, a.title, a.out, a.policy, a.metric)


if __name__ == "__main__":
    main()
