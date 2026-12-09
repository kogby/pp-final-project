"""Paired, interleaved comparison of configs against a baseline, robust to machine drift.

    caffeinate -i uv run experiments/paired.py --reps 3 --configs "--slots 2" "--policies gate-1-4" \
        -- --n 4 --reqs 1 --ctx 8192 --max-out 128 --max-tool-s 15 \
           --where "stratum in ['balanced','tool-bound'] and steps <= 6"

Each rep runs the baseline (default: plain naive with one slot per agent) and then
every config, in rotated order, as separate scaling.py invocations with the shared
arguments after `--`. Reports each config's makespan as a ratio to the baseline run
of the same rep, so slow drift (thermal, background daemons) cancels.
Writes results/paired/<host>-<tag>/runs.csv.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys

import pandas as pd

from agentsched.profile import host
from agentsched.traces import ROOT


def run(args: list[str], tag: str) -> dict:
    cmd = [sys.executable, str(ROOT / "experiments/scaling.py"), "--no-ideal", "--tag", tag, *args]
    subprocess.run(cmd, check=True, cwd=ROOT)
    s = pd.read_csv(ROOT / "results/scaling" / f"{host()}-{tag}" / "summary.csv")
    return s.iloc[-1].to_dict()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--baseline", default="--policies naive")
    ap.add_argument("--configs", nargs="+", required=True, help="extra scaling.py args per config")
    ap.add_argument("--tag", default="pair")
    ap.add_argument("shared", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    shared = [x for x in a.shared if x != "--"]
    out = ROOT / "results/paired" / f"{host()}-{a.tag}"
    out.mkdir(parents=True, exist_ok=True)
    names = ["baseline"] + a.configs
    rows = []
    for r in range(a.reps):
        order = names[r % len(names):] + names[:r % len(names)]
        for name in order:
            extra = shlex.split(a.baseline if name == "baseline" else name)
            res = run(shared + extra, f"{a.tag}-r{r}-{names.index(name)}")
            rows.append({"rep": r, "config": name, **res})
            pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
            print(f"rep {r} {name}: makespan {res['makespan_s']:.0f}s", flush=True)
    d = pd.DataFrame(rows)
    base = d[d.config == "baseline"].set_index("rep").makespan_s
    d["vs_baseline"] = d.makespan_s / d.rep.map(base)
    d.to_csv(out / "runs.csv", index=False)
    print(d.groupby("config", sort=False).vs_baseline.agg(["mean", "min", "max"]).round(2).to_string())


if __name__ == "__main__":
    main()
