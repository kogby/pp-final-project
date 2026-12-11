"""Trace analysis: request shape, tool-time tail, single-agent headroom, request groups.

    uv run experiments/workload.py

Writes results/workload/{request_shape,tool_categories,headroom,strata_gb10,strata_m4}.csv
and tool_tail.png.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from agentsched import ROOT
from agentsched import workloads as w
from agentsched.plot import SERIES, plt, save
from agentsched.traces import category, load_steps, tool_calls

OUT = ROOT / "results/workload"
CAP_S = 1800      # longer gaps are idle time (a sleeping laptop, an unattended prompt)


def request_shape(steps: pd.DataFrame) -> pd.DataFrame:
    g = steps.groupby("request_id")
    per = pd.DataFrame({"provider": g.provider.first(), "steps": g.size(),
                        "tool_calls": g.n_tool_calls.sum(), "ctx_end": g.ctx_tokens.max(),
                        "out_tokens": g.output_tokens.sum()})
    rows = []
    for prov, d in [("all", per), *per.groupby("provider")]:
        rows.append({"provider": prov, "requests": len(d), "steps_mean": d.steps.mean(),
                     "tool_calls_mean": d.tool_calls.mean(),
                     "no_tool_frac": (d.tool_calls == 0).mean(),
                     "ctx_end_p50": d.ctx_end.median(), "ctx_end_p90": d.ctx_end.quantile(0.9),
                     "out_tokens_p50": d.out_tokens.median()})
    return pd.DataFrame(rows)


def tool_table(tc: pd.DataFrame) -> pd.DataFrame:
    tc = tc.assign(cat=tc.tool_name.map(category), s=tc.tool_wall_latency_ms / 1000)
    g = tc.groupby("cat").s
    return pd.DataFrame({"calls": g.size(), "call_frac": g.size() / len(tc), "p50_s": g.median(),
                         "p90_s": g.quantile(0.9), "p99_s": g.quantile(0.99),
                         "time_frac": g.sum() / tc.s.sum()}).sort_values("calls", ascending=False)


def tail_figure(tc: pd.DataFrame) -> None:
    """Share of calls vs share of tool time: a few long calls dominate."""
    s = np.sort(tc.tool_wall_latency_ms.dropna().to_numpy() / 1000)[::-1]
    call_frac = np.arange(1, len(s) + 1) / len(s)
    time_frac = np.cumsum(s) / s.sum()
    i = int((s >= 60).sum())    # calls of 60 s or longer
    fig, ax = plt.subplots(figsize=(4.2, 3))
    ax.plot(call_frac * 100, time_frac * 100, color=SERIES[0])
    ax.plot([call_frac[i - 1] * 100], [time_frac[i - 1] * 100], "o", color=SERIES[0])
    ax.annotate(f"calls > 60 s: {call_frac[i-1]:.1%} of calls,\n{time_frac[i-1]:.0%} of tool time",
                (call_frac[i - 1] * 100, time_frac[i - 1] * 100), xytext=(12, -28),
                textcoords="offset points", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("longest calls (% of all calls, log)")
    ax.set_ylabel("% of total tool time")
    ax.set_title("Tool time is concentrated in a few long calls")
    save(fig, OUT / "tool_tail.png")


def headroom_table(steps: pd.DataFrame) -> pd.DataFrame:
    """Headroom with the recorded cloud model, and with each local model in llm_rates."""
    st = w.capped(steps, CAP_S)
    rows = [{"llm": "cloud (recorded)", "cap_s": CAP_S, **w.headroom(st)}]
    rates = ROOT / "results/llm_rates/rates.csv"
    if rates.exists():
        for r in pd.read_csv(rates).itertuples():
            speed = w.Speed(r.decode_tps, r.prefill_tps, int(r.ctx))
            L = speed.llm_s(st.new_tokens, st.output_tokens)
            rows.append({"llm": f"{r.model} {r.host} @{r.ctx // 1024}k", "cap_s": CAP_S,
                         **w.headroom(st, L)})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    steps = load_steps()
    tc = tool_calls()
    tables = {"request_shape": request_shape(steps), "tool_categories": tool_table(tc),
              "headroom": headroom_table(steps)}
    for name, speed in [("gb10", w.GB10), ("m4", w.M4)]:
        tables[f"strata_{name}"] = w.summary(w.features(steps, speed))
    for name, t in tables.items():
        by_row = name == "tool_categories" or name.startswith("strata")   # named index
        fmt = "%.3f" if name == "request_shape" else "%.4f"
        t.to_csv(OUT / f"{name}.csv", float_format=fmt, index=by_row)
        print(f"== {name}\n{t.round(3).to_string()}\n")
    tail_figure(tc)


if __name__ == "__main__":
    main()
