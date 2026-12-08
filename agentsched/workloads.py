"""Workload selection: per-request features, strata, and synthetic requests.

Tool time in TraceLab is concentrated: the median request has no shell time and
the top 20% of requests hold 98% of it. A uniform sample is therefore mostly
LLM time and leaves a scheduler little to act on, while a sample chosen for
"room" is not representative. So we stratify requests by what they stress,
report every stratum with its share of the corpus, and generate synthetic
requests inside a stratum when a sweep needs more control.

    features(steps, llm)        one row per request
    STRATA / stratum(f)         mutually exclusive classes by tool share
    sample(f, n, where=...)     request ids from a stratum (or any filter)
    synthesize(steps, f, ...)   bootstrap new requests from a stratum's steps

Synthetic requests have negative request ids and the same columns that
replay.build_requests reads, so they replay like real ones.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import pandas as pd

from agentsched.tools import category

MACHINE_TOOLS = {"shell", "read", "edit", "plan", "other", "mcp"}  # work that runs locally
WAIT_TOOLS = {"web", "subagent"}                                  # waits on something remote


@dataclass(frozen=True)
class Speed:
    """Local LLM speed used to turn token counts into seconds (batch of one)."""
    decode_tps: float = 41.0     # GB10, Qwen3-8B Q4_K_M, B=1 (interference cards)
    prefill_tps: float = 3000.0  # GB10, E1 (1k-32k contexts)
    ctx_cap: int = 32768

    def llm_s(self, new_tokens: pd.Series, output_tokens: pd.Series) -> pd.Series:
        new = new_tokens.fillna(0).clip(upper=self.ctx_cap)
        return new / self.prefill_tps + output_tokens.fillna(0) / self.decode_tps


M4 = Speed(decode_tps=19.0, prefill_tps=195.0, ctx_cap=16384)   # results/llm_rates (cool)
GB10 = Speed()


def step_table(steps: pd.DataFrame, speed: Speed = GB10, tool_cap_s: float = 600.0) -> pd.DataFrame:
    """Per-step seconds by kind: llm, machine tool, remote wait, human."""
    first = steps.tools.map(lambda t: t[0] if hasattr(t, "__len__") and len(t) else None)
    cat = first.map(lambda x: category(x) if isinstance(x, str) else "none")
    T = steps.T_s.clip(upper=tool_cap_s)
    human = steps.human_wait | cat.eq("human")
    return pd.DataFrame({
        "request_id": steps.request_id,
        "cat": cat.where(~human, "human"),
        "llm_s": speed.llm_s(steps.new_tokens, steps.output_tokens),
        "prefill_s": steps.new_tokens.fillna(0).clip(upper=speed.ctx_cap) / speed.prefill_tps,
        "tool_s": T.where(cat.isin(MACHINE_TOOLS) & ~human, 0.0),
        "shell_s": T.where(cat.eq("shell") & ~human, 0.0),
        "wait_s": T.where(cat.isin(WAIT_TOOLS) & ~human, 0.0),
        "human_s": T.where(human, 0.0),
        # KV that sits idle while the agent is away: token-seconds an offload could reclaim
        "idle_kv": (steps.ctx_tokens.fillna(0).clip(upper=speed.ctx_cap)
                    * T.where(~steps.is_last, 0.0)),
        "ctx": steps.ctx_tokens.fillna(0),
    })


def features(steps: pd.DataFrame, speed: Speed = GB10, tool_cap_s: float = 600.0) -> pd.DataFrame:
    """One row per request. `active_s` excludes human time (nothing can overlap it)."""
    st = step_table(steps, speed, tool_cap_s)
    away = st.tool_s + st.wait_s
    g = st.assign(away=away, longest=away).groupby("request_id")
    f = pd.DataFrame({
        "session_id": steps.groupby("request_id").session_id.first(),
        "provider": steps.groupby("request_id").provider.first(),
        "steps": g.size(),
        "llm_s": g.llm_s.sum(),
        "prefill_s": g.prefill_s.sum(),
        "tool_s": g.tool_s.sum(),
        "shell_s": g.shell_s.sum(),
        "wait_s": g.wait_s.sum(),
        "human_s": g.human_s.sum(),
        "longest_away_s": g.longest.max(),
        "ctx_end": g.ctx.max(),
        "idle_kv": g.idle_kv.sum(),
    })
    f["active_s"] = f.llm_s + f.tool_s + f.wait_s
    f["tool_share"] = ((f.tool_s + f.wait_s) / f.active_s).fillna(0.0)
    f["shell_share"] = (f.shell_s / f.active_s).fillna(0.0)
    # 1 when LLM and away time are equal (most to overlap with other agents), 0 when one side is empty
    f["balance"] = (2 * np.minimum(f.llm_s, f.tool_s + f.wait_s) / f.active_s).fillna(0.0)
    f["stratum"] = stratum(f)
    f["long_idle"] = f.longest_away_s >= 30
    f["long_ctx"] = f.ctx_end >= 32768
    return f


# Ordered: the first matching rule wins.
STRATA = {
    "chat":       "tool_s + wait_s < 1",        # answers without running anything
    "llm-bound":  "tool_share < 0.2",
    "balanced":   "tool_share <= 0.7",
    "tool-bound": "tool_share > 0.7",
}


def stratum(f: pd.DataFrame) -> pd.Series:
    out = pd.Series("", index=f.index, dtype=object)
    for name, rule in STRATA.items():
        hit = f.eval(rule) & out.eq("")
        out[hit] = name
    return out


def summary(f: pd.DataFrame) -> pd.DataFrame:
    """Share of the corpus each stratum holds, by count and by each kind of time."""
    tot = f[["active_s", "llm_s", "shell_s", "wait_s", "idle_kv"]].sum()
    g = f.groupby("stratum")
    s = pd.DataFrame({
        "requests": g.size(),
        "share_requests": g.size() / len(f),
        "share_active_time": g.active_s.sum() / tot.active_s,
        "share_llm_time": g.llm_s.sum() / tot.llm_s,
        "share_shell_time": g.shell_s.sum() / tot.shell_s,
        "share_wait_time": g.wait_s.sum() / tot.wait_s,
        "share_idle_kv": g.idle_kv.sum() / tot.idle_kv,
        "median_steps": g.steps.median(),
        "median_active_s": g.active_s.median(),
        "median_tool_share": g.tool_share.median(),
        "frac_long_idle": g.long_idle.mean(),
        "frac_long_ctx": g.long_ctx.mean(),
    })
    return s.reindex([k for k in STRATA if k in s.index])


def select(f: pd.DataFrame, where: str | None) -> pd.DataFrame:
    """Rows matching `where`: a stratum name, a DataFrame.query string, or None (all)."""
    if not where:
        return f
    return f[f.stratum.eq(where)] if where in STRATA else f.query(where)


def sample(f: pd.DataFrame, n: int, where: str | None = None, seed: int = 0,
           max_active_s: float | None = None, by_time: bool = False) -> list[int]:
    """n distinct request ids matching `where`.

    by_time draws each request with probability proportional to its active time,
    so the sample represents where the machine spends its time rather than the
    request count (58% of requests are tool-free chats holding 11% of the time).
    """
    pool = select(f, where)
    if max_active_s is not None:
        pool = pool[pool.active_s <= max_active_s]
    if len(pool) < n:
        raise ValueError(f"only {len(pool)} requests match {where!r}")
    pool = pool.sort_index()
    if by_time:
        rng = np.random.default_rng(seed)
        p = pool.active_s.to_numpy() / pool.active_s.sum()
        return [int(x) for x in rng.choice(pool.index.to_numpy(), size=n, replace=False, p=p)]
    return random.Random(seed).sample(list(pool.index), n)


def synthesize(steps: pd.DataFrame, f: pd.DataFrame, n: int, where: str | None = None,
               seed: int = 0, tool_scale: float = 1.0, tool_share: float | None = None,
               speed: Speed = GB10, max_steps: int | None = None) -> pd.DataFrame:
    """Bootstrap n synthetic requests from the steps of matching requests.

    Each request takes a step count from a random matching request, then draws that
    many step rows (with replacement, all columns kept together) from the pool.
    tool_scale multiplies every tool duration; tool_share instead rescales each
    request's machine-tool time so tools take that fraction of its active time.
    Returns rows in the steps schema with request ids -1, -2, ...
    """
    rng = np.random.default_rng(seed)
    rids = select(f, where).index
    pool = steps[steps.request_id.isin(rids) & ~steps.is_last]
    lasts = steps[steps.request_id.isin(rids) & steps.is_last]
    lengths = f.loc[rids, "steps"].to_numpy()
    if max_steps:
        lengths = np.minimum(lengths, max_steps)
    out = []
    for i in range(n):
        k = int(rng.choice(lengths))
        body = pool.iloc[rng.integers(0, len(pool), size=max(k - 1, 0))]
        last = lasts.iloc[rng.integers(0, len(lasts), size=1)]
        req = pd.concat([body, last], ignore_index=True)
        T = req.T_s * tool_scale
        if tool_share is not None:
            st = step_table(req.assign(request_id=0), speed)
            machine = st.tool_s > 0
            L, W, M = st.llm_s.sum(), st.wait_s.sum(), st.tool_s.sum()
            if M > 0 and 0 < tool_share < 1:
                want = tool_share * (L + W) / (1 - tool_share)   # machine time that hits the share
                T = T.where(~machine, T * want / M)
        rid = -(i + 1)
        out.append(req.assign(
            T_s=T, request_id=rid, step=np.arange(len(req)), is_last=np.arange(len(req)) == len(req) - 1,
            session_id=f"synth{seed}-{i}", round_index=np.arange(len(req))))
    return pd.concat(out, ignore_index=True)
