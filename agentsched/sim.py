"""Fluid simulator of N agents on one unified-memory machine.

A fast, unvalidated model for exploring policies and workloads before spending
machine time. Work is in alone-seconds. Every tick of dt:
  decode progresses at 1 / (1 + batch_cost * (B - 1)) / decode_slowdown
      (B agents in the batch; the worst running tool's decode slowdown)
  a tool progresses at 1 / tool_slowdown if anyone decodes, else 1
Slowdowns come from interference data cards (GB10 by default). Shell calls are
assigned a stand-in kind at random like replay.TOOLMIX ("synthetic").

Key consequence: two lanes co-running progress at 1/s_tool + 1/s_decode. While
that is above 1 (true for every GB10 card), pausing either side loses throughput,
so policies only help a weighted objective such as a foreground agent's latency.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import pandas as pd

from agentsched.tools import category
from agentsched.workloads import GB10, Speed


@dataclass(frozen=True)
class Machine:
    speed: Speed = GB10
    batch_cost: float = 0.12   # GB10: per-agent step time 41 -> 29.5 -> 22.5 tok/s at B = 1, 4, 8
    tool_slow: dict = field(default_factory=lambda: {"stream": 1.9, "pandas": 2.1, "spin": 1.0,
                                                     "wait": 1.0})
    decode_slow: dict = field(default_factory=lambda: {"stream": 1.5, "pandas": 1.0, "spin": 1.0,
                                                       "wait": 1.0})


GB10_CARDS = Machine()
SUSPEND, PROTECT = {"stream"}, {"pandas"}


def phases(steps: pd.DataFrame, rid: int, rng: random.Random, m: Machine = GB10_CARDS,
           tool_cap_s: float = 600, human_cap_s: float = 120, gap_s: float = 0.0) -> list[list]:
    """One request as [kind, alone-seconds, tool kind] phases, then an 'end' marker,
    then an optional think-time gap (a wait that is not part of request latency)."""
    out = []
    for r in steps[steps.request_id == rid].itertuples():
        L = float(m.speed.llm_s(pd.Series([r.new_tokens]), pd.Series([r.output_tokens])).iloc[0])
        T = min(r.T_s, human_cap_s if r.human_wait else tool_cap_s)
        t = r.tools if hasattr(r.tools, "__len__") else []
        cat = category(t[0]) if len(t) and isinstance(t[0], str) else "none"
        kind = "wait"
        if not r.human_wait and T >= 0.5 and cat == "shell":
            kind = rng.choice(["stream", "pandas", "spin"])
        elif not r.human_wait and T >= 0.5 and cat == "read":
            kind = "spin"
        if L > 0:
            out.append(["llm", L, None])
        if T > 0:
            out.append(["tool", T, kind])
    out.append(["end", 0.0, None])
    if gap_s > 0:
        out.append(["tool", gap_s, "wait"])
    return out


def simulate(agents: list[list[list]], policy: str = "naive", m: Machine = GB10_CARDS,
             background: bool = False, ideal: bool = False, dt: float = 0.05) -> dict:
    """Run agents (lists of phases) to completion.

    background: agent 0 is the foreground; the others repeat their phases until it
    finishes. Policies: naive, stagger (no decode while any non-wait tool runs),
    and with background, fg-suspend / fg-protect / fg-prio / fg-all (see
    replay.Foreground). ideal: no batching cost and no interference.
    Returns makespan, per-agent request latencies, and background progress rate.
    """
    n = len(agents)
    ph = [[list(x) for x in a] for a in agents]
    idx = [0] * n
    t, bg_work = 0.0, 0.0
    lat: list[list[float]] = [[] for _ in range(n)]
    start: list[float | None] = [None] * n
    done = [False] * n

    def advance(a: int) -> None:
        while True:
            if idx[a] >= len(ph[a]):
                if background and a > 0:
                    ph[a] = [list(x) for x in agents[a]]
                    idx[a] = 0
                else:
                    done[a] = True
                    return
            c = ph[a][idx[a]]
            if c[0] == "end":
                if start[a] is not None:
                    lat[a].append(t - start[a])
                start[a] = None
                idx[a] += 1
                continue
            if start[a] is None and c[0] == "llm":
                start[a] = t
            return

    for a in range(n):
        advance(a)
    fg_only = background
    while not (done[0] if fg_only else all(done)):
        live = [a for a in range(n) if not done[a]]
        cur = {a: ph[a][idx[a]] for a in live}
        llm = {a for a in live if cur[a][0] == "llm"}
        fg_llm = background and 0 in llm
        fg_tool = cur[0][2] if background and 0 in cur and cur[0][0] == "tool" else None
        allowed, held = set(llm), set()
        if not ideal:
            running = [cur[a][2] for a in live if cur[a][0] == "tool"]
            if policy == "stagger" and any(k != "wait" for k in running):
                allowed = set()
            if background and fg_llm and policy in ("fg-prio", "fg-all"):
                allowed = {0}
            if background and fg_tool in PROTECT and policy in ("fg-protect", "fg-all"):
                allowed -= set(range(1, n))
            if background and fg_llm and policy in ("fg-suspend", "fg-protect", "fg-all"):
                held = {a for a in live if a > 0 and cur[a][0] == "tool" and cur[a][2] in SUSPEND}
        tools = [cur[a][2] for a in live if cur[a][0] == "tool" and a not in held]
        B = len(allowed)
        for a in live:
            c = cur[a]
            if c[0] == "llm":
                if a not in allowed:
                    continue
                v = 1.0 if ideal else (1 / (1 + m.batch_cost * (B - 1))
                                       / max([m.decode_slow[k] for k in tools] + [1.0]))
            else:
                if a in held:
                    continue
                v = 1.0 if (ideal or B == 0) else 1 / m.tool_slow[c[2]]
            c[1] -= v * dt
            if background and a > 0:
                bg_work += v * dt
            if c[1] <= 0:
                idx[a] += 1
                advance(a)
        t += dt
    return {"makespan_s": t, "latency": lat, "bg_work_per_s": bg_work / t if t else 0.0}
