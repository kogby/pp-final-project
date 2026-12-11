"""Replay several agents' trace requests against one llama-server.

For each step, an agent prefills the step's new tokens, decodes the recorded number of
output tokens, then runs a tool in place of the recorded tool call. A Policy decides
when each agent's model work may run. A SlotPool decides whose KV cache stays on the
server when there are fewer slots than agents.

A tool call of recorded duration D runs the amount of work that takes about D seconds
alone, so contention makes it take longer. Calls too short for any tool, and waits on
the web, subagents or a person, are replayed as sleeps.
"""

from __future__ import annotations

import asyncio
import os
import random
import signal
import time
from dataclasses import dataclass, field

import pandas as pd

from agentsched.llm import SLOT_DIR, Client
from agentsched.traces import category
from agentsched.toolsuite import TOOLS, Cost

# ---------------------------------------------------------------- workload


@dataclass
class Step:
    new_tokens: int
    out_tokens: int
    tool: str | None        # tool name, or "sleep"
    reps: int = 0           # work units, or milliseconds for "sleep"
    cat: str = ""           # trace tool category, e.g. "shell" or "web"
    dur_s: float = 0.0      # recorded duration after caps; only Oracle offload reads it


@dataclass
class Request:
    rid: int
    steps: list[Step]
    gap_s: float = 0.0      # time before the session's next request


@dataclass
class Shape:
    """How trace requests are scaled down to fit a local model."""
    ctx_cap: int = 8192          # shrink the context when it would pass this
    summary_tokens: int = 1024   # context size after shrinking
    system_tokens: int = 2048    # prompt size of a session's first step
    max_new: int = 2048          # most new tokens per step
    max_out: int = 512           # most decoded tokens per step
    max_tool_s: float = 30.0     # longest tool call
    max_human_s: float = 0.0     # longest wait on a person; 0 drops them
    max_gap_s: float = 0.0       # longest gap between a session's requests


# The tools that replay each trace category. Shell calls use the smaller pandas job,
# which fits short calls better and needs less memory per agent.
TOOLMIX = {"shell": ["spin", "stream", "pandas-small"], "read": ["spin"], "edit": ["sleep"]}
TOOL_NAMES = {t for v in TOOLMIX.values() for t in v}


def build_requests(steps: pd.DataFrame, request_ids, tool_s: dict[str, Cost],
                   shape: Shape, seed: int = 0) -> list[Request]:
    """Turn trace requests into scripts to replay. tool_s holds each tool's Cost."""
    rng = random.Random(seed)
    gaps = request_gaps(steps) if shape.max_gap_s > 0 else {}
    out = []
    for rid in request_ids:
        rows = steps[steps.request_id == rid]
        script = []
        for r in rows.itertuples():
            new = min(int(r.new_tokens or 0), shape.max_new)
            outt = max(1, min(int(r.output_tokens or 1), shape.max_out))
            tool, reps, cat, d = None, 0, "", 0.0
            if not r.is_last and r.T_s > 0 and r.human_wait and shape.max_human_s > 0:
                cat = "human"
                d = min(r.T_s, shape.max_human_s)
                tool, reps = "sleep", int(d * 1000)
            elif not r.is_last and r.T_s > 0 and not r.human_wait:
                tools = r.tools if hasattr(r.tools, "__len__") else []
                cat = category(tools[0]) if len(tools) else "shell"
                d = min(r.T_s, shape.max_tool_s)
                choices = TOOLMIX.get(cat, ["sleep"])
                tool = rng.choice(choices)
                if tool != "sleep":
                    c = tool_s[tool]
                    reps = c.units(d)
                    if reps >= 1:
                        d = c.wall(reps)
                    else:
                        tool = "sleep"      # too short for the tool
                if tool == "sleep":
                    reps = int(d * 1000)
            script.append(Step(new, outt, tool, reps, cat, d))
        gap = min(gaps.get(int(rid), 0.0), shape.max_gap_s)
        out.append(Request(int(rid), script, gap))
    return out


def request_gaps(steps: pd.DataFrame) -> dict[int, float]:
    """Seconds between each request and the next one in the same session."""
    first = steps.groupby("request_id").agg(session=("session_id", "first"), t_in=("t_in", "min"),
                                            t_out=("t_out", "max")).sort_index()
    nxt_same = first.session.eq(first.session.shift(-1))
    gap = (first.t_in.shift(-1) - first.t_out).dt.total_seconds().clip(lower=0)
    return gap.where(nxt_same, 0.0).fillna(0.0).to_dict()


def sample_requests(steps: pd.DataFrame, n: int, seed: int = 0, min_tools: int = 1,
                    max_steps: int = 12) -> list[int]:
    g = steps.groupby("request_id").agg(n=("step", "size"), tools=("n_tool_calls", "sum"))
    ok = g[(g.tools >= min_tools) & (g.n <= max_steps)].index.to_list()
    return random.Random(seed).sample(ok, n)


# ---------------------------------------------------------------- policies


class Policy:
    """Scheduling hooks. This base class never waits (Unscheduled)."""

    def __init__(self):
        self.running: dict[int, str] = {}   # agent -> tool currently running

    async def before_chunk(self, agent: int, phase: str = "decode") -> None:
        pass

    def after_chunk(self, agent: int) -> None:
        """Called when the chunk let through by before_chunk has finished."""

    def tool_start(self, agent: int, tool: str) -> None:
        self.running[agent] = tool

    def tool_end(self, agent: int, tool: str) -> None:
        self.running.pop(agent, None)

    def llm_start(self, agent: int) -> None:
        pass

    def llm_end(self, agent: int) -> None:
        pass

    def chunk_size(self, agent: int, default: int | None) -> int | None:
        return default

    def prefill_piece(self, agent: int) -> int:
        """Prefill this agent's new tokens in pieces of this size (0 sends them at once)."""
        return 0


class Pause(Policy):
    """Always-pause: hold decode chunks while a tool runs, up to max_wait_s per chunk.
    With heavy, hold only for those tools (Selective-pause)."""

    def __init__(self, heavy: set[str] | None = None, max_wait_s: float = 2.0):
        super().__init__()
        self.heavy, self.max_wait_s = heavy, max_wait_s
        self.idle = asyncio.Event()
        self.idle.set()

    def _busy(self) -> bool:
        return any(t != "sleep" and (self.heavy is None or t in self.heavy)
                   for t in self.running.values())

    async def before_chunk(self, agent: int, phase: str = "decode") -> None:
        if self._busy():
            try:
                await asyncio.wait_for(self.idle.wait(), self.max_wait_s)
            except asyncio.TimeoutError:
                pass

    def tool_start(self, agent, tool):
        super().tool_start(agent, tool)
        if self._busy():
            self.idle.clear()

    def tool_end(self, agent, tool):
        super().tool_end(agent, tool)
        if not self._busy():
            self.idle.set()


# Tools whose interference profile shows they slow decode.
SLOWS_DECODE = {"stream"}
# Tools that GPU work slows down.
HEAVY_TOOLS = {"spin", "stream", "pandas", "pandas-small"}


class Foreground(Policy):
    """One interactive agent (agent 0) and background agents.

    Background agents start no model work while the interactive agent is in a model
    step (LLM priority), and they work in small pieces so they give way quickly. While
    the interactive agent runs a heavy tool, background model work is also limited:
      block    none at all (Block background LLM)
      busy=b   one chunk at a time, then a pause, so the GPU is busy at most a
               fraction b of the time (GPU cap b)
      gang_s   with busy, chunks that start within gang_s of each other run together
               as one batch (Batched GPU cap b)
    """

    def __init__(self, block: bool = False, busy: float | None = None,
                 gang_s: float | None = None, bg_chunk: int = 8, bg_piece: int = 256):
        super().__init__()
        self.block, self.busy, self.gang_s = block, busy, gang_s
        self.bg_chunk, self.bg_piece = bg_chunk, bg_piece
        self.fg_llm = False
        self.fg_tool: str | None = None
        self.inflight: set[int] = set()     # background agents running a capped chunk
        self.busy_t0 = 0.0                  # start of the current burst
        self.next_ok = 0.0                  # earliest start of the next burst
        self.cv = asyncio.Condition()
        self.clear = asyncio.Event()        # set when background model work may run
        self.clear.set()

    def _protecting(self) -> bool:
        return (self.block or self.busy is not None) and self.fg_tool in HEAVY_TOOLS

    def _update(self) -> None:
        if self.fg_llm or (self.block and self._protecting()):
            self.clear.clear()
        else:
            self.clear.set()
        self._notify()

    def _notify(self) -> None:
        async def go():
            async with self.cv:
                self.cv.notify_all()
        try:
            asyncio.get_running_loop().create_task(go())
        except RuntimeError:
            pass

    def chunk_size(self, agent: int, default: int | None) -> int | None:
        return default if agent == 0 else self.bg_chunk

    def prefill_piece(self, agent: int) -> int:
        return 0 if agent == 0 else self.bg_piece

    async def before_chunk(self, agent: int, phase: str = "decode") -> None:
        if agent == 0:
            return
        while True:
            await self.clear.wait()
            if self.busy is None or not self._protecting():
                return
            now = time.monotonic()
            join = (self.inflight and self.gang_s is not None
                    and now - self.busy_t0 <= self.gang_s)
            if self.inflight and not join:
                async with self.cv:
                    await self.cv.wait_for(lambda: not self.inflight or not self._protecting())
                continue
            dt = 0.0 if join else self.next_ok - now
            if dt > 0:
                try:                        # wake early if protection ends
                    async with self.cv:
                        await asyncio.wait_for(
                            self.cv.wait_for(lambda: not self._protecting()), dt)
                except asyncio.TimeoutError:
                    pass
                continue
            if not self.clear.is_set():
                continue
            if not self.inflight:
                self.busy_t0 = time.monotonic()
            self.inflight.add(agent)
            return

    def after_chunk(self, agent: int) -> None:
        if agent in self.inflight:
            self.inflight.discard(agent)
            if not self.inflight:
                now, b = time.monotonic(), self.busy
                self.next_ok = now + (now - self.busy_t0) * (1 - b) / b
            self._notify()

    def llm_start(self, agent: int) -> None:
        if agent == 0:
            self.fg_llm = True
            self._update()

    def llm_end(self, agent: int) -> None:
        if agent == 0:
            self.fg_llm = False
            self._update()

    def tool_start(self, agent, tool):
        super().tool_start(agent, tool)
        if agent == 0:
            self.fg_tool = tool
            self._update()

    def tool_end(self, agent, tool):
        super().tool_end(agent, tool)
        if agent == 0:
            self.fg_tool = None
            self._update()


# Names used in the results files, with the report's names.
POLICIES = {
    "naive": Policy,                                              # Unscheduled
    "stagger": Pause,                                             # Always-pause
    "selective": lambda: Pause(heavy=SLOWS_DECODE),               # Selective-pause
    "fg-lane": Foreground,                                        # LLM priority
    "fg-busy-50": lambda: Foreground(busy=0.5),                   # GPU cap 50%
    "fg-busy-25": lambda: Foreground(busy=0.25),                  # GPU cap 25%
    "fg-gang-50": lambda: Foreground(busy=0.5, gang_s=0.15),      # Batched GPU cap 50%
    "fg-lane-protect": lambda: Foreground(block=True),            # Block background LLM
}

# ---------------------------------------------------------------- KV residency

# Tool categories by how long they take in the trace: nearly all read, edit and plan
# calls end within 2 s, while half of web, subagent and human waits last 7 s or more.
NEVER_OFFLOAD = {"read", "edit", "plan"}
OFFLOAD_NOW = {"web", "subagent", "human"}


class SlotPool:
    """N agents share S server slots. An agent needs a slot for each model step.

    When an agent needs a slot and none is free, the mode decides what happens:
      resident  nothing: an agent keeps its slot until it finishes (Keep-resident)
      drop      take the slot of the idle agent used longest ago; that agent
                rebuilds its cache when it returns (Drop-and-recompute)
      lru       like drop, but save the cache to disk and restore it on return
      tool      take a slot only from an agent likely to stay away: at once for
                web, subagent and human waits, after tau seconds for other tools,
                never for read, edit and plan (Tool-aware offload)
      oracle    knows each tool's duration, takes the slot of the agent with the
                most time left, and restores it just before the tool ends
    """
    MODES = ("resident", "drop", "lru", "tool", "oracle")

    def __init__(self, client: Client, n_slots: int, mode: str, log: Log,
                 tau_s: float = 2.0, prefetch_lead_s: float = 1.0):
        assert mode in self.MODES, mode
        self.c, self.mode, self.log = client, mode, log
        self.tau, self.lead = tau_s, prefetch_lead_s
        self.free = list(range(n_slots))[::-1]
        self.slot_of: dict[int, int] = {}       # agent -> slot holding its cache
        self.saved: set[int] = set()            # agents whose cache is on disk
        self.busy: set[int] = set()             # agents in a model step
        self.idle: dict[int, tuple[float, str, float]] = {}   # agent -> (since, cat, dur_s)
        self.last_use: dict[int, float] = {}
        self.io = asyncio.Lock()                # one save or restore at a time
        self.changed = asyncio.Event()
        self.waiting = 0                        # agents blocked in acquire
        self.timers: list[asyncio.TimerHandle | asyncio.Task] = []

    # -- hooks called by Agent

    async def acquire(self, a: int, rid: int, step: int) -> int:
        """Return a slot holding a's cache, freeing and restoring slots as needed."""
        self.idle.pop(a, None)
        w0 = self.log.now()
        self.waiting += 1
        try:
            while a not in self.slot_of:
                async with self.io:
                    if a in self.slot_of:
                        break
                    slot = self.free.pop() if self.free else None
                    if slot is None and (v := self._victim(a)) is not None:
                        slot = await self._evict(v)
                    if slot is not None:
                        await self._load(a, slot, "restore")
                        break
                    self.changed.clear()
                await self.changed.wait()
        finally:
            self.waiting -= 1
        self.busy.add(a)
        if self.log.now() - w0 > 1e-3:
            self.log.add(agent=a, rid=rid, step=step, kind="slot_wait", t0=w0, t1=self.log.now())
        return self.slot_of[a]

    def release(self, a: int) -> None:
        """The model step is done, so the agent's slot may be taken."""
        self.busy.discard(a)
        self.last_use[a] = self.log.now()
        self._poke()

    def away(self, a: int, cat: str, dur_s: float) -> None:
        """The agent starts a tool call or a wait of category cat."""
        self.idle[a] = (self.log.now(), cat, dur_s)
        loop = asyncio.get_running_loop()
        if self.mode == "tool" and cat not in NEVER_OFFLOAD and cat not in OFFLOAD_NOW:
            self.timers.append(loop.call_later(self.tau, self._poke))
        if self.mode == "oracle" and dur_s >= self.tau:
            self.timers.append(loop.create_task(self._prefetch(a, dur_s - self.lead)))
        self._poke()

    def leave(self, a: int) -> None:
        """The agent is done: free its slot and file."""
        if a in self.slot_of:
            self.free.append(self.slot_of.pop(a))
        self.saved.discard(a)
        (SLOT_DIR / self._file(a)).unlink(missing_ok=True)
        self.idle.pop(a, None)
        self.busy.discard(a)
        self._poke()

    def close(self) -> None:
        for t in self.timers:
            t.cancel()

    # -- internals

    def _poke(self) -> None:
        self.changed.set()

    def _file(self, a: int) -> str:
        return f"agent{a}.bin"

    def _remaining(self, a: int) -> float:
        since, cat, dur = self.idle[a]
        el = self.log.now() - since
        if self.mode == "oracle":
            return dur - el
        if cat in OFFLOAD_NOW:
            return float("inf")
        if cat in NEVER_OFFLOAD:
            return 0.0
        return el      # the longer a tool has run, the longer it is likely to keep running

    def _victim(self, requester: int, min_left: float | None = None) -> int | None:
        idle = [a for a in self.slot_of if a not in self.busy and a != requester]
        if self.mode == "resident" or not idle:
            return None
        if self.mode in ("drop", "lru"):
            return min(idle, key=lambda a: self.last_use.get(a, 0.0))
        known = [a for a in idle if a in self.idle]
        ok = [a for a in known if self._remaining(a) >= (self.tau if min_left is None else min_left)]
        return max(ok, key=self._remaining) if ok else None

    async def _evict(self, v: int) -> int:
        slot = self.slot_of.pop(v)
        t0 = self.log.now()
        if self.mode == "drop":
            self.log.add(agent=v, rid=-1, step=-1, kind="drop", t0=t0, t1=t0)
            return slot
        r = await self.c.slot_save(slot, self._file(v))
        self.saved.add(v)
        self.log.add(agent=v, rid=-1, step=-1, kind="save", t0=t0, t1=self.log.now(),
                     n_tokens=r["n_tokens"], bytes=r["bytes"], server_ms=r["ms"])
        return slot

    async def _load(self, a: int, slot: int, kind: str) -> None:
        self.slot_of[a] = slot
        if a not in self.saved:
            return      # nothing saved: the next request rebuilds the cache
        t0 = self.log.now()
        r = await self.c.slot_restore(slot, self._file(a))
        self.saved.discard(a)
        # The cache is back in the slot, so delete the file.
        (SLOT_DIR / self._file(a)).unlink(missing_ok=True)
        self.log.add(agent=a, rid=-1, step=-1, kind=kind, t0=t0, t1=self.log.now(),
                     n_tokens=r["n_tokens"], bytes=r["bytes"], server_ms=r["ms"])

    async def _prefetch(self, a: int, after_s: float) -> None:
        """Restore a's cache just before its tool ends, into a free slot or the slot of an
        agent that will stay away longer. Agents already waiting for a slot go first."""
        await asyncio.sleep(max(0.0, after_s))
        async with self.io:
            if a not in self.saved or a not in self.idle or self.waiting:
                return
            slot = self.free.pop() if self.free else None
            if slot is None:
                v = self._victim(a, min_left=self._remaining(a) + self.tau)
                if v is None:
                    return
                slot = await self._evict(v)
            await self._load(a, slot, "prefetch")

# ---------------------------------------------------------------- runtime


@dataclass
class Log:
    t0: float = field(default_factory=time.perf_counter)
    rows: list[dict] = field(default_factory=list)

    def now(self) -> float:
        return time.perf_counter() - self.t0

    def add(self, **kw) -> None:
        self.rows.append(kw)

    def df(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


async def run_tool(tool: str, reps: int) -> None:
    if tool == "sleep":
        await asyncio.sleep(reps / 1000)
        return
    t = TOOLS[tool]
    # A synthetic tool does all its units in one run; a fixed program runs reps times.
    for argv in [t.cmd(reps)] if t.n else [t.cmd()] * reps:
        if t.reset:
            r = await asyncio.create_subprocess_exec(*t.reset, cwd=t.cwd,
                                                     stdout=asyncio.subprocess.DEVNULL,
                                                     stderr=asyncio.subprocess.DEVNULL)
            await r.wait()
        p = await asyncio.create_subprocess_exec(*argv, cwd=t.cwd,
                                                 stdout=asyncio.subprocess.DEVNULL,
                                                 stderr=asyncio.subprocess.DEVNULL,
                                                 start_new_session=True)
        try:
            await p.wait()
        except asyncio.CancelledError:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise


class Agent:
    def __init__(self, aid: int, client: Client, policy: Policy, log: Log, shape: Shape,
                 chunk: int | None, pool: SlotPool):
        self.aid, self.c, self.pol, self.log, self.shape = aid, client, policy, log, shape
        self.chunk, self.pool = chunk, pool
        self.ctx: list[int] = []
        self.rng = random.Random(aid)

    def _fresh(self, n: int) -> list[int]:
        # Only the token count matters, so the ids are random.
        return [self.rng.randrange(1000, 30000) for _ in range(n)]

    async def llm_step(self, rid: int, i: int, step: Step) -> None:
        new = self._fresh(self.shape.system_tokens if not self.ctx else step.new_tokens)
        if len(self.ctx) + len(new) + step.out_tokens > self.shape.ctx_cap:
            self.ctx = self._fresh(self.shape.summary_tokens)   # shrink the context
            self.log.add(agent=self.aid, rid=rid, step=i, kind="compact", t0=self.log.now(),
                         t1=self.log.now())
        self.ctx += new
        slot = await self.pool.acquire(self.aid, rid, i)
        self.pol.llm_start(self.aid)
        try:
            await self._prefill_pieces(rid, i, slot, len(new))
            await self._decode(rid, i, step, slot)
        finally:
            self.pol.llm_end(self.aid)
            self.pool.release(self.aid)

    async def _prefill_pieces(self, rid: int, i: int, slot: int, n_new: int) -> None:
        """Prefill the new tokens in pieces if the policy asks, so it can pause the agent
        between pieces. The last piece is sent with the first decode chunk."""
        piece = self.pol.prefill_piece(self.aid)
        if piece <= 0 or n_new <= piece:
            return
        start = len(self.ctx) - n_new
        for end in range(start + piece, len(self.ctx), piece):
            w0 = self.log.now()
            await self.pol.before_chunk(self.aid, "prefill")
            t0 = self.log.now()
            if t0 - w0 > 1e-3:
                self.log.add(agent=self.aid, rid=rid, step=i, kind="wait", t0=w0, t1=t0)
            try:
                r = await self.c.complete(self.ctx[:end], 0, slot=slot)
            finally:
                self.pol.after_chunk(self.aid)
            self.log.add(agent=self.aid, rid=rid, step=i, kind="prefill", t0=t0,
                         t1=self.log.now(), n_prefill=r["n_prefill"], n_decode=0,
                         prefill_ms=r["prefill_ms"], decode_ms=0.0)

    async def _decode(self, rid: int, i: int, step: Step, slot: int) -> None:
        left, first = step.out_tokens, True
        chunk = self.pol.chunk_size(self.aid, self.chunk)
        while left > 0:
            n = left if chunk is None else min(chunk, left)
            w0 = self.log.now()
            await self.pol.before_chunk(self.aid, "prefill" if first else "decode")
            t0 = self.log.now()
            if t0 - w0 > 1e-3:
                self.log.add(agent=self.aid, rid=rid, step=i, kind="wait", t0=w0, t1=t0)
            try:
                r = await self.c.complete(self.ctx, n, slot=slot)
            finally:
                self.pol.after_chunk(self.aid)
            self.log.add(agent=self.aid, rid=rid, step=i, kind="prefill" if first else "decode",
                         t0=t0, t1=self.log.now(), n_prefill=r["n_prefill"],
                         n_decode=r["n_decode"], prefill_ms=r["prefill_ms"],
                         decode_ms=r["decode_ms"])
            self.ctx += r["tokens"] or self._fresh(n)
            left -= n
            first = False

    async def tool_step(self, rid: int, i: int, step: Step) -> None:
        tool = step.tool
        assert tool is not None
        t0 = self.log.now()
        self.pol.tool_start(self.aid, tool)
        self.pool.away(self.aid, step.cat or "shell", step.dur_s)
        try:
            await run_tool(tool, step.reps)
        finally:
            self.pol.tool_end(self.aid, tool)
        self.log.add(agent=self.aid, rid=rid, step=i, kind="tool", tool=tool, cat=step.cat,
                     reps=step.reps, dur_s=step.dur_s, t0=t0, t1=self.log.now())

    async def run(self, requests: list[Request], loop: bool = False) -> None:
        """Replay the requests in order; with loop, start over until cancelled."""
        try:
            while True:
                await self._run_once(requests)
                if not loop:
                    break
        finally:
            self.pool.leave(self.aid)

    async def _run_once(self, requests: list[Request]) -> None:
        for req in requests:
            t0 = self.log.now()
            for i, s in enumerate(req.steps):
                await self.llm_step(req.rid, i, s)
                if s.tool:
                    await self.tool_step(req.rid, i, s)
            self.log.add(agent=self.aid, rid=req.rid, step=-1, kind="request", t0=t0,
                         t1=self.log.now(), ctx=len(self.ctx))
            if req.gap_s > 0 and req is not requests[-1]:
                g0 = self.log.now()
                self.pool.away(self.aid, "human", req.gap_s)
                await asyncio.sleep(req.gap_s)
                self.log.add(agent=self.aid, rid=req.rid, step=-1, kind="gap", t0=g0,
                             t1=self.log.now())


async def replay(url: str, per_agent: list[list[Request]], policy: Policy, shape: Shape,
                 chunk: int | None = 32, n_slots: int | None = None,
                 offload: str = "resident", tau_s: float = 2.0,
                 background: bool = False) -> pd.DataFrame:
    """Run one agent per entry of per_agent and return the event log.

    n_slots defaults to one per agent. offload is the SlotPool mode. With background,
    the other agents repeat their requests until agent 0 finishes, then stop.
    """
    log = Log()
    client = Client(url)
    pool = SlotPool(client, n_slots or len(per_agent), offload, log, tau_s)
    agents = [Agent(a, client, policy, log, shape, chunk, pool) for a in range(len(per_agent))]
    try:
        if background:
            bg = [asyncio.create_task(ag.run(reqs, loop=True))
                  for ag, reqs in zip(agents[1:], per_agent[1:])]
            try:
                await agents[0].run(per_agent[0])
            finally:
                for t in bg:
                    t.cancel()
                await asyncio.gather(*bg, return_exceptions=True)
        else:
            await asyncio.gather(*(ag.run(reqs) for ag, reqs in zip(agents, per_agent)))
    finally:
        pool.close()
        await client.close()
    return log.df()


def tokens_match(solo: pd.DataFrame, log: pd.DataFrame) -> bool:
    """Check that every step decoded as many tokens as in the solo run."""
    def per_step(d):
        d = d[d.kind.isin(["prefill", "decode"])]
        return d.groupby(["rid", "step"]).n_decode.sum()
    s, g = per_step(solo), per_step(log)
    return bool(g.index.isin(s.index).all() and (g == s.loc[g.index]).all())


def summarize(log: pd.DataFrame) -> dict:
    req = log[log.kind == "request"]
    act = req.t1 - req.t0
    makespan = log.t1.max()
    llm = log[log.kind.isin(["prefill", "decode"])]

    def total(kind: str) -> float:
        d = log[log.kind == kind]
        return float((d.t1 - d.t0).sum()) if len(d) else 0.0

    def count(kind: str) -> int:
        return int((log.kind == kind).sum())

    return {
        "agents": log.agent.nunique(),
        "requests": len(req),
        "makespan_s": makespan,
        "throughput_rpm": len(req) / makespan * 60,
        "active_p50_s": act.median(),
        "active_p95_s": act.quantile(0.95),
        "decode_tps": llm.n_decode.sum() / (llm.decode_ms.sum() / 1000) if len(llm) else 0,
        "prefill_tokens": int(llm.n_prefill.sum()) if len(llm) else 0,
        "prefill_s": float(llm.prefill_ms.sum() / 1000) if len(llm) else 0.0,
        "tool_s": total("tool"),
        "wait_s": total("wait"),
        "slot_wait_s": total("slot_wait"),
        "n_save": count("save"), "save_s": total("save"),
        "n_restore": count("restore"), "restore_s": total("restore"),
        "n_prefetch": count("prefetch"), "prefetch_s": total("prefetch"),
        "n_drop": count("drop"),
    }
