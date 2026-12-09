"""Multi-agent replay runtime.

N agents share one llama-server. Each agent replays recorded TraceLab requests:
for every step it prefills the step's new tokens, decodes exactly the recorded
output tokens, then runs the tool work mapped from the recorded tool call.
A Policy decides when decode chunks and tools may start. A SlotPool decides
which agents keep their KV cache in one of the server's S slots; with fewer
slots than agents, an idle agent's KV is dropped or saved to SSD (see SlotPool).

Tools are matched by *work*, not time: a call of recorded duration D runs the k
units of fixed work whose calibrated alone time s0 + k*u is closest to D, so
contention stretches it (toolsuite.Cost). A call shorter than s0 + u/2 cannot be
represented by the tool and is replayed as a sleep of D; in TraceLab 60% of shell
steps last under 2 s but they hold under 1% of shell time. Waits that contention
cannot slow (web, human, subagent) are plain sleeps.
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
from agentsched.tools import category
from agentsched.toolsuite import TOOLS, Cost

# ---------------------------------------------------------------- workload


@dataclass
class Step:
    new_tokens: int
    out_tokens: int
    tool: str | None        # suite tool name, or "sleep"
    reps: int = 0           # tool work units (or sleep seconds * 1000 for "sleep")
    cat: str = ""           # trace tool category ("shell", "web", "human", ...)
    dur_s: float = 0.0      # recorded duration after caps; known only to the oracle


@dataclass
class Request:
    rid: int
    steps: list[Step]
    gap_s: float = 0.0      # human think time before the session's next request


@dataclass
class Shape:
    """How trace requests are rescaled to fit a local model and a time budget."""
    ctx_cap: int = 8192          # compact the context when it would exceed this
    summary_tokens: int = 1024   # context size right after compaction
    system_tokens: int = 2048    # prefill of the first step of a session
    max_new: int = 2048          # cap on tokens appended per step
    max_out: int = 512           # cap on tokens decoded per step
    max_tool_s: float = 30.0     # cap on one recorded tool duration
    time_scale: float = 1.0      # multiply recorded tool durations
    max_human_s: float = 0.0     # replay human waits (as sleeps) up to this; 0 = drop them
    max_gap_s: float = 0.0       # replay gaps between a session's requests up to this


# Which suite tool stands for each trace category. "sleep" = pure wait. The synthetic
# mix uses the 8M-row pandas job: 0.33 s units fit short calls better than 1.1 s
# units, and N agents running it at once need 0.85 GB each instead of 2.4 GB.
TOOLMIX = {
    "synthetic": {"shell": ["spin", "stream", "pandas-small"], "read": ["spin"],
                  "edit": ["sleep"]},
    "real": {"shell": ["compile", "test", "pandas", "build"], "read": ["grep"], "edit": ["sleep"]},
}


def build_requests(steps: pd.DataFrame, request_ids, tool_s: dict[str, Cost],
                   shape: Shape, mix: str = "synthetic", seed: int = 0) -> list[Request]:
    """Turn trace requests into replayable scripts. tool_s: each tool's calibrated Cost."""
    rng = random.Random(seed)
    table = TOOLMIX[mix]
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
                d = min(r.T_s, shape.max_human_s) * shape.time_scale
                tool, reps = "sleep", int(d * 1000)
            elif not r.is_last and r.T_s > 0 and not r.human_wait:
                tools = r.tools if hasattr(r.tools, "__len__") else []
                cat = category(tools[0]) if len(tools) else "shell"
                d = min(r.T_s, shape.max_tool_s) * shape.time_scale
                choices = table.get(cat, ["sleep"])
                tool = rng.choice(choices)
                if tool != "sleep":
                    c = tool_s[tool]
                    reps = c.units(d)
                    if reps >= 1:
                        d = c.wall(reps)
                    else:
                        tool = "sleep"      # shorter than the tool can be: a plain wait
                if tool == "sleep":
                    reps = int(d * 1000)
            script.append(Step(new, outt, tool, reps, cat, d))
        gap = min(gaps.get(int(rid), 0.0), shape.max_gap_s) * shape.time_scale
        out.append(Request(int(rid), script, gap))
    return out


def request_gaps(steps: pd.DataFrame) -> dict[int, float]:
    """Seconds from a request's last output to the next request's first input, same session."""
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
    """Scheduling hooks. The default is Naive: never wait."""
    name = "naive"

    def __init__(self):
        self.running: dict[int, str] = {}   # agent -> tool currently running

    async def before_chunk(self, agent: int, phase: str = "decode") -> None:
        pass

    async def before_tool(self, agent: int, tool: str) -> None:
        pass

    def tool_start(self, agent: int, tool: str) -> None:
        self.running[agent] = tool

    def tool_end(self, agent: int, tool: str) -> None:
        self.running.pop(agent, None)

    def llm_start(self, agent: int) -> None:
        pass

    def llm_end(self, agent: int) -> None:
        pass

    def tool_proc(self, agent: int, proc) -> None:
        """A tool process (its own process group) has started for `agent`."""

    def chunk_size(self, agent: int, default: int | None) -> int | None:
        return default

    def after_chunk(self, agent: int) -> None:
        """Called when the chunk admitted by before_chunk has finished."""

    def prefill_piece(self, agent: int) -> int:
        """Send this agent's new prompt tokens in pieces of this size (0 = at once)."""
        return 0


class Stagger(Policy):
    """Pause decoding while any non-sleep tool runs, up to max_wait_s per chunk."""
    name = "stagger"

    def __init__(self, max_wait_s: float = 2.0, heavy: set[str] | None = None):
        super().__init__()
        self.max_wait_s = max_wait_s
        self.heavy = heavy  # None = every tool except sleep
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


class Selective(Stagger):
    """Stagger, but pause decoding only for tools whose data card shows they slow decode.

    GB10 cards (results/interference/NVIDIA-GB10): the bandwidth hog `stream` slows decode
    1.45-1.56x; spin, pandas and pandas-small stay within 5%. So decode keeps running
    beside those, and pauses (up to max_wait_s per chunk) only while `stream` runs.
    The real-program tools (compile, build, test) have no cards yet and count as light.
    """
    name = "selective"
    HEAVY = frozenset({"stream"})

    def __init__(self, max_wait_s: float = 2.0):
        super().__init__(max_wait_s, heavy=set(self.HEAVY))


HEAVY_TOOLS = {"spin", "stream", "stream-1", "stream-2", "stream-4", "pandas", "pandas-small"}


class Foreground(Policy):
    """One interactive agent (agent 0) and background agents that fill its gaps.

    prio        while the foreground is in an LLM step, background agents do not
                start new decode chunks (they leave the batch)
    suspend     while the foreground generates, background tools in `hold` are
                paused: new ones wait to start, running ones get SIGSTOP
    tool_hold   also hold them while the foreground runs a heavy tool of its own
    protect     limit background LLM work while the foreground runs a tool in
                protect_set (default PROTECT): on this SoC GPU work slows CPU tools.
                protect_k background agents may still run LLM steps (0 = none), and
                protect_phase "prefill" blocks only prefill (decode continues)
    protect_duty instead of blocking, let background LLM chunks start only in the
                first `protect_duty` of every `duty_period` seconds while protecting,
                capping the GPU's busy fraction (and its share of the SoC power budget)
    protect_busy  measured version of the same cap: while protecting, one background
                chunk runs at a time, and after a chunk that took t seconds the next
                one waits t*(1-b)/b, so the GPU is busy at most a fraction b of the time
    gang_s      with protect_busy: background chunks that ask within gang_s of the
                first one join its burst, so they decode as one batch; the next burst
                waits (burst length)*(1-b)/b. Batched decode costs about the same GPU
                time as one stream, so this buys background work for free
    bg_chunk    background decode chunk (tokens), so it yields to the foreground fast
    bg_piece    background prefills are sent in pieces of this many tokens, so a
                long prefill cannot block the foreground for more than one piece
    """
    name = "foreground"
    SUSPEND = {"stream", "stream-1", "stream-2", "stream-4"}
    PROTECT = {"pandas", "pandas-small"}

    def __init__(self, suspend: bool = True, protect: bool = False, prio: bool = False,
                 tool_hold: bool = False, hold: set[str] | None = None,
                 protect_set: set[str] | None = None, protect_k: int = 0,
                 protect_phase: str = "all", protect_duty: float | None = None,
                 duty_period: float = 2.0, protect_busy: float | None = None,
                 gang_s: float | None = None,
                 bg_chunk: int | None = None, bg_piece: int = 0, fg: int = 0):
        super().__init__()
        self.fg, self.suspend, self.protect, self.prio = fg, suspend, protect, prio
        self.tool_hold, self.bg_chunk, self.bg_piece = tool_hold, bg_chunk, bg_piece
        self.hold = self.SUSPEND if hold is None else hold
        self.protect_set = self.PROTECT if protect_set is None else protect_set
        self.protect_k, self.protect_phase = protect_k, protect_phase
        self.protect_duty, self.duty_period = protect_duty, duty_period
        self.protect_busy = protect_busy
        self.gang_s = gang_s
        self.inflight: set[int] = set()     # background agents running paced chunks
        self.busy_t0 = 0.0                  # start of the current burst
        self.next_ok = 0.0                  # earliest start of the next paced chunk
        self.bg_llm: set[int] = set()      # background agents admitted while protecting
        self.cv = asyncio.Condition()
        self.fg_llm = False
        self.fg_tool: str | None = None
        self.clear = asyncio.Event()        # set = background may decode
        self.clear.set()
        self.tools_ok = asyncio.Event()     # set = background may start held tools
        self.tools_ok.set()
        self.procs: dict[int, object] = {}  # background agent -> running tool process
        self.stopped: set[int] = set()

    def _holding(self) -> bool:
        return self.suspend and (self.fg_llm or (self.tool_hold and self.fg_tool in self.hold))

    def _protecting(self) -> bool:
        return self.protect and self.fg_tool in self.protect_set

    def _update(self) -> None:
        block = self.prio and self.fg_llm
        self.clear.clear() if block else self.clear.set()
        if not self._protecting():
            self.bg_llm.clear()
        self._notify()
        if self._holding():
            self.tools_ok.clear()
            for a, t in self.running.items():
                if a != self.fg and t in self.hold and a not in self.stopped:
                    self._signal(a, signal.SIGSTOP)
                    self.stopped.add(a)
        else:
            self.tools_ok.set()
            for a in list(self.stopped):
                self._signal(a, signal.SIGCONT)
            self.stopped.clear()

    def _signal(self, a: int, sig) -> None:
        p = self.procs.get(a)
        if p is not None and p.returncode is None:
            try:
                os.killpg(p.pid, sig)
            except ProcessLookupError:
                pass

    def chunk_size(self, agent: int, default: int | None) -> int | None:
        return default if agent == self.fg or self.bg_chunk is None else self.bg_chunk

    def prefill_piece(self, agent: int) -> int:
        return 0 if agent == self.fg else self.bg_piece

    def _notify(self) -> None:
        async def go():
            async with self.cv:
                self.cv.notify_all()
        try:
            asyncio.get_running_loop().create_task(go())
        except RuntimeError:
            pass

    def _admit(self, agent: int, phase: str) -> bool:
        if not self._protecting():
            return True
        if self.protect_duty is not None or self.protect_busy is not None:
            return True                     # limited in time instead
        if self.protect_phase == "prefill" and phase != "prefill":
            return True
        if agent in self.bg_llm:
            return True
        if len(self.bg_llm) < self.protect_k:
            self.bg_llm.add(agent)
            return True
        return False

    async def _duty_wait(self) -> bool:
        """Sleep until the duty window is open; True if it had to wait."""
        waited = False
        while self.protect_duty is not None and self._protecting():
            t = time.monotonic() % self.duty_period
            if t < self.protect_duty * self.duty_period:
                break
            waited = True
            await asyncio.sleep(self.duty_period - t)
        return waited

    async def before_chunk(self, agent: int, phase: str = "decode") -> None:
        if agent == self.fg:
            return
        while True:
            await self.clear.wait()
            if self._admit(agent, phase):
                if await self._duty_wait():
                    continue                # state may have changed while asleep
                if self.protect_busy is not None and self._protecting():
                    now = time.monotonic()
                    join = (self.inflight and self.gang_s is not None
                            and now - self.busy_t0 <= self.gang_s)
                    if self.inflight and not join:
                        async with self.cv:
                            await self.cv.wait_for(
                                lambda: not self.inflight or not self._protecting())
                        continue
                    dt = 0.0 if join else self.next_ok - now
                    if dt > 0:
                        try:                # wake early if protection ends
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
                if self.clear.is_set():
                    return
                continue
            async with self.cv:
                await self.cv.wait_for(lambda: self._admit(agent, phase))
            if self.clear.is_set():
                return

    async def before_tool(self, agent: int, tool: str) -> None:
        if agent != self.fg and self.suspend and tool in self.hold:
            await self.tools_ok.wait()

    def after_chunk(self, agent: int) -> None:
        if agent in self.inflight:
            self.inflight.discard(agent)
            if not self.inflight:
                now, b = time.monotonic(), self.protect_busy
                self.next_ok = now + (now - self.busy_t0) * (1 - b) / b
            self._notify()

    def llm_start(self, agent: int) -> None:
        if agent == self.fg:
            self.fg_llm = True
            self._update()

    def llm_end(self, agent: int) -> None:
        if agent == self.fg:
            self.fg_llm = False
            self._update()
        elif agent in self.bg_llm:
            self.bg_llm.discard(agent)
            self._notify()

    def tool_start(self, agent, tool):
        super().tool_start(agent, tool)
        if agent == self.fg:
            self.fg_tool = tool
            self._update()

    def tool_end(self, agent, tool):
        super().tool_end(agent, tool)
        self.procs.pop(agent, None)
        self.stopped.discard(agent)
        if agent == self.fg:
            self.fg_tool = None
            self._update()

    def tool_proc(self, agent, proc) -> None:
        if agent != self.fg:
            self.procs[agent] = proc
            if agent in self.stopped or (self._holding() and self.running.get(agent) in self.hold):
                self._signal(agent, signal.SIGSTOP)   # started just as the hold began
                self.stopped.add(agent)


def foreground(variant: str) -> Foreground:
    """Named variants used by experiments/foreground.py."""
    return {
        "fg-suspend": lambda: Foreground(suspend=True),
        "fg-protect": lambda: Foreground(suspend=True, protect=True),
        "fg-prio": lambda: Foreground(suspend=False, prio=True),
        "fg-all": lambda: Foreground(suspend=True, protect=True, prio=True),
        # exclusive LLM lane: prio plus fast-yielding background chunks and prefills
        "fg-lane": lambda: Foreground(suspend=False, prio=True, bg_chunk=8, bg_piece=256),
        # fg-lane plus no background LLM work while the foreground runs a heavy tool
        "fg-lane-protect": lambda: Foreground(suspend=False, prio=True, protect=True,
                                              protect_set=HEAVY_TOOLS, bg_chunk=8, bg_piece=256),
        # knob between fg-lane-hold and fg-lane-protect
        "fg-protect-k1": lambda: Foreground(suspend=True, prio=True, tool_hold=True,
                                            hold=HEAVY_TOOLS, protect=True,
                                            protect_set=HEAVY_TOOLS, protect_k=1,
                                            bg_chunk=8, bg_piece=256),
        "fg-protect-prefill": lambda: Foreground(suspend=True, prio=True, tool_hold=True,
                                                 hold=HEAVY_TOOLS, protect=True,
                                                 protect_set=HEAVY_TOOLS, protect_phase="prefill",
                                                 bg_chunk=8, bg_piece=256),
        **{f"fg-duty-{int(d * 100)}": (lambda d=d: Foreground(
            suspend=True, prio=True, tool_hold=True, hold=HEAVY_TOOLS, protect=True,
            protect_set=HEAVY_TOOLS, protect_duty=d, bg_chunk=8, bg_piece=256))
           for d in (0.1, 0.25, 0.5)},
        **{f"fg-busy-{int(b * 100)}": (lambda b=b: Foreground(
            suspend=True, prio=True, tool_hold=True, hold=HEAVY_TOOLS, protect=True,
            protect_set=HEAVY_TOOLS, protect_busy=b, bg_chunk=8, bg_piece=256))
           for b in (0.1, 0.25, 0.5)},
        # ganged bursts; "-free" never pauses background CPU tools
        **{f"fg-gang-{int(b * 100)}{'-free' if free else ''}": (lambda b=b, free=free: Foreground(
            suspend=not free, prio=True, tool_hold=not free, hold=HEAVY_TOOLS, protect=True,
            protect_set=HEAVY_TOOLS, protect_busy=b, gang_s=0.15, bg_chunk=8, bg_piece=256))
           for b in (0.25, 0.5) for free in (False, True)},
        "fg-busy-25-free": lambda: Foreground(
            suspend=False, prio=True, protect=True, protect_set=HEAVY_TOOLS,
            protect_busy=0.25, bg_chunk=8, bg_piece=256),
        # fg-lane plus holding background heavy tools while the foreground is busy
        "fg-lane-hold": lambda: Foreground(suspend=True, prio=True, tool_hold=True,
                                           hold=HEAVY_TOOLS, bg_chunk=8, bg_piece=256),
    }[variant]()


class Gate(Policy):
    """Phase-aware admission: all KV stays resident, but at most `llm` agents run an
    LLM step and at most `tools` heavy CPU tools run at once. An agent keeps its LLM
    place for the whole step (prefill and every decode chunk). Waits (sleep, web,
    subagent) are never limited, so agents in them overlap freely."""
    name = "gate"
    HEAVY = {"spin", "stream", "stream-1", "stream-2", "stream-4", "pandas", "pandas-small"}

    def __init__(self, llm: int = 2, tools: int = 1):
        super().__init__()
        self.k_llm, self.k_tools = llm, tools
        self.llm: set[int] = set()
        self.cv = asyncio.Condition()

    def _heavy(self) -> int:
        return sum(t in self.HEAVY for t in self.running.values())

    async def before_chunk(self, agent: int, phase: str = "decode") -> None:
        if agent in self.llm:
            return
        async with self.cv:
            await self.cv.wait_for(lambda: len(self.llm) < self.k_llm)
            self.llm.add(agent)

    async def before_tool(self, agent: int, tool: str) -> None:
        if tool not in self.HEAVY:
            return
        async with self.cv:
            await self.cv.wait_for(lambda: self._heavy() < self.k_tools)
            self.running[agent] = tool      # reserve before anyone else passes

    def _wake(self) -> None:
        async def notify():
            async with self.cv:
                self.cv.notify_all()
        asyncio.get_event_loop().create_task(notify())

    def llm_end(self, agent: int) -> None:
        self.llm.discard(agent)
        self._wake()

    def tool_end(self, agent, tool):
        super().tool_end(agent, tool)
        self._wake()


def gate(spec: str) -> Gate:
    """'gate-L-T': at most L agents in LLM steps and T heavy tools at once."""
    _, l, t = spec.split("-")
    return Gate(int(l), int(t))


POLICIES = {"naive": Policy, "stagger": Stagger, "selective": Selective,
            "fg-suspend": lambda: foreground("fg-suspend"),
            "fg-protect": lambda: foreground("fg-protect"), "fg-prio": lambda: foreground("fg-prio"),
            "fg-all": lambda: foreground("fg-all"),
            "fg-lane": lambda: foreground("fg-lane"),
            "fg-lane-hold": lambda: foreground("fg-lane-hold"),
            "fg-lane-protect": lambda: foreground("fg-lane-protect"),
            "fg-protect-k1": lambda: foreground("fg-protect-k1"),
            "fg-protect-prefill": lambda: foreground("fg-protect-prefill"),
            **{f"fg-{k}-{d}": (lambda k=k, d=d: foreground(f"fg-{k}-{d}"))
               for k in ("duty", "busy") for d in (10, 25, 50)},
            **{v: (lambda v=v: foreground(v)) for v in
               ("fg-gang-25", "fg-gang-50", "fg-gang-25-free", "fg-gang-50-free",
                "fg-busy-25-free")},
            **{f"gate-{l}-{t}": (lambda l=l, t=t: Gate(l, t)) for l in (1, 2, 3, 4) for t in (1, 2, 4)}}

# ---------------------------------------------------------------- KV residency

# Tool categories by how long the agent usually stays away (TraceLab p50/p90,
# results/workload/tool_categories.csv). read/edit/plan return in well under 2 s
# at p90, so offloading them only thrashes; web/subagent/human have p50 >= 7 s.
NEVER_OFFLOAD = {"read", "edit", "plan"}
OFFLOAD_NOW = {"web", "subagent", "human"}


class SlotPool:
    """N agents share S server slots; an agent holds a slot for each LLM step.

    The mode decides what happens when an agent needs a slot and none is free:
      resident  never evict: an agent keeps its slot until its last request ends
                (with S < N this is an admission limit of S agents)
      drop      evict the least recently used idle agent; it re-prefills on return
      lru       like drop, but save the victim's KV to SSD and restore it on
                return. This is Hibana's reactive policy.
      tool      evict only agents expected to stay away: in a web/subagent/human
                wait at once, in shell or other tools after tau seconds (ski
                rental); never in read/edit/plan. Save to SSD, restore on return.
      oracle    knows each tool's duration: evicts agents with >= tau left, the
                longest first, and prefetches their KV back before the tool ends.

    Slot actions run on the server's main loop, so a save or restore stalls every
    agent's decode for its duration; that cost is part of what is measured.
    """
    MODES = ("resident", "drop", "lru", "tool", "oracle")

    def __init__(self, client: Client, n_slots: int, mode: str, log: Log,
                 tau_s: float = 2.0, prefetch_lead_s: float = 1.0):
        assert mode in self.MODES, mode
        self.c, self.mode, self.log = client, mode, log
        self.tau, self.lead = tau_s, prefetch_lead_s
        self.free = list(range(n_slots))[::-1]
        self.slot_of: dict[int, int] = {}       # agent -> slot holding its KV
        self.saved: set[int] = set()            # agents whose KV is on SSD
        self.busy: set[int] = set()             # agents in an LLM step (slot pinned)
        self.idle: dict[int, tuple[float, str, float]] = {}   # agent -> (since, cat, dur_s)
        self.last_use: dict[int, float] = {}
        self.io = asyncio.Lock()                # one residency change at a time
        self.changed = asyncio.Event()
        self.waiting = 0                        # agents blocked in acquire
        self.timers: list[asyncio.TimerHandle | asyncio.Task] = []

    # -- hooks called by Agent

    async def acquire(self, a: int, rid: int, step: int) -> int:
        """Return a slot holding a's KV, evicting and restoring as needed."""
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
        """LLM step done; the agent's slot may now be taken from it."""
        self.busy.discard(a)
        self.last_use[a] = self.log.now()
        self._poke()

    def away(self, a: int, cat: str, dur_s: float) -> None:
        """The agent starts a tool or human wait of category cat."""
        self.idle[a] = (self.log.now(), cat, dur_s)
        loop = asyncio.get_running_loop()
        if self.mode == "tool" and cat not in NEVER_OFFLOAD and cat not in OFFLOAD_NOW:
            self.timers.append(loop.call_later(self.tau, self._poke))
        if self.mode == "oracle" and dur_s >= self.tau:
            self.timers.append(loop.create_task(self._prefetch(a, dur_s - self.lead)))
        self._poke()

    def leave(self, a: int) -> None:
        """The agent has no more requests; free its slot and file."""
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
        return el      # heavy tail: expected remaining grows with time already waited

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
            return      # fresh or dropped: the next completion prefills everything
        t0 = self.log.now()
        r = await self.c.slot_restore(slot, self._file(a))
        self.saved.discard(a)
        # The KV is back in the slot; drop the file and its page-cache copy.
        (SLOT_DIR / self._file(a)).unlink(missing_ok=True)
        self.log.add(agent=a, rid=-1, step=-1, kind=kind, t0=t0, t1=self.log.now(),
                     n_tokens=r["n_tokens"], bytes=r["bytes"], server_ms=r["ms"])

    async def _prefetch(self, a: int, after_s: float) -> None:
        """Bring a's KV back shortly before its tool ends. Agents already blocked in
        acquire go first; otherwise take a free slot, or swap with an idle agent that
        will stay away longer than tau after a returns."""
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


async def run_tool(tool: str, reps: int, on_proc=None) -> None:
    if tool == "sleep":
        await asyncio.sleep(reps / 1000)
        return
    t = TOOLS[tool]
    # A scalable tool does all its units in one process; a fixed program runs reps times.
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
        if on_proc:
            on_proc(p)
        try:
            await p.wait()
        except asyncio.CancelledError:
            for sig in (signal.SIGCONT, signal.SIGKILL):   # it may be stopped
                try:
                    os.killpg(p.pid, sig)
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
        # Arbitrary in-vocabulary ids; content does not matter, only counts.
        return [self.rng.randrange(1000, 30000) for _ in range(n)]

    async def llm_step(self, rid: int, i: int, step: Step) -> None:
        new = self._fresh(self.shape.system_tokens if not self.ctx else step.new_tokens)
        if len(self.ctx) + len(new) + step.out_tokens > self.shape.ctx_cap:
            self.ctx = self._fresh(self.shape.summary_tokens)   # compaction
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
        """Prefill all but the last piece of the new tokens in policy-sized pieces, each
        behind before_chunk, so the scheduler can preempt between pieces."""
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
        w0 = self.log.now()
        await self.pol.before_tool(self.aid, tool)
        t0 = self.log.now()
        if t0 - w0 > 1e-3:
            self.log.add(agent=self.aid, rid=rid, step=i, kind="wait", t0=w0, t1=t0)
        self.pol.tool_start(self.aid, tool)
        self.pool.away(self.aid, step.cat or "shell", step.dur_s)
        try:
            await run_tool(tool, step.reps, lambda p: self.pol.tool_proc(self.aid, p))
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
    """Run one agent per entry of per_agent; returns the event log.

    n_slots: server slots (default one per agent). offload: SlotPool mode used when
    agents outnumber slots; the server needs --slot-save-path for lru/tool/oracle.
    background: agent 0 is the foreground; the others repeat their requests until
    it finishes and are then cancelled (unfinished steps are not logged).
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
    """Correctness: every step decodes the same number of tokens as in the solo run."""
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
