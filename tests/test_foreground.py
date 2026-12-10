import asyncio

import psutil
import pytest

from agentsched.replay import Foreground, run_tool


def status(pid):
    try:
        return psutil.Process(pid).status()
    except psutil.NoSuchProcess:
        return "gone"


def test_suspend_stops_background_tool_during_foreground_step():
    async def go():
        pol = Foreground(suspend=True)
        procs = []

        def on_proc(p):
            procs.append(p)
            pol.tool_proc(1, p)

        pol.tool_start(1, "stream")          # background agent 1 runs a bandwidth-heavy tool
        task = asyncio.create_task(run_tool("spin", 100_000, on_proc))   # long-running stand-in
        while not procs:
            await asyncio.sleep(0.01)
        pid = procs[0].pid
        await asyncio.sleep(0.2)
        pol.llm_start(0)                     # foreground starts generating
        await asyncio.sleep(0.2)
        assert status(pid) == psutil.STATUS_STOPPED
        pol.llm_end(0)
        await asyncio.sleep(0.2)
        assert status(pid) in (psutil.STATUS_RUNNING, psutil.STATUS_SLEEPING)
        pol.llm_start(0)                     # stopped again, then cancelled: must not leak
        await asyncio.sleep(0.1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.2)
        assert status(pid) in ("gone", psutil.STATUS_ZOMBIE)

    asyncio.run(go())


def test_gates_for_background_decode_and_tools():
    async def go():
        pol = Foreground(suspend=True, protect=True, prio=False)

        async def blocked(coro) -> bool:
            try:
                await asyncio.wait_for(coro, 0.05)
                return False
            except asyncio.TimeoutError:
                return True

        assert not await blocked(pol.before_chunk(1))
        pol.tool_start(0, "pandas")                     # fg runs a decode-sensitive tool
        assert await blocked(pol.before_chunk(1))       # background decode waits
        assert not await blocked(pol.before_chunk(0))   # the foreground never waits
        pol.tool_end(0, "pandas")
        assert not await blocked(pol.before_chunk(1))
        pol.llm_start(0)
        assert await blocked(pol.before_tool(1, "stream"))   # held while fg generates
        assert not await blocked(pol.before_tool(1, "spin")) # CPU-only tools are not
        assert not await blocked(pol.before_chunk(1))        # no prio: bg keeps decoding
        pol.llm_end(0)
        assert not await blocked(pol.before_tool(1, "stream"))

        prio = Foreground(suspend=False, prio=True)
        prio.llm_start(0)
        assert await blocked(prio.before_chunk(1))
        prio.llm_end(0)
        assert not await blocked(prio.before_chunk(1))

    asyncio.run(go())


def test_gate_limits_llm_and_heavy_tools():
    from agentsched.replay import Gate

    async def go():
        g = Gate(llm=1, tools=1)

        async def blocked(coro) -> bool:
            try:
                await asyncio.wait_for(coro, 0.05)
                return False
            except asyncio.TimeoutError:
                return True

        await g.before_chunk(0)
        assert not await blocked(g.before_chunk(0))     # holder keeps its place
        assert await blocked(g.before_chunk(1))
        g.llm_end(0)
        await asyncio.sleep(0)
        assert not await blocked(g.before_chunk(1))
        await g.before_tool(2, "stream")
        g.tool_start(2, "stream")
        assert await blocked(g.before_tool(3, "pandas"))
        assert not await blocked(g.before_tool(3, "sleep"))
        g.tool_end(2, "stream")
        await asyncio.sleep(0)
        assert not await blocked(g.before_tool(3, "pandas"))

    asyncio.run(go())


def test_lane_hold_pauses_background_tools_during_foreground_tool():
    from agentsched.replay import HEAVY_TOOLS

    async def go():
        pol = Foreground(suspend=True, prio=True, tool_hold=True, hold=HEAVY_TOOLS,
                         bg_chunk=8, bg_piece=256)
        assert pol.chunk_size(0, 32) == 32 and pol.chunk_size(1, 32) == 8
        assert pol.prefill_piece(0) == 0 and pol.prefill_piece(1) == 256
        procs = []
        pol.tool_start(1, "pandas-small")
        task = asyncio.create_task(run_tool("spin", 100_000, lambda p: (procs.append(p),
                                                                        pol.tool_proc(1, p))))
        while not procs:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.2)
        pol.tool_start(0, "spin")            # the foreground starts a heavy tool
        await asyncio.sleep(0.2)
        assert status(procs[0].pid) == psutil.STATUS_STOPPED
        pol.tool_end(0, "spin")
        await asyncio.sleep(0.2)
        assert status(procs[0].pid) in (psutil.STATUS_RUNNING, psutil.STATUS_SLEEPING)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())


def test_protect_knob():
    from agentsched.replay import HEAVY_TOOLS

    async def blocked(coro) -> bool:
        try:
            await asyncio.wait_for(coro, 0.05)
            return False
        except asyncio.TimeoutError:
            return True

    async def go():
        k1 = Foreground(suspend=False, protect=True, protect_set=HEAVY_TOOLS, protect_k=1)
        k1.tool_start(0, "spin")
        assert not await blocked(k1.before_chunk(1))        # first background agent admitted
        assert not await blocked(k1.before_chunk(1))        # and keeps its place
        assert await blocked(k1.before_chunk(2))            # second one waits
        k1.llm_end(1)
        await asyncio.sleep(0)
        assert not await blocked(k1.before_chunk(2))
        k1.tool_end(0, "spin")
        assert not await blocked(k1.before_chunk(3))        # no protection: everyone runs

        pf = Foreground(suspend=False, protect=True, protect_set=HEAVY_TOOLS,
                        protect_phase="prefill")
        pf.tool_start(0, "stream")
        assert not await blocked(pf.before_chunk(1, "decode"))
        assert await blocked(pf.before_chunk(1, "prefill"))
        pf.tool_end(0, "stream")
        await asyncio.sleep(0)
        assert not await blocked(pf.before_chunk(1, "prefill"))

    asyncio.run(go())


def test_duty_knob():
    import time
    from agentsched.replay import HEAVY_TOOLS

    async def go():
        d = Foreground(suspend=False, protect=True, protect_set=HEAVY_TOOLS,
                       protect_duty=0.5, duty_period=0.2)
        d.tool_start(0, "spin")
        starts = []
        for _ in range(6):
            await d.before_chunk(1)
            starts.append(time.monotonic() % 0.2)
            await asyncio.sleep(0.03)
        assert all(t < 0.1 + 0.01 for t in starts)          # only inside the on-window
        d.tool_end(0, "spin")
        t0 = time.monotonic()
        for _ in range(5):
            await d.before_chunk(1)
        assert time.monotonic() - t0 < 0.01                  # no protection: no waiting

    asyncio.run(go())


def test_busy_knob():
    import time
    from agentsched.replay import HEAVY_TOOLS

    async def blocked(coro) -> bool:
        try:
            await asyncio.wait_for(coro, 0.02)
            return False
        except asyncio.TimeoutError:
            return True

    async def go():
        b = Foreground(suspend=False, protect=True, protect_set=HEAVY_TOOLS, protect_busy=0.5)
        b.tool_start(0, "spin")
        await b.before_chunk(1)
        assert await blocked(b.before_chunk(2))             # one paced chunk at a time
        await asyncio.sleep(0.1)
        b.after_chunk(1)                                     # chunk took ~0.12 s
        t0 = time.monotonic()
        await b.before_chunk(2)                              # waits ~0.12 s idle
        assert time.monotonic() - t0 > 0.08
        b.after_chunk(2)
        b.tool_end(0, "spin")                                # protection ends: no pacing
        await asyncio.sleep(0)
        assert not await blocked(b.before_chunk(1))
        assert not await blocked(b.before_chunk(2))

    asyncio.run(go())


def test_gang_knob():
    import time
    from agentsched.replay import HEAVY_TOOLS

    async def go():
        g = Foreground(suspend=False, protect=True, protect_set=HEAVY_TOOLS,
                       protect_busy=0.5, gang_s=0.05)
        g.tool_start(0, "spin")
        await g.before_chunk(1)
        await asyncio.wait_for(g.before_chunk(2), 0.02)       # joins the burst
        await asyncio.sleep(0.1)
        late = asyncio.create_task(g.before_chunk(3))         # too late to join
        await asyncio.sleep(0.01)
        assert not late.done()
        g.after_chunk(1)
        await asyncio.sleep(0.01)
        assert not late.done()                                 # burst still running
        g.after_chunk(2)                                       # burst ~0.12 s -> idle ~0.12 s
        t0 = time.monotonic()
        await late
        assert time.monotonic() - t0 > 0.08

    asyncio.run(go())


def test_variants_do_not_hold_background_tools():
    # An unbounded hold starves the background when the foreground is always busy.
    from agentsched.replay import FG_VARIANTS, foreground
    assert all(not foreground(v).suspend for v in FG_VARIANTS)
