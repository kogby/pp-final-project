import asyncio

import numpy as np
import pandas as pd

from agentsched.replay import Log, Shape, SlotPool, build_requests, request_gaps


class FakeClient:
    """Records slot actions instead of talking to llama-server."""

    def __init__(self):
        self.calls = []

    async def slot_save(self, slot, filename):
        self.calls.append(("save", slot, filename))
        await asyncio.sleep(0.001)
        return {"n_tokens": 1, "bytes": 1, "ms": 1.0}

    async def slot_restore(self, slot, filename):
        self.calls.append(("restore", slot, filename))
        await asyncio.sleep(0.001)
        return {"n_tokens": 1, "bytes": 1, "ms": 1.0}


def pool(mode, n_slots=1, tau=0.05, lead=0.05):
    c = FakeClient()
    return c, SlotPool(c, n_slots, mode, Log(), tau_s=tau, prefetch_lead_s=lead)


async def step(p, a):
    s = await p.acquire(a, 0, 0)
    p.release(a)
    return s


async def acquire_within(p, a, timeout):
    try:
        await asyncio.wait_for(p.acquire(a, 0, 0), timeout)
        return True
    except asyncio.TimeoutError:
        return False


def test_resident_is_an_admission_limit():
    async def go():
        c, p = pool("resident")
        await step(p, 0)
        p.away(0, "web", 10.0)
        assert not await acquire_within(p, 1, 0.05)      # agent 0 keeps its slot
        p.leave(0)
        assert await acquire_within(p, 1, 0.05)
        assert c.calls == []
    asyncio.run(go())


def test_lru_saves_victim_and_restores_on_return():
    async def go():
        c, p = pool("lru")
        await step(p, 0)
        p.away(0, "read", 0.01)                          # lru ignores the category
        await step(p, 1)
        assert c.calls == [("save", 0, "agent0.bin")]
        p.away(1, "shell", 1.0)
        await step(p, 0)
        assert c.calls[1:] == [("save", 0, "agent1.bin"), ("restore", 0, "agent0.bin")]
        p.close()
    asyncio.run(go())


def test_drop_never_touches_ssd():
    async def go():
        c, p = pool("drop")
        await step(p, 0)
        await step(p, 1)
        await step(p, 0)
        assert c.calls == []
        assert p.log.df().kind.value_counts()["drop"] == 2
    asyncio.run(go())


def test_tool_never_evicts_read_edit_and_waits_tau_for_shell():
    async def go():
        c, p = pool("tool", tau=0.1)
        await step(p, 0)
        p.away(0, "edit", 5.0)
        assert not await acquire_within(p, 1, 0.15)      # edit: never offloaded
        await step(p, 0)
        p.away(0, "shell", 5.0)
        t = asyncio.get_running_loop().time()
        assert await acquire_within(p, 1, 0.5)            # shell: after tau (ski rental)
        assert asyncio.get_running_loop().time() - t >= 0.09
        assert c.calls == [("save", 0, "agent0.bin")]
        p.close()
    asyncio.run(go())


def test_tool_evicts_long_waits_at_once():
    async def go():
        c, p = pool("tool", tau=10.0)
        await step(p, 0)
        p.away(0, "subagent", 0.0)
        assert await acquire_within(p, 1, 0.05)
        p.close()
    asyncio.run(go())


def test_oracle_prefetches_by_swapping_with_a_longer_wait():
    async def go():
        c, p = pool("oracle", tau=0.05, lead=0.05)
        await step(p, 0)
        p.away(0, "shell", 0.2)                          # back in 0.2 s
        await step(p, 1)                                 # evicts 0 (0.2 s left >= tau)
        p.away(1, "web", 5.0)                            # 1 will be away much longer
        await asyncio.sleep(0.25)                        # prefetch fires at ~0.15 s
        kinds = list(p.log.df().kind)
        assert kinds.count("prefetch") == 1
        assert c.calls[-2:] == [("save", 0, "agent1.bin"), ("restore", 0, "agent0.bin")]
        assert await acquire_within(p, 0, 0.01)          # already resident
        p.close()
    asyncio.run(go())


def test_build_requests_keeps_human_waits_and_gaps():
    t = pd.Timestamp("2026-01-01")
    s = pd.Timedelta(seconds=1)
    df = pd.DataFrame({
        "request_id": [0, 0, 1], "session_id": ["a", "a", "a"], "step": [0, 1, 0],
        "L_s": [1, 1, 1], "T_s": [40.0, 0.0, 0.0], "human_wait": [True, False, False],
        "is_last": [False, True, True], "new_tokens": [10, 10, 10],
        "output_tokens": [5, 5, 5], "tools": [np.array(["AskUserQuestion"]), None, None],
        "t_in": [t, t + 41 * s, t + 300 * s], "t_out": [t + s, t + 42 * s, t + 301 * s],
    })
    assert request_gaps(df) == {0: 258.0, 1: 0.0}
    off = build_requests(df, [0], {}, Shape())
    assert off[0].steps[0].tool is None and off[0].gap_s == 0.0
    on = build_requests(df, [0], {}, Shape(max_human_s=30, max_gap_s=120))
    st = on[0].steps[0]
    assert (st.tool, st.cat, st.reps, st.dur_s) == ("sleep", "human", 30000, 30.0)
    assert on[0].gap_s == 120.0
