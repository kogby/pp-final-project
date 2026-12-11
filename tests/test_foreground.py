import asyncio
import time

from agentsched.replay import POLICIES, Foreground, Pause


async def blocked(coro, timeout=0.05) -> bool:
    try:
        await asyncio.wait_for(coro, timeout)
        return False
    except asyncio.TimeoutError:
        return True


def test_pause_waits_for_tools_and_selective_only_for_heavy_ones():
    async def waits(pol, tool):
        pol.tool_start(0, tool)
        t0 = time.monotonic()
        await pol.before_chunk(1)
        return time.monotonic() - t0

    assert asyncio.run(waits(Pause(max_wait_s=0.05), "pandas-small")) >= 0.04
    assert asyncio.run(waits(Pause(heavy={"stream"}, max_wait_s=0.05), "pandas-small")) < 0.02
    assert asyncio.run(waits(Pause(heavy={"stream"}, max_wait_s=0.05), "stream")) >= 0.04
    assert POLICIES["selective"]().heavy == {"stream"}


def test_llm_priority_and_small_background_pieces():
    async def go():
        pol = Foreground()
        assert pol.chunk_size(0, 32) == 32 and pol.chunk_size(1, 32) == 8
        assert pol.prefill_piece(0) == 0 and pol.prefill_piece(1) == 256
        pol.llm_start(0)
        assert await blocked(pol.before_chunk(1))
        assert not await blocked(pol.before_chunk(0))   # the interactive agent never waits
        pol.llm_end(0)
        assert not await blocked(pol.before_chunk(1))
        pol.tool_start(0, "spin")                       # LLM priority alone: no limit here
        assert not await blocked(pol.before_chunk(1))

    asyncio.run(go())


def test_block_background_llm_during_heavy_tools():
    async def go():
        pol = Foreground(block=True)
        pol.tool_start(0, "sleep")
        assert not await blocked(pol.before_chunk(1))
        pol.tool_end(0, "sleep")
        pol.tool_start(0, "stream")
        assert await blocked(pol.before_chunk(1))
        pol.tool_end(0, "stream")
        assert not await blocked(pol.before_chunk(1))

    asyncio.run(go())


def test_gpu_cap_paces_background_chunks():
    async def go():
        b = Foreground(busy=0.5)
        b.tool_start(0, "spin")
        await b.before_chunk(1)
        assert await blocked(b.before_chunk(2), 0.02)   # one paced chunk at a time
        await asyncio.sleep(0.1)
        b.after_chunk(1)                                # chunk took ~0.12 s
        t0 = time.monotonic()
        await b.before_chunk(2)                         # so the GPU idles ~0.12 s
        assert time.monotonic() - t0 > 0.08
        b.after_chunk(2)
        b.tool_end(0, "spin")                           # protection ends: no pacing
        await asyncio.sleep(0)
        assert not await blocked(b.before_chunk(1), 0.02)
        assert not await blocked(b.before_chunk(2), 0.02)

    asyncio.run(go())


def test_batched_gpu_cap_lets_chunks_join_a_burst():
    async def go():
        g = Foreground(busy=0.5, gang_s=0.05)
        g.tool_start(0, "spin")
        await g.before_chunk(1)
        await asyncio.wait_for(g.before_chunk(2), 0.02)    # joins the burst
        await asyncio.sleep(0.1)
        late = asyncio.create_task(g.before_chunk(3))      # too late to join
        await asyncio.sleep(0.01)
        g.after_chunk(1)
        await asyncio.sleep(0.01)
        assert not late.done()                              # burst still running
        g.after_chunk(2)                                    # burst ~0.12 s -> idle ~0.12 s
        t0 = time.monotonic()
        await late
        assert time.monotonic() - t0 > 0.08

    asyncio.run(go())
