import numpy as np
import pandas as pd
import pytest

from agentsched.headroom import capped, headroom
from agentsched.replay import Shape, build_requests
from agentsched.toolsuite import TOOLS, Cost


def steps(L, T, req=None, **extra):
    n = len(L)
    return pd.DataFrame({
        "request_id": req or [0] * n, "step": range(n), "L_s": L, "T_s": T,
        "human_wait": [False] * n, "is_last": [i == n - 1 for i in range(n)], **extra,
    })


def test_headroom_one_step_and_unlimited():
    # L=[4,1], T=[1,4]: one-step overlap hides min(4,1)+min(1,4)=2 of 10.
    h = headroom(steps([4, 1], [1, 4]))
    assert h["H_one"] == pytest.approx(0.2)
    # Unlimited: request no shorter than max(sum L, sum T)=5 -> hides 5 of 10.
    assert h["H_unl"] == pytest.approx(0.5)
    assert h["bound_unl"] == pytest.approx(2.0)


def test_cap_and_human_wait():
    df = steps([1, 1], [100, 0])
    df.loc[0, "human_wait"] = True
    assert capped(df, None).T_s.sum() == 0
    df.loc[0, "human_wait"] = False
    assert capped(df, 10).T_s.max() == 10


def test_build_requests_work_matched():
    df = steps([1, 1, 1, 1], [9.0, 0.3, 2.0, 0.0], new_tokens=[100, 10, 5000, 10],
               output_tokens=[50, 5, 900, 0],
               tools=[np.array(["Bash"]), np.array(["Bash"]), np.array(["Edit"]), None])
    shape = Shape(max_new=2048, max_out=512, max_tool_s=30)
    cost = Cost(0.2, 1.0)        # 0.2 s startup + 1 s per unit
    (req,) = build_requests(df, [0], {"spin": cost, "stream": cost, "pandas-small": cost}, shape)
    a, short, b, c = req.steps
    assert a.tool in {"spin", "stream", "pandas-small"}
    assert a.reps == 9 and a.dur_s == pytest.approx(9.2)             # closest to the 9 s call
    assert short.tool == "sleep" and short.reps == 300               # under s0 + u/2: a wait
    assert b.tool == "sleep" and b.reps == 2000                      # edit -> 2 s wait
    assert b.new_tokens == 2048 and b.out_tokens == 512              # capped
    assert c.tool is None and c.out_tokens == 1                      # last step: no tool


def test_cost_and_fixed_work_command():
    c = Cost(0.2, 1.0)
    assert [c.units(d) for d in (0.3, 0.71, 2.2, 10.0)] == [0, 1, 2, 10]
    assert c.wall(3) == pytest.approx(3.2)
    spin = TOOLS["spin"]
    assert spin.cmd(7)[-1] == "7" and spin.cmd()[-1] == str(spin.n)
    assert TOOLS["grep"].n == 0 and "{n}" not in " ".join(TOOLS["grep"].cmd())


def test_interference_pins_and_summary():
    from experiments.interference import argv, parse_pins, summarize

    pins = parse_pins(["spin=17"])
    assert pins == {"spin": 17}
    assert argv("spin", pins) == ["taskset", "-c", "17", *TOOLS["spin"].cmd()]
    assert argv("sleep", pins) == TOOLS["sleep"].cmd()
    for bad in ("spin", "spin=x", "nope=3"):
        with pytest.raises(ValueError):
            parse_pins([bad])
    cards = pd.DataFrame({"round": [0, 1, 2], "tool": "spin", "batch": 4,
                          "tool_slowdown": [1.0, 1.2, 0.9], "decode_slowdown": [1.0, 1.0, 1.1],
                          "decode_tps_alone": [100.0, 120.0, 110.0]})
    (s,) = summarize(cards).itertuples()
    assert (s.rounds, s.tool_slowdown_median, s.tool_slowdown_min, s.tool_slowdown_max) == \
        (3, 1.0, 0.9, 1.2)
    assert s.decode_slowdown_max == 1.1 and s.decode_tps_alone_median == 110.0


def test_selective_pauses_only_for_heavy_tools():
    import asyncio

    from agentsched.replay import POLICIES, Stagger

    async def waits(pol, tool):
        pol.tool_start(0, tool)
        t0 = asyncio.get_running_loop().time()
        await pol.before_chunk(1)
        return asyncio.get_running_loop().time() - t0

    sel = POLICIES["selective"]()
    assert sel.name == "selective" and sel.heavy == {"stream"}
    assert asyncio.run(waits(POLICIES["selective"](max_wait_s=0.05), "pandas-small")) < 0.02
    assert asyncio.run(waits(POLICIES["selective"](max_wait_s=0.05), "stream")) >= 0.04
    assert asyncio.run(waits(Stagger(max_wait_s=0.05), "pandas-small")) >= 0.04
