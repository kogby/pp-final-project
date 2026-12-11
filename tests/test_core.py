import numpy as np
import pandas as pd
import pytest

from agentsched.workloads import capped, headroom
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
    assert capped(df, 1000).T_s.sum() == 0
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
