import numpy as np
import pandas as pd
import pytest

from agentsched import workloads as w

SPEED = w.Speed(decode_tps=10.0, prefill_tps=1000.0, ctx_cap=10_000)


def trace():
    """Three requests: a chat, an LLM-bound one, and a tool-bound one."""
    rows = []
    def req(rid, steps):
        for i, (out, T, tool) in enumerate(steps):
            rows.append({"request_id": rid, "session_id": f"s{rid}", "provider": "claude",
                         "step": i, "new_tokens": 0, "output_tokens": out, "T_s": T,
                         "tools": np.array([tool]) if tool else None, "human_wait": False,
                         "is_last": i == len(steps) - 1, "ctx_tokens": 1000})
    req(0, [(100, 0.0, None)])                                   # 10 s LLM, no tool
    req(1, [(100, 1.0, "Bash"), (100, 0.0, None)])               # 20 s LLM, 1 s tool
    req(2, [(10, 50.0, "Bash"), (10, 30.0, "WebFetch"), (10, 0, None)])  # 3 s LLM, 80 s away
    return pd.DataFrame(rows)


def test_features_and_strata():
    f = w.features(trace(), SPEED)
    assert list(f.stratum) == ["chat", "llm-bound", "tool-bound"]
    assert f.loc[1, "llm_s"] == pytest.approx(20) and f.loc[1, "tool_s"] == pytest.approx(1)
    assert f.loc[2, "wait_s"] == pytest.approx(30) and f.loc[2, "shell_s"] == pytest.approx(50)
    assert f.loc[2, "longest_away_s"] == 50 and f.loc[2, "long_idle"]
    assert f.loc[2, "idle_kv"] == pytest.approx(1000 * 80)
    s = w.summary(f)
    assert s.share_requests.sum() == pytest.approx(1)
    assert s.loc["tool-bound", "share_shell_time"] == pytest.approx(50 / 51)


def test_sample_by_stratum_query_and_time():
    f = w.features(trace(), SPEED)
    assert w.sample(f, 1, "tool-bound") == [2]
    assert w.sample(f, 2, "llm_s >= 10", seed=3) in ([0, 1], [1, 0])
    with pytest.raises(ValueError):
        w.sample(f, 2, "balanced")
    picks = [w.sample(f, 1, by_time=True, seed=s)[0] for s in range(200)]
    assert picks.count(2) > picks.count(0)          # 83 s of active time vs 10 s


def test_synthesize_shape_and_tool_share():
    t = trace()
    f = w.features(t, SPEED)
    syn = w.synthesize(t, f, 5, "tool-bound", seed=1, tool_share=0.5, speed=SPEED)
    assert sorted(syn.request_id.unique()) == [-5, -4, -3, -2, -1]
    for _, r in syn.groupby("request_id"):
        assert r.is_last.sum() == 1 and r.is_last.iloc[-1]
    fs = w.features(syn, SPEED)
    machine = fs[fs.tool_s > 0]
    assert len(machine) and np.allclose(machine.tool_s / (machine.llm_s + machine.tool_s
                                                          + machine.wait_s), 0.5)
