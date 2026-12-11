"""Local model speed, measured with llama.cpp's benchmark tools.

    uv run experiments/llm_rates.py

1. llama-bench: prefill and decode tokens/s at several context depths (one sequence).
2. llama-batched-bench: decode step time against the number of sequences decoding
   together and the context of each, i.e. how each added agent slows every agent's step.
Writes results/llm_rates/{depth,batched}_<host>.csv and rates.csv (all hosts).
"""

from __future__ import annotations

import json
import subprocess

import pandas as pd

from agentsched import ROOT, host
from agentsched.llm import MODEL

OUT = ROOT / "results/llm_rates"


def jsonl(cmd: list[str]) -> list[dict]:
    print("$", " ".join(cmd), flush=True)
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return [json.loads(line) for line in out.splitlines() if line.startswith("{")]


def depth_sweep(depths: list[int]) -> pd.DataFrame:
    df = pd.DataFrame(jsonl(["llama-bench", "-m", str(MODEL), "-p", "512", "-n", "128",
                             "-d", ",".join(map(str, depths)), "-r", "3", "-fa", "on",
                             "-o", "jsonl"]))
    df["phase"] = df.n_prompt.map(lambda p: "prefill" if p > 0 else "decode")
    return df[["phase", "n_depth", "avg_ts", "stddev_ts"]].rename(columns={"n_depth": "ctx"})


def batched_sweep(ctxs: list[int], batches: list[int]) -> pd.DataFrame:
    rows = []
    for c in ctxs:
        rows += jsonl(["llama-batched-bench", "-m", str(MODEL), "-c",
                       str((c + 128) * max(batches) + 512), "-fa", "on", "-npp", str(c),
                       "-ntg", "128", "-npl", ",".join(map(str, batches)),
                       "--output-format", "jsonl"])
    df = pd.DataFrame(rows)
    df["step_ms"] = df.t_tg / df.tg * 1000      # t_tg: seconds for tg tokens per sequence
    df["agg_tps"] = df.speed_tg
    return df[["n_kv_max", "pp", "pl", "step_ms", "agg_tps", "speed_pp"]].rename(
        columns={"pp": "ctx", "pl": "batch"})


def rates_table(depth: pd.DataFrame) -> pd.DataFrame:
    """Rates at the mean depth (ctx/2) of each context cap, for the headroom table."""
    piv = depth.pivot_table(index="ctx", columns="phase", values="avg_ts")
    rows = []
    for cap in (16384, 32768, 65536):
        if cap // 2 <= piv.index.max():
            r = piv.iloc[(piv.index.to_series() - cap // 2).abs().argmin()]
            rows.append({"model": MODEL.stem, "ctx": cap, "prefill_tps": r.prefill,
                         "decode_tps": r.decode})
    return pd.DataFrame(rows)


def main() -> None:
    tag = host()
    OUT.mkdir(parents=True, exist_ok=True)
    depth = depth_sweep([0, 2048, 4096, 8192, 16384, 32768]).assign(host=tag, model=MODEL.stem)
    depth.to_csv(OUT / f"depth_{tag}.csv", index=False)
    print(depth.round(1).to_string(index=False))
    rates = rates_table(depth).assign(host=tag)
    if (OUT / "rates.csv").exists():      # one file for every host; replace this host's rows
        old = pd.read_csv(OUT / "rates.csv")
        rates = pd.concat([old[old.host != tag], rates], ignore_index=True)
    rates.to_csv(OUT / "rates.csv", index=False)
    batched = batched_sweep([1024, 4096, 8192, 16384], [1, 2, 4, 8, 16])
    batched.assign(host=tag, model=MODEL.stem).to_csv(OUT / f"batched_{tag}.csv", index=False)
    print(batched.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
