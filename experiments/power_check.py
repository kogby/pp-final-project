"""Does GPU work lower CPU speed through the shared power and heat budget?

    macOS:  sudo -v && caffeinate -i uv run experiments/power_check.py
    Linux:  uv run experiments/power_check.py
            uv run experiments/power_check.py --heat      (no root needed)

Default: run a ~2 s CPU loop through six 10 s phases (idle, alone, decode, decode + loop,
prefill + loop, alone again) while sampling CPU and GPU clocks and power: powermetrics
on macOS, cpufreq, thermal zones and nvidia-smi on Linux. Writes
results/power_check/<host>/{samples.csv, phases.csv}.

--heat: time the loop back to back for 60 s alone, 8 min under continuous prefill, then
90 s alone, to see whether its slowdown grows as the machine heats up. Writes
results/heat_check/<host>/runs.csv.
"""

from __future__ import annotations

import argparse
import asyncio
import glob
import re
import subprocess
import sys
import threading
import time
from datetime import datetime

import pandas as pd

from agentsched import ROOT, host
from agentsched.llm import busy, server
from agentsched.replay import run_tool
from agentsched.toolsuite import calibrate

PHASES = [("idle", "none", False), ("spin", "none", True), ("decode", "decode", False),
          ("decode+spin", "decode", True), ("prefill+spin", "prefill", True),
          ("spin again", "none", True)]
PHASE_S = 10.0
HEAT = [("alone", "none", 60), ("prefill", "prefill", 480), ("after", "none", 90)]
MAC_FIELDS = {
    "p_mhz": r"P-Cluster HW active frequency:\s+(\d+)",
    "e_mhz": r"E-Cluster HW active frequency:\s+(\d+)",
    "cpu_mw": r"CPU Power:\s+(\d+)",
    "gpu_mw": r"GPU Power:\s+(\d+)",
    "gpu_mhz": r"GPU HW active frequency:\s+(\d+)",
}


def parse_powermetrics(text: str) -> pd.DataFrame:
    rows = []
    for block in text.split("*** Sampled system activity")[1:]:
        m = re.search(r"\((\w{3} \w{3}\s+\d+ [\d:]+ \d{4}) [+-]\d{4}\)", block)
        if m:
            row = {"t": datetime.strptime(m.group(1), "%a %b %d %H:%M:%S %Y").timestamp()}
            for k, pat in MAC_FIELDS.items():
                f = re.search(pat, block)
                row[k] = float(f.group(1)) if f else None
            rows.append(row)
    return pd.DataFrame(rows)


def linux_sampler(stop: threading.Event, rows: list) -> None:
    """CPU clocks, temperature and GPU power and clock every 500 ms."""
    freqs = glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq")
    temps = glob.glob("/sys/class/thermal/thermal_zone*/temp")
    while not stop.is_set():
        f = [int(open(x).read()) / 1000 for x in freqs]
        row: dict = {"t": time.time(), "cpu_mhz_max": max(f, default=None),
                     "cpu_mhz_mean": sum(f) / len(f) if f else None,
                     "temp_c_max": max((int(open(x).read()) / 1000 for x in temps), default=None)}
        q = subprocess.run(["nvidia-smi", "--query-gpu=power.draw,clocks.sm,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True)
        vals = q.stdout.split("\n")[0].split(",")
        if len(vals) == 3:
            row["gpu_w"], row["gpu_mhz"], row["gpu_util"] = (float(v) for v in vals)
        rows.append(row)
        stop.wait(0.5)


async def phase(url: str, name: str, mode: str, seconds: float, spin: bool, units: int,
                rows: list) -> None:
    """Run the loop back to back (or idle) for `seconds` while the server does `mode`."""
    stop = asyncio.Event()
    bg = asyncio.create_task(busy(url, mode, stop)) if mode != "none" else None
    t0 = time.time()
    while spin and time.time() - t0 < seconds:
        s = time.perf_counter()
        await run_tool("spin", units)
        rows.append({"phase": name, "t": time.time(), "spin_s": time.perf_counter() - s})
    if not spin:
        await asyncio.sleep(seconds)
    rows.append({"phase": name, "t0": t0, "t1": time.time()})
    stop.set()
    if bg:
        await bg


async def sequence(url: str, units: int, heat: bool) -> list:
    rows: list = []
    steps = [(n, m, s, True) for n, m, s in HEAT] if heat else \
        [(n, m, PHASE_S, spin) for n, m, spin in PHASES]
    for name, mode, seconds, spin in steps:
        await phase(url, name, mode, seconds, spin, units, rows)
        if not heat:
            await asyncio.sleep(2)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--heat", action="store_true")
    a = ap.parse_args()
    mac = sys.platform == "darwin" and not a.heat
    if mac and subprocess.run(["sudo", "-n", "true"]).returncode:
        raise SystemExit("run `sudo -v` first: powermetrics needs root")
    out = ROOT / ("results/heat_check" if a.heat else "results/power_check") / host()
    out.mkdir(parents=True, exist_ok=True)
    units = max(1, round(2.0 / calibrate({"spin"})["spin"].u))      # ~2 s loop runs

    samples: list = []
    raw = out / "powermetrics.txt"
    pm, stop, th = None, threading.Event(), None
    with server(1, 8192, log=out / "server.log") as url:
        if mac:
            pm = subprocess.Popen(["sudo", "-n", "powermetrics", "-i", "500",
                                   "--samplers", "cpu_power,gpu_power"],
                                  stdout=open(raw, "w"), stderr=subprocess.DEVNULL)
        elif not a.heat:
            th = threading.Thread(target=linux_sampler, args=(stop, samples), daemon=True)
            th.start()
        try:
            time.sleep(1)
            rows = asyncio.run(sequence(url, units, a.heat))
        finally:
            if pm:
                subprocess.run(["sudo", "-n", "kill", str(pm.pid)])
                pm.wait()
            if th:
                stop.set()
                th.join()

    log = pd.DataFrame(rows)
    spins = log.dropna(subset=["spin_s"])
    if a.heat:
        d = spins[["phase", "t", "spin_s"]].assign(t=lambda x: x.t - log.t0.min())
        d["slowdown"] = d.spin_s / d[d.phase == "alone"].spin_s.median()
        d.to_csv(out / "runs.csv", index=False)
        print(d.groupby("phase").slowdown.median().round(2).to_string())
        return
    s = parse_powermetrics(raw.read_text()) if mac else pd.DataFrame(samples)
    s.to_csv(out / "samples.csv", index=False)
    summary = []
    for w in log.dropna(subset=["t0"]).itertuples():
        x = s[(s.t >= w.t0 + 1) & (s.t <= w.t1)]
        sp = spins[spins.phase == w.phase].spin_s
        summary.append({"phase": w.phase, "spin_s": sp.median() if len(sp) else None,
                        **x.drop(columns="t").median().round(0).to_dict()})
    p = pd.DataFrame(summary)
    p.to_csv(out / "phases.csv", index=False)
    print(p.to_string(index=False))


if __name__ == "__main__":
    main()
