"""Does GPU inference lower CPU clocks on this SoC?

    macOS:  sudo -v && caffeinate -i uv run experiments/power_check.py
    Linux:  uv run experiments/power_check.py        (GB10; no root needed)

macOS samples `powermetrics` (CPU cluster frequencies, CPU and GPU power) every 500 ms;
Linux samples cpufreq (max and mean over cores), the hottest thermal zone, and
`nvidia-smi` GPU power and SM clock. Both run
through five phases: idle, spin alone, decode alone, decode + spin, prefill + spin.
If P-cluster frequency drops when the GPU is busy, tools slow down because the SoC
shares one power and thermal budget, not only memory bandwidth.
Writes results/power_check/<host>/{samples.csv, phases.csv}.
"""

from __future__ import annotations

import asyncio
import glob
import re
import subprocess
import sys
import threading
import time
from datetime import datetime

import pandas as pd

from agentsched.llm import server
from agentsched.profile import host
from agentsched.replay import run_tool
from agentsched.toolsuite import calibrate
from agentsched.traces import ROOT

from tool_vs_llm import load

PHASE_S = 10.0
FIELDS = {
    "p_mhz": r"P-Cluster HW active frequency:\s+(\d+)",
    "e_mhz": r"E-Cluster HW active frequency:\s+(\d+)",
    "cpu_mw": r"CPU Power:\s+(\d+)",
    "gpu_mw": r"GPU Power:\s+(\d+)",
    "gpu_mhz": r"GPU HW active frequency:\s+(\d+)",
}


def parse(text: str) -> pd.DataFrame:
    rows = []
    for block in text.split("*** Sampled system activity")[1:]:
        m = re.search(r"\((\w{3} \w{3}\s+\d+ [\d:]+ \d{4}) [+-]\d{4}\)", block)
        if not m:
            continue
        row = {"t": datetime.strptime(m.group(1), "%a %b %d %H:%M:%S %Y").timestamp()}
        for k, pat in FIELDS.items():
            f = re.search(pat, block)
            row[k] = float(f.group(1)) if f else None
        rows.append(row)
    return pd.DataFrame(rows)


def _num(x: str) -> float | None:
    try:
        return float(x)
    except ValueError:
        return None


def linux_sampler(stop: threading.Event, rows: list) -> None:
    """cpufreq, temperature and nvidia-smi every 500 ms (Linux)."""
    freqs = glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq")
    temps = glob.glob("/sys/class/thermal/thermal_zone*/temp")
    while not stop.is_set():
        row: dict = {"t": time.time()}
        f = [int(open(x).read()) / 1000 for x in freqs]
        if f:
            row["cpu_mhz_max"], row["cpu_mhz_mean"] = max(f), sum(f) / len(f)
        t = [int(open(x).read()) / 1000 for x in temps]
        if t:
            row["temp_c_max"] = max(t)
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=power.draw,clocks.sm,utilization.gpu",
                                "--format=csv,noheader,nounits"], capture_output=True,
                               text=True, timeout=2).stdout.split("\n")[0].split(",")
            if len(q) == 3:
                row["gpu_w"], row["gpu_mhz"], row["gpu_util"] = (_num(v.strip()) for v in q)
        except (OSError, subprocess.TimeoutExpired):
            pass
        rows.append(row)
        stop.wait(0.5)


async def phase(name: str, url: str, units: int, mode: str, spin: bool, log: list) -> None:
    stop = asyncio.Event()
    bg = asyncio.create_task(load(url, mode, stop)) if mode != "none" else None
    t0 = time.time()
    if spin:
        while time.time() - t0 < PHASE_S:
            s = time.perf_counter()
            await run_tool("spin", units)
            log.append({"phase": name, "kind": "spin_s", "value": time.perf_counter() - s})
    else:
        await asyncio.sleep(PHASE_S)
    stop.set()
    if bg:
        await bg
    log.append({"phase": name, "kind": "window", "t0": t0, "t1": time.time()})


async def phases(url: str, units: int) -> list:
    log: list = []
    for name, mode, spin in [("idle", "none", False), ("spin", "none", True),
                             ("decode", "decode", False), ("decode+spin", "decode", True),
                             ("prefill+spin", "prefill", True), ("spin again", "none", True)]:
        await phase(name, url, units, mode, spin, log)
        await asyncio.sleep(2)
    return log


def main() -> None:
    mac = sys.platform == "darwin"
    if mac and subprocess.run(["sudo", "-n", "true"]).returncode:
        raise SystemExit("run `sudo -v` first: powermetrics needs root")
    out = ROOT / "results/power_check" / host()
    out.mkdir(parents=True, exist_ok=True)
    cost = calibrate({"spin"})
    units = max(1, round(2.0 / cost["spin"].u))          # ~2 s spin runs
    raw = out / "powermetrics.txt"
    with server(1, 8192, log=out / "server.log") as url:
        if mac:
            pm = subprocess.Popen(["sudo", "-n", "powermetrics", "-i", "500",
                                   "--samplers", "cpu_power,gpu_power"],
                                  stdout=open(raw, "w"), stderr=subprocess.DEVNULL)
        else:
            stop, rows = threading.Event(), []
            th = threading.Thread(target=linux_sampler, args=(stop, rows), daemon=True)
            th.start()
        try:
            time.sleep(1)
            log = asyncio.run(phases(url, units))
        finally:
            if mac:
                subprocess.run(["sudo", "-n", "kill", str(pm.pid)])
                pm.wait()
            else:
                stop.set()
                th.join()
    s = parse(raw.read_text()) if mac else pd.DataFrame(rows)
    s.to_csv(out / "samples.csv", index=False)
    L = pd.DataFrame(log)
    rows = []
    for w in L[L.kind == "window"].itertuples():
        x = s[(s.t >= w.t0 + 1) & (s.t <= w.t1)]
        spins = L[(L.phase == w.phase) & (L.kind == "spin_s")].value
        rows.append({"phase": w.phase, "spin_s": spins.median() if len(spins) else None,
                     **x.drop(columns="t").median().round(0).to_dict()})
    p = pd.DataFrame(rows)
    p.to_csv(out / "phases.csv", index=False)
    print(p.to_string(index=False))


if __name__ == "__main__":
    main()
