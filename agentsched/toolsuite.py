"""Real and synthetic tools that replay trace tool calls.

Trace inputs are stripped, so each recorded call is mapped to one of these by
category and duration. Every tool is an unmodified program run as a subprocess.

Synthetic tools (spin, stream, pandas) do a fixed amount of work: "{n}" in argv
is the number of work units, so under contention a run takes longer instead of
doing less. A Cost fitted by calibrate() gives the alone wall time of n units.

    python -m agentsched.toolsuite setup    # fetch the workspace, build the kernels
    python -m agentsched.toolsuite          # list the tools
"""

from __future__ import annotations

import os
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from agentsched import ROOT

WS = ROOT / "data/workspace"
KERNELS = Path(__file__).parent / "kernels"
BIN = WS / "bin"
NCPU = os.cpu_count() or 4
PY = sys.executable
# C++ compiler for the `compile` tool: clang++ where present (M4), else g++ (GB10 has only gcc)
CXX = os.environ.get("CXX") or shutil.which("clang++") or "g++"

LLAMA = WS / "llama.cpp"
PYREPO = WS / "more-itertools"


@dataclass(frozen=True)
class Tool:
    name: str
    argv: tuple[str, ...]
    cwd: Path = WS
    reset: tuple[str, ...] = ()  # run before each call to make it repeatable
    n: int = 0         # work units of a standalone run ("{n}" in argv, ~5 s on M5 Pro);
                       # 0 = a fixed program, repeated to scale

    def cmd(self, n: int | None = None) -> list[str]:
        k = str(self.n if n is None else n)
        return [str(a).replace("{n}", k) for a in self.argv]


SPIN = "import sys\nfor _ in range(int(sys.argv[1]) * 1_000_000): pass"


def _tools() -> dict[str, Tool]:
    inc = ("-Iinclude", "-Iggml/include", "-Isrc")
    tools = [
        Tool("sleep", ("sleep", "{n}"), n=5),
        # one core: n million loop iterations (~10 ms each on M5 Pro)
        Tool("spin", (PY, "-c", SPIN, "{n}"), n=500),
        # all cores, 768 MiB: n triad passes (~3.3 ms each on M5 Pro, ~0.3 s to fault in)
        Tool("stream", (str(BIN / "stream"), str(NCPU), "256", "{n}"), n=1500),
        # Same total work on fewer threads: a throttle knob for a bandwidth-heavy tool.
        *[Tool(f"stream-{t}", (str(BIN / "stream"), str(t), "256", "{n}"), n=1500)
          for t in (1, 2, 4)],
        Tool("grep", ("rg", "-c", "--no-messages", "ggml_tensor|llama_", "."), LLAMA),
        Tool("compile", (CXX, "-std=c++17", "-O2", *inc, "-c", "src/llama-model.cpp",
                         "-o", "/dev/null"), LLAMA),
        Tool("build", ("cmake", "--build", "build", "-j", str(NCPU), "--target", "llama"),
             LLAMA, reset=("cmake", "--build", "build", "--target", "clean")),
        Tool("test", (PY, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider"), PYREPO),
        # one core, random access: n join/group/sort passes over 25M rows (2.4 GB, ~1.2 s
        # each on M5 Pro) or 8M rows (0.85 GB, ~0.36 s each)
        Tool("pandas", (PY, str(KERNELS / "pandas_job.py"), "25", "{n}"), n=4),
        Tool("pandas-small", (PY, str(KERNELS / "pandas_job.py"), "8", "{n}"), n=14),
    ]
    return {t.name: t for t in tools}


TOOLS = _tools()


@dataclass(frozen=True)
class Cost:
    """Alone wall time of k work units: s0 + k * u.

    For a fixed program, s0 = 0 and u is one run (k runs back to back)."""
    s0: float
    u: float

    def units(self, d: float) -> int:
        """Units whose alone time is closest to d seconds; 0 if d is under s0 + u/2."""
        return max(0, round((d - self.s0) / self.u))

    def wall(self, k: int) -> float:
        return self.s0 + k * self.u


def calibrate(names, reps: int = 3, verbose: bool = True) -> dict[str, Cost]:
    """Fit each tool's Cost from alone runs (median of reps): two sizes for scalable tools."""
    def once(t: Tool, k: int | None) -> float:
        if t.reset:
            subprocess.run(t.reset, cwd=t.cwd, capture_output=True)
        t0 = time.perf_counter()
        subprocess.run(t.cmd(k), cwd=t.cwd, capture_output=True, check=True)
        return time.perf_counter() - t0

    def wall(t: Tool, k: int | None) -> float:
        return statistics.median(once(t, k) for _ in range(reps))

    out = {}
    for name in sorted(set(names) - {"sleep"}):
        t = TOOLS[name]
        if t.n:
            lo, hi = max(1, t.n // 10), t.n
            w_lo, w_hi = wall(t, lo), wall(t, hi)
            u = (w_hi - w_lo) / (hi - lo)
            out[name] = Cost(max(0.0, w_lo - lo * u), u)
        else:
            out[name] = Cost(0.0, wall(t, None))
        if verbose:
            c = out[name]
            print(f"calibrated {name}: {c.s0:.2f} s + {c.u * 1000:.1f} ms/unit", flush=True)
    return out


def setup() -> None:
    WS.mkdir(parents=True, exist_ok=True)
    BIN.mkdir(exist_ok=True)
    cc = os.environ.get("CC") or shutil.which("clang") or "cc"   # GB10 has only gcc
    subprocess.run([cc, "-O2", "-pthread", str(KERNELS / "stream.c"), "-o", str(BIN / "stream")],
                   check=True)
    if not LLAMA.exists():
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp",
                        str(LLAMA)], check=True)
    if not (LLAMA / "build").exists():
        subprocess.run(["cmake", "-B", "build", "-DGGML_METAL=OFF", "-DLLAMA_CURL=OFF",
                        "-DLLAMA_BUILD_TESTS=OFF", "-DLLAMA_BUILD_EXAMPLES=OFF",
                        "-DLLAMA_BUILD_SERVER=OFF", "-DCMAKE_BUILD_TYPE=Release"],
                       cwd=LLAMA, check=True, capture_output=True)
    if not PYREPO.exists():
        subprocess.run(["git", "clone", "--depth", "1",
                        "https://github.com/more-itertools/more-itertools", str(PYREPO)], check=True)
    missing = [t for t in ("rg", CXX, "cmake") if shutil.which(t) is None]
    if missing:
        print("missing on PATH:", missing)


if __name__ == "__main__":
    if sys.argv[1:] == ["setup"]:
        setup()
    else:
        for t in TOOLS.values():
            print(f"{t.name:12s} {' '.join(t.cmd())}")
