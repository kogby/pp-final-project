"""Scheduling concurrent coding agents on unified-memory hardware."""

import platform
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def host() -> str:
    """Machine tag that keeps results from different hardware apart, e.g. Apple-M4."""
    chip = ""
    if platform.system() == "Darwin":
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                              capture_output=True, text=True).stdout.strip()
    elif shutil.which("nvidia-smi"):
        chip = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip().split("\n")[0]
    return (chip or platform.node()).replace(" ", "-")
