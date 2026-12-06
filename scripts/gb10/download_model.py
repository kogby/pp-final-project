"""Download the Qwen3-8B Q4_K_M GGUF with resumable ranged requests, then check sha256.

    python3 scripts/gb10/download_model.py [OUT]    # default data/models/Qwen3-8B-Q4_K_M.gguf

On a slow shared link (the GB10 we used gets 0.7-3.5 MB/s) one long curl is fragile, so
the file is fetched in 32 MB chunks by 8 workers. An interrupted chunk resumes where it
stopped, and rerunning the script skips the chunks already done. ModelScope was the
fastest mirror from Taiwan; Hugging Face is the fallback. Both serve the same file.
"""

import hashlib
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NAME = "Qwen3-8B-Q4_K_M.gguf"
SIZE = 5027783488
SHA256 = "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785"
URLS = [f"https://modelscope.cn/models/Qwen/Qwen3-8B-GGUF/resolve/master/{NAME}",
        f"https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/main/{NAME}"]
CHUNK = 32 << 20


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def fetch(part: Path, a: int, e: int) -> None:
    """Make part hold bytes [a, e) of the file, appending from where it stopped."""
    for tries in range(60):
        n = part.stat().st_size if part.exists() else 0
        if n == e - a:
            return
        if n > e - a:            # a mirror ignored the range: start this chunk over
            part.unlink()
            n = 0
        with open(part, "ab") as out:
            # -f: an HTTP error writes nothing. Abort connections stalled below 20 KB/s.
            subprocess.run(["curl", "-sfL", "-r", f"{a + n}-{e - 1}", "--speed-limit", "20000",
                            "--speed-time", "30", URLS[tries % len(URLS)]], stdout=out)
        if part.stat().st_size == n:
            time.sleep(min(60, 2 ** min(tries, 6)))    # no progress: back off
    if not (part.exists() and part.stat().st_size == e - a):
        raise RuntimeError(f"chunk at byte {a} did not finish after 60 tries; check the network")


def main() -> None:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else f"data/models/{NAME}")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size == SIZE and sha256(out) == SHA256:
        print(f"{out} already complete")
        return
    parts = out.parent / (out.name + ".parts")
    parts.mkdir(exist_ok=True)
    ranges = [(a, min(a + CHUNK, SIZE)) for a in range(0, SIZE, CHUNK)]
    with ThreadPoolExecutor(8) as ex:
        jobs = [ex.submit(fetch, parts / f"{a:012d}", a, e) for a, e in ranges]
        for k, j in enumerate(jobs, 1):
            j.result()
            if k % 10 == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)} chunks", flush=True)
    with open(out, "wb") as f:
        for a, _ in ranges:
            with open(parts / f"{a:012d}", "rb") as p:
                shutil.copyfileobj(p, f)
    if sha256(out) != SHA256:
        sys.exit(f"sha256 mismatch for {out}; delete {parts} and {out}, then rerun")
    shutil.rmtree(parts)
    print(f"{out} OK (sha256 {SHA256[:12]}...)")


if __name__ == "__main__":
    main()
