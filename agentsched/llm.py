"""llama-server launcher and async client.

Agents talk to one llama-server with N slots (continuous batching). Prompts are
token-id lists so prefill lengths match the trace exactly; `cache_prompt` plus a
fixed slot per agent keeps each agent's prefix in KV cache between steps.

The RAM prompt cache is off by default (`cache_ram=0`). With it on (llama-server's
default, 8 GiB), every new task copies the KV of each idle slot whose tokens changed
into host RAM. On unified memory that copy lands in the same DRAM pool, and the
replay sends a request per decode chunk, so it would add hidden memcpy traffic and
memory to every multi-agent run.

Slot save/restore (`slot_save_path`) writes or reads one slot's KV to a file. It
runs on the server's main loop, so every slot stalls while it runs. llama.cpp
writes with buffered fwrite and no fsync, so a save returns once the data is in the
page cache, and a restore right after a save reads from RAM.
"""

from __future__ import annotations

import asyncio
import os
import random
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import httpx

from agentsched import ROOT

MODEL = Path(os.environ.get("AGENTSCHED_MODEL", ROOT / "data/models/Qwen3-8B-Q4_K_M.gguf"))
SLOT_DIR = ROOT / "data/slots"
PORT = int(os.environ.get("AGENTSCHED_PORT", 8080))  # 8080 is taken on the shared GB10


@contextmanager
def server(n_slots: int, ctx_per_slot: int, model: Path = MODEL, port: int = PORT,
           log: Path | None = None, cache_ram: int = 0, slot_save_path: Path | None = None,
           extra: tuple[str, ...] = ()):
    """Run llama-server for the duration of the block.

    cache_ram: MiB of RAM prompt cache (0 = off). slot_save_path: enables the
    /slots save/restore API, with files kept in that directory.
    """
    argv = ["llama-server", "-m", str(model), "--port", str(port), "-np", str(n_slots),
            "-c", str(n_slots * ctx_per_slot), "-fa", "on", "--no-webui",
            "--cont-batching", "--metrics", "--slots", "--cache-ram", str(cache_ram)]
    if slot_save_path is not None:
        slot_save_path.mkdir(parents=True, exist_ok=True)
        argv += ["--slot-save-path", str(slot_save_path)]
    argv += list(extra)
    out = open(log, "w") if log else subprocess.DEVNULL
    proc = subprocess.Popen(argv, stdout=out, stderr=subprocess.STDOUT)
    url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.time() + 180
        while time.time() < deadline:
            try:
                if httpx.get(f"{url}/health", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited ({proc.returncode}); see {log}")
            time.sleep(0.5)
        else:
            raise TimeoutError("llama-server did not become healthy")
        yield url
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
        if log:
            out.close()


class Client:
    def __init__(self, url: str):
        self.url = url
        self.http = httpx.AsyncClient(base_url=url, timeout=None)

    async def complete(self, tokens: list[int], n_predict: int, slot: int) -> dict:
        """Prefill `tokens` (reusing cached prefix) and decode exactly n_predict tokens."""
        r = await self.http.post("/completion", json={
            "prompt": tokens,
            "n_predict": n_predict,
            "ignore_eos": True,
            "temperature": 0.0,
            "seed": 0,
            "cache_prompt": True,
            "id_slot": slot,
            "return_tokens": True,
            "samplers": ["top_k"],
            "top_k": 1,
        })
        r.raise_for_status()
        j = r.json()
        t = j.get("timings", {})
        return {
            "tokens": j.get("tokens", []),
            "n_cached": t.get("cache_n", 0),
            "n_prefill": t.get("prompt_n", 0),
            "prefill_ms": t.get("prompt_ms", 0.0),
            "n_decode": t.get("predicted_n", 0),
            "decode_ms": t.get("predicted_ms", 0.0),
        }

    async def slot_save(self, slot: int, filename: str) -> dict:
        """Write the slot's tokens and KV to <slot_save_path>/filename. Stalls all slots."""
        j = await self._slot_action(slot, "save", filename)
        return {"n_tokens": j["n_saved"], "bytes": j["n_written"], "ms": j["timings"]["save_ms"]}

    async def slot_restore(self, slot: int, filename: str) -> dict:
        """Load a saved file into `slot` (any slot, not only the one it came from)."""
        j = await self._slot_action(slot, "restore", filename)
        return {"n_tokens": j["n_restored"], "bytes": j["n_read"],
                "ms": j["timings"]["restore_ms"]}

    async def slot_erase(self, slot: int) -> dict:
        """Drop the slot's tokens; the next request to it prefills from scratch."""
        j = await self._slot_action(slot, "erase")
        return {"n_tokens": j["n_erased"]}

    async def _slot_action(self, slot: int, action: str, filename: str | None = None) -> dict:
        body = {"filename": filename} if filename else {}
        r = await self.http.post(f"/slots/{slot}", params={"action": action}, json=body)
        r.raise_for_status()
        return r.json()

    async def close(self) -> None:
        await self.http.aclose()


async def busy(url: str, mode: str, stop: asyncio.Event) -> None:
    """Keep the server busy until stop is set: "decode" streams long generations from a
    short prompt (bandwidth-bound), "prefill" sends fresh 4k-token prompts (compute-bound)."""
    c = Client(url)
    rng = random.Random(1)
    while not stop.is_set():
        if mode == "decode":
            await c.complete([rng.randrange(1000, 30000) for _ in range(64)], 256, slot=0)
        else:
            await c.complete([rng.randrange(1000, 30000) for _ in range(4000)], 1, slot=0)
    await c.close()
