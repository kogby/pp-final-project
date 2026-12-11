"""llama-server wrapper + async client.

Prompts are sent as token ids so prefill lengths match the trace exactly. Note that
slot save/restore blocks the server's main loop (all slots stall while it runs).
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
PORT = int(os.environ.get("AGENTSCHED_PORT", 8080))


@contextmanager
def server(n_slots: int, ctx_per_slot: int, model: Path = MODEL, port: int = PORT,
           log: Path | None = None, slot_save_path: Path | None = None,
           extra: tuple[str, ...] = ()):
    # --cache-ram 0: the RAM prompt cache would copy idle KV caches into the same
    # (unified) memory on every request
    argv = ["llama-server", "-m", str(model), "--port", str(port), "-np", str(n_slots),
            "-c", str(n_slots * ctx_per_slot), "-fa", "on", "--no-webui",
            "--cont-batching", "--metrics", "--slots", "--cache-ram", "0"]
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
        j = await self._slot_action(slot, "save", filename)
        return {"n_tokens": j["n_saved"], "bytes": j["n_written"], "ms": j["timings"]["save_ms"]}

    async def slot_restore(self, slot: int, filename: str) -> dict:
        # can restore into a different slot than it was saved from
        j = await self._slot_action(slot, "restore", filename)
        return {"n_tokens": j["n_restored"], "bytes": j["n_read"],
                "ms": j["timings"]["restore_ms"]}

    async def slot_erase(self, slot: int) -> dict:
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
    # keep the server busy: long decodes, or fresh 4k prompts for "prefill"
    c = Client(url)
    rng = random.Random(1)
    while not stop.is_set():
        if mode == "decode":
            await c.complete([rng.randrange(1000, 30000) for _ in range(64)], 256, slot=0)
        else:
            await c.complete([rng.randrange(1000, 30000) for _ in range(4000)], 1, slot=0)
    await c.close()
