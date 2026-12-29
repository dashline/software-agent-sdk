import asyncio
import threading
import time

import pytest

from openhands.sdk.llm.utils.concurrency import (
    async_llm_concurrency_slot,
    llm_concurrency_slot,
)


@pytest.mark.asyncio
async def test_async_llm_concurrency_slot_limits_inflight(monkeypatch):
    monkeypatch.setenv("OH_LLM_MAX_CONCURRENT_PER_MODEL", "2")
    active = 0
    peak = 0

    async def worker():
        nonlocal active, peak
        async with async_llm_concurrency_slot(
            "https://infer.invalid/v1", "openai/ide/muse"
        ):
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.03)
            active -= 1

    await asyncio.gather(*(worker() for _ in range(6)))
    assert peak == 2


def test_sync_llm_concurrency_slot_limits_inflight(monkeypatch):
    monkeypatch.setenv("OH_LLM_MAX_CONCURRENT_PER_MODEL", "2")
    lock = threading.Lock()
    active = 0
    peak = 0

    def worker():
        nonlocal active, peak
        with llm_concurrency_slot("https://infer.invalid/v1", "openai/ide/muse"):
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.03)
            with lock:
                active -= 1

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak == 2


@pytest.mark.asyncio
async def test_llm_concurrency_slot_disabled_by_default(monkeypatch):
    monkeypatch.delenv("OH_LLM_MAX_CONCURRENT_PER_MODEL", raising=False)
    active = 0
    peak = 0

    async def worker():
        nonlocal active, peak
        async with async_llm_concurrency_slot(
            "https://infer.invalid/v1", "openai/ide/muse"
        ):
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.02)
            active -= 1

    await asyncio.gather(*(worker() for _ in range(4)))
    assert peak == 4
