import asyncio

import pytest

from openhands.agent_server.event_service import (
    ConversationRunLimitExceeded,
    RunSlot,
)


@pytest.mark.asyncio
async def test_run_slot_acquire_immediate_limit_when_wait_timeout_zero():
    sem = asyncio.Semaphore(1)
    with await RunSlot.acquire(sem):
        with pytest.raises(ConversationRunLimitExceeded):
            await RunSlot.acquire(sem, wait_timeout=0.0)


@pytest.mark.asyncio
async def test_run_slot_acquire_waits_for_free_slot_within_timeout():
    sem = asyncio.Semaphore(1)
    holder = await RunSlot.acquire(sem)

    async def release_soon():
        await asyncio.sleep(0.05)
        holder.release()

    task = asyncio.create_task(release_soon())
    try:
        with await RunSlot.acquire(sem, wait_timeout=1.0) as slot:
            assert slot.live_handles == 1
    finally:
        await task


@pytest.mark.asyncio
async def test_run_slot_acquire_raises_after_wait_timeout_expires():
    sem = asyncio.Semaphore(1)
    with await RunSlot.acquire(sem):
        with pytest.raises(ConversationRunLimitExceeded):
            await RunSlot.acquire(sem, wait_timeout=0.05)
