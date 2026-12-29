import asyncio
import os
import threading
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from weakref import WeakKeyDictionary


_ENV_VAR = "OH_LLM_MAX_CONCURRENT_PER_MODEL"
_SYNC_LOCK = threading.Lock()
_SYNC_SEMAPHORES: dict[tuple[str, str, int], threading.BoundedSemaphore] = {}
_ASYNC_SEMAPHORES: WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[tuple[str, str, int], asyncio.Semaphore]
] = WeakKeyDictionary()


def _max_concurrent_per_model() -> int:
    raw = os.environ.get(_ENV_VAR, "").strip()
    if not raw:
        return 0
    try:
        value = int(raw)
    except ValueError:
        return 0
    return value if value > 0 else 0


def _key(base_url: str | None, model: str, limit: int) -> tuple[str, str, int]:
    return ((base_url or "").rstrip("/"), model, limit)


@contextmanager
def llm_concurrency_slot(base_url: str | None, model: str) -> Iterator[None]:
    limit = _max_concurrent_per_model()
    if limit <= 0:
        yield
        return
    key = _key(base_url, model, limit)
    with _SYNC_LOCK:
        sem = _SYNC_SEMAPHORES.get(key)
        if sem is None:
            sem = threading.BoundedSemaphore(limit)
            _SYNC_SEMAPHORES[key] = sem
    sem.acquire()
    try:
        yield
    finally:
        sem.release()


@asynccontextmanager
async def async_llm_concurrency_slot(
    base_url: str | None, model: str
) -> AsyncIterator[None]:
    limit = _max_concurrent_per_model()
    if limit <= 0:
        yield
        return
    loop = asyncio.get_running_loop()
    key = _key(base_url, model, limit)
    per_loop = _ASYNC_SEMAPHORES.get(loop)
    if per_loop is None:
        per_loop = {}
        _ASYNC_SEMAPHORES[loop] = per_loop
    sem = per_loop.get(key)
    if sem is None:
        sem = asyncio.Semaphore(limit)
        per_loop[key] = sem
    async with sem:
        yield
