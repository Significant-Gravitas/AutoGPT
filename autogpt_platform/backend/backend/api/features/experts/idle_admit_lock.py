"""Serialize expert turn admission so an idle run cannot start beside an owner turn.

Owner chat admission and idle-run admission take the same Redis lock for one
expert. The idle path rechecks whether the expert is busy while it holds the
lock, then admits. An owner turn that started after the sweep's earlier check
is visible by then, and an idle admit that won the lock finishes marking its
chat running before the owner admit proceeds.
"""

import logging
from asyncio import sleep
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from time import monotonic
from uuid import uuid4

from backend.data.redis_client import get_redis_async
from backend.executor.cluster_lock import AsyncClusterLock

logger = logging.getLogger(__name__)

_LOCK_PREFIX = "copilot:expert-admit:"
_LOCK_TTL_SECONDS = 30
_WAIT_SECONDS = 5.0
_POLL_SECONDS = 0.05


@asynccontextmanager
async def expert_admission_lock(user_id: str, expert_id: str) -> AsyncIterator[bool]:
    """Hold the expert admission lock. Yields False when it could not be taken."""
    lock = AsyncClusterLock(
        redis=await get_redis_async(),
        key=f"{_LOCK_PREFIX}{user_id}:{expert_id}",
        owner_id=uuid4().hex,
        timeout=_LOCK_TTL_SECONDS,
    )
    deadline = monotonic() + _WAIT_SECONDS
    held = False
    try:
        while True:
            owner = await lock.try_acquire()
            if owner == lock.owner_id:
                held = True
                break
            if monotonic() >= deadline:
                logger.warning(
                    "Expert admission lock for %s was not free in time",
                    expert_id[:12],
                )
                break
            await sleep(_POLL_SECONDS)
        yield held
    finally:
        if held:
            await lock.release()
