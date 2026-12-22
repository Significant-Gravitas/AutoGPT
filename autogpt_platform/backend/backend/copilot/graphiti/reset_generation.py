"""A memory graph's reset generation, so an episode queued before an
expert's reset is not written into the graph the reset erased.

Every ingestion payload carries the generation its graph had when it was
queued (``ingest._enqueue_payload``). A reset erases the graph through
``erase_scope_for_reset``, which takes the graph's write lock
(``scope_lock.py``), moves the generation on and erases, all under the lock.
The ingestion worker compares the payload's generation with the graph's
under the same lock, right before it writes (``ingest._write_locked``), and
drops, logged at info, an episode queued under an earlier one. So an
episode either lands before the reset's erase, which then erases it, or
finds the generation moved on and is not written.

The generation is a Redis key per graph (``MemoryScope.redis_key``'s
``reset_generation``), with no expiry: the queue it guards lives in a
process, so the key only has to outlive the episodes queued in one. Its
value is an opaque token, new at each reset, and an episode is written only
when its token is the graph's current one, so a key Redis lost reads as
"never reset" and drops whatever was queued after an earlier reset rather
than letting it through. A graph never reset has no key; its generation is
the empty token, and so is the generation of a payload that carries none.

What is not covered:
- Redis unreachable. The reset can neither take the write lock nor move
  the generation on, so it fails before erasing and is safe to retry. An episode queued meanwhile is stamped with the
  empty token (logged), so it is dropped if its graph was ever reset. A
  worker that cannot read the generation writes anyway, with a warning, as
  it writes without the lock (``scope_lock.py``).
- A key Redis lost while an episode queued before its graph's first reset
  waits: both read as the empty token, so that episode is written.
"""

import logging
import sys
import uuid
from typing import cast

from backend.data.redis_client import get_redis_async

from .erase import erase_scope
from .scope import MemoryScope, reset_generation_key
from .scope_lock import LockState, graph_write_lock

if sys.version_info >= (3, 11):
    from asyncio import timeout
else:
    from async_timeout import timeout

logger = logging.getLogger(__name__)

# How long a reset waits for the writer holding the graph's lock (an
# ingestion's episode, a forget) before it fails and can be tried again.
RESET_LOCK_WAIT_SECONDS = 30
# The generation of a graph never reset, and of a payload that carries none.
NEVER_RESET = ""
# ``get_redis_async`` retries a lost connection for minutes; every read and
# write here is bounded, like the write lock's.
_REDIS_TIMEOUT_SECONDS = 2.0


class GraphBusyError(Exception):
    """Another writer kept the graph's write lock for the whole wait."""


class GraphLockUnavailableError(Exception):
    """Redis could not be reached to take the graph's write lock."""


async def erase_scope_for_reset(scope: MemoryScope) -> int:
    """Move *scope*'s generation on and erase its graph, holding the graph's
    write lock; returns how many nodes were erased. Raises ``GraphBusyError``
    when another writer kept the lock, ``GraphLockUnavailableError`` when
    Redis could not be reached to take it, and whatever Redis raised when the
    generation could not be moved on, all before anything is erased: unlike
    an ingestion or a forget, a reset never erases without the lock."""
    group_id = scope.group_id
    wait = RESET_LOCK_WAIT_SECONDS
    async with graph_write_lock(group_id, wait_seconds=wait) as lock:
        if lock is LockState.BUSY:
            raise GraphBusyError(f"Graph {group_id[:20]} is being written to")
        if lock is not LockState.HELD:
            raise GraphLockUnavailableError(
                f"Graph {group_id[:20]}'s write lock is unavailable"
            )
        await _move_on(group_id)
        return await erase_scope(scope)


async def generation_to_stamp(group_id: str) -> str:
    """The generation to stamp on an episode queued now: the graph's, or
    ``NEVER_RESET`` when Redis cannot say (the episode is then dropped if the
    graph was ever reset)."""
    try:
        return await _current(group_id)
    except Exception:
        logger.warning(
            f"Could not read graph {group_id[:20]}'s reset generation; the "
            "episode is queued as if the graph was never reset",
            exc_info=True,
        )
        return NEVER_RESET


async def queued_before_a_reset(group_id: str, generation: str) -> bool:
    """Whether an episode queued under *generation* was queued before the
    graph's latest reset. Asked holding the graph's write lock. False, with
    a warning, when Redis cannot say."""
    try:
        current = await _current(group_id)
    except Exception:
        logger.warning(
            f"Could not read graph {group_id[:20]}'s reset generation; "
            "writing the episode unchecked",
            exc_info=True,
        )
        return False
    return current != generation


async def _current(group_id: str) -> str:
    async with timeout(_REDIS_TIMEOUT_SECONDS):
        redis = await get_redis_async()
        # The client decodes replies: a value is a ``str``, as the write
        # lock reads it (``scope_lock.py``).
        current = cast(str | None, await redis.get(reset_generation_key(group_id)))
    return current or NEVER_RESET


async def _move_on(group_id: str) -> None:
    async with timeout(_REDIS_TIMEOUT_SECONDS):
        redis = await get_redis_async()
        await redis.set(reset_generation_key(group_id), uuid.uuid4().hex)
