"""Serialize explicit schedule restarts with workflow removal."""

import asyncio
import contextlib
import functools
import time
from collections.abc import AsyncIterator, Callable, Iterator
from uuid import uuid4

from sqlalchemy import column, create_engine, select, table
from sqlalchemy.engine import Engine

from backend.data.redis_client import get_redis, get_redis_async
from backend.executor.cluster_lock import AsyncClusterLock, ClusterLock
from backend.util.dropped_cancel import raise_a_dropped_cancel
from backend.util.exceptions import ConflictError

# How long a create or resume waits for another holder of the expert's lease.
# Creates and resumes hold it briefly, so overlapping ones queue up instead of
# failing. Removal can hold it for minutes; a caller gives up after this.
LEASE_WAIT_SECONDS = 15.0
_FIRST_BACKOFF_SECONDS = 0.05
_MAX_BACKOFF_SECONDS = 1.0
# How often a long holder renews its 300 s lease.
HEARTBEAT_SECONDS = 60.0


def _trigger_key(user_id: str, expert_id: str) -> str:
    return f"expert:workflow-triggers:{user_id}:{expert_id}"


def _backoffs() -> Iterator[float]:
    delay = _FIRST_BACKOFF_SECONDS
    while True:
        yield delay
        delay = min(delay * 2, _MAX_BACKOFF_SECONDS)


def _deadline(wait: float | None) -> float:
    return time.monotonic() + (LEASE_WAIT_SECONDS if wait is None else wait)


def _acquire(lock: ClusterLock, wait: float | None) -> bool:
    deadline = _deadline(wait)
    for delay in _backoffs():
        if lock.try_acquire() == lock.owner_id:
            return True
        left = deadline - time.monotonic()
        if left <= 0:
            return False
        time.sleep(min(delay, left))
    return False  # pragma: no cover - the backoff never ends


async def _acquire_async(lock: AsyncClusterLock, wait: float | None) -> bool:
    deadline = _deadline(wait)
    for delay in _backoffs():
        if await lock.try_acquire() == lock.owner_id:
            return True
        left = deadline - time.monotonic()
        if left <= 0:
            return False
        await asyncio.sleep(min(delay, left))
    return False  # pragma: no cover - the backoff never ends


def lease_held(lock: ClusterLock | AsyncClusterLock) -> bool:
    """Whether *lock* still holds its lease, read without the event loop.

    A writer checks this after taking the installation's shared row lock.
    Removal only gets the lease once the writer's has expired, and it waits
    for the row lock before listing schedules, so a writer that passes this
    check is always seen by the sweep."""
    value = get_redis().get(lock.key)
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return value == lock.owner_id


@contextlib.contextmanager
def workflow_creation_lock(
    user_id: str, expert_id: str, wait: float | None = None
) -> Iterator[ClusterLock]:
    """Keep a new job from appearing after removal has listed its triggers.

    Waits, with backoff, for a create, resume or removal holding the lease."""
    lock = ClusterLock(
        redis=get_redis(),
        key=_trigger_key(user_id, expert_id),
        owner_id=uuid4().hex,
        timeout=300,
    )
    if not _acquire(lock, wait):
        raise ConflictError("Expert schedules are changing. Please retry.")
    try:
        yield lock
    finally:
        lock.release()


@contextlib.asynccontextmanager
async def workflow_trigger_lock(
    user_id: str, expert_id: str, wait: float | None = None
) -> AsyncIterator[AsyncClusterLock]:
    # An expert can have two installations of one graph. Removal sweeps
    # both, so locking one installation ID would not cover every restart.
    # Removal holds this lease from its schedule sweep through the unlink
    # transaction, which can outlast the lease timeout, so a heartbeat renews
    # it until the holder is done. Re-hire holds it while restoring triggers.
    lock = AsyncClusterLock(
        redis=await get_redis_async(),
        key=_trigger_key(user_id, expert_id),
        owner_id=uuid4().hex,
        timeout=300,
    )
    if not await _acquire_async(lock, wait):
        raise ConflictError("Could not lock this workflow. Please retry.")

    async def renew() -> None:
        # Ends only when cancelled, even by a cancel a refresh dropped: the
        # holder's exit waits for it, so it must not renew forever.
        while True:
            raise_a_dropped_cancel()
            await asyncio.sleep(HEARTBEAT_SECONDS)
            if not await lock.refresh():
                return

    heartbeat = asyncio.create_task(renew())
    try:
        yield lock
    finally:
        heartbeat.cancel()
        try:
            with contextlib.suppress(asyncio.CancelledError):
                await heartbeat
        finally:
            await lock.release()


@contextlib.contextmanager
def active_installation(
    url: str,
    schema: str,
    expert_id: str,
    workflow_ids: set[str],
    *,
    require_unpaused: bool,
    held: Callable[[], bool],
) -> Iterator[None]:
    """Keep the installation (and, with *require_unpaused*, the pause) checks
    valid through the local job write.

    A resume requires the expert's schedules not to be paused. A create does
    not: a job created while they are paused is saved, and the run-time check
    skips its runs until the pause is lifted.

    *held* says whether the caller still holds the expert's lease. It is
    checked under the shared row lock, which removal waits for before it
    lists schedules, so a write that goes ahead here is one the sweep sees.

    Whether the caller may reach the expert is decided before this, by
    ``get_expert`` under the same lease. Here the expert only has to still be
    the private hire it was then: the shared lock makes a later archive,
    pause or handover wait for the write.

    Use the platform database, not the jobstore's pool: the jobstore can be a
    throwaway SQLite database and its pool must remain available for the
    actual write. Pausing and archiving the expert do not require a Redis
    lease.
    """
    expert = table(
        "Expert",
        column("id"),
        column("ownerType"),
        column("isArchived"),
        column("isTemplate"),
        column("visibility"),
        column("schedulesPausedAt"),
        schema=schema,
    )
    workflow = table("ExpertWorkflow", column("id"), column("expertId"), schema=schema)
    if not workflow_ids:
        raise ConflictError("This workflow is no longer active on the expert.")
    conditions = [
        workflow.c.id.in_(workflow_ids),
        expert.c.id == expert_id,
        expert.c.ownerType == "USER",
        expert.c.isArchived.is_(False),
        expert.c.isTemplate.is_(False),
        expert.c.visibility == "PRIVATE",
    ]
    if require_unpaused:
        conditions.append(expert.c.schedulesPausedAt.is_(None))
    statement = (
        select(workflow.c.id)
        .select_from(workflow.join(expert, workflow.c.expertId == expert.c.id))
        .where(*conditions)
        .order_by(workflow.c.id)
        .with_for_update(read=True)
    )
    with _engine(url).begin() as connection:
        result = connection.execute(statement)
        if set(result.scalars()) != workflow_ids:
            raise ConflictError("This workflow is no longer active on the expert.")
        if not held():
            raise ConflictError("Expert schedules are changing. Please retry.")
        yield


@functools.cache
def _engine(url: str) -> Engine:
    """One small pool per database for the scheduler's installation checks.

    Each check holds a connection only for one job write."""
    return create_engine(
        url,
        pool_size=2,
        max_overflow=3,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 5, "options": "-c lock_timeout=5000"},
    )
