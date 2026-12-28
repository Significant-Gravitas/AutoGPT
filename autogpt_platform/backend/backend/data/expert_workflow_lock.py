"""Serialize explicit schedule restarts with workflow removal."""

import asyncio
import contextlib
import functools
from collections.abc import AsyncIterator, Callable, Iterator
from enum import Enum
from time import monotonic, sleep
from uuid import uuid4

from sqlalchemy import ColumnElement, TableClause, column, create_engine, select, table
from sqlalchemy.engine import Engine
from sqlalchemy.exc import OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from backend.data.expert_access import private_hire_fields
from backend.data.redis_client import get_redis, get_redis_async
from backend.executor.cluster_lock import AsyncClusterLock, ClusterLock
from backend.util.dropped_cancel import raise_a_dropped_cancel
from backend.util.exceptions import ConflictError

# How long a re-hire or removal waits for another holder of the expert's lease.
# Creates and resumes hold it briefly, so overlapping ones queue up instead of
# failing. Removal can hold it for minutes; a caller gives up after this.
LEASE_WAIT_SECONDS = 15.0
# How long a create, or the resume of one selected schedule, waits. Each waits
# on one of the Scheduler's shared threads, so it gives up sooner, at once when
# a removal holds the lease, and its caller retries the ConflictError (a 409).
CREATE_LEASE_WAIT_SECONDS = 2.5
_FIRST_BACKOFF_SECONDS = 0.05
_MAX_BACKOFF_SECONDS = 1.0
# How often a long holder renews its 300 s lease.
HEARTBEAT_SECONDS = 60.0
# A removal's lease value starts with this, so a create that finds one gives
# up at once instead of holding a Scheduler thread for the whole wait.
_REMOVAL_OWNER_PREFIX = "removal:"
# How long an installation check waits for a connection from its small pool.
# The check runs on a Scheduler thread, so it fails fast instead of waiting
# out SQLAlchemy's 30 s default behind other writes.
POOL_TIMEOUT_SECONDS = 2.0
# PostgreSQL's lock_not_available, raised when lock_timeout runs out.
_LOCK_NOT_AVAILABLE = "55P03"


def _trigger_key(user_id: str, expert_id: str) -> str:
    return f"expert:workflow-triggers:{user_id}:{expert_id}"


def _backoffs() -> Iterator[float]:
    delay = _FIRST_BACKOFF_SECONDS
    while True:
        yield delay
        delay = min(delay * 2, _MAX_BACKOFF_SECONDS)


def _deadline(wait: float) -> float:
    return monotonic() + wait


def _acquire(lock: ClusterLock, wait: float, *, yield_to_removal: bool = False) -> bool:
    deadline = _deadline(wait)
    for delay in _backoffs():
        holder = lock.try_acquire()
        if holder == lock.owner_id:
            return True
        if yield_to_removal and _is_removal(holder):
            return False
        left = deadline - monotonic()
        if left <= 0:
            return False
        sleep(min(delay, left))
    return False  # pragma: no cover - the backoff never ends


async def _acquire_async(
    lock: AsyncClusterLock, wait: float, *, yield_to_removal: bool = False
) -> bool:
    deadline = _deadline(wait)
    for delay in _backoffs():
        holder = await lock.try_acquire()
        if holder == lock.owner_id:
            return True
        if yield_to_removal and _is_removal(holder):
            return False
        left = deadline - monotonic()
        if left <= 0:
            return False
        await asyncio.sleep(min(delay, left))
    return False  # pragma: no cover - the backoff never ends


def _is_removal(holder: str | None) -> bool:
    return holder is not None and holder.startswith(_REMOVAL_OWNER_PREFIX)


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

    Waits, with backoff, up to *wait* seconds (``CREATE_LEASE_WAIT_SECONDS``
    by default) for a create, resume or re-hire holding the lease, then
    raises a retryable ``ConflictError``. A removal
    can hold it for minutes, so a create that finds one gives up at once
    rather than block the Scheduler thread it runs on."""
    lock = ClusterLock(
        redis=get_redis(),
        key=_trigger_key(user_id, expert_id),
        owner_id=uuid4().hex,
        timeout=300,
    )
    if wait is None:
        wait = CREATE_LEASE_WAIT_SECONDS
    if not _acquire(lock, wait, yield_to_removal=True):
        raise ConflictError("Expert schedules are changing. Please retry.")
    try:
        yield lock
    finally:
        lock.release()


@contextlib.asynccontextmanager
async def workflow_trigger_lock(
    user_id: str,
    expert_id: str,
    wait: float | None = None,
    *,
    removal: bool = False,
    yield_to_removal: bool = False,
) -> AsyncIterator[AsyncClusterLock]:
    # An expert can have two installations of one graph. Removal sweeps
    # both, so locking one installation ID would not cover every restart.
    # Removal holds this lease from its schedule sweep through the unlink
    # transaction, which can outlast the lease timeout, so a heartbeat renews
    # it until the holder is done. Re-hire holds it while restoring triggers.
    # *removal* marks the lease as a removal's, which a create does not wait
    # for. With *yield_to_removal* this holder does not wait for one either:
    # it raises the retryable ``ConflictError`` at once.
    owner_id = uuid4().hex
    lock = AsyncClusterLock(
        redis=await get_redis_async(),
        key=_trigger_key(user_id, expert_id),
        owner_id=f"{_REMOVAL_OWNER_PREFIX}{owner_id}" if removal else owner_id,
        timeout=300,
    )
    if not await _acquire_async(
        lock,
        LEASE_WAIT_SECONDS if wait is None else wait,
        yield_to_removal=yield_to_removal,
    ):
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
    the private hire it was then, by the same ``private_hire_fields`` that
    ``owner_access_where`` uses: the shared lock makes a later archive, pause
    or handover wait for the write.

    Use the platform database, not the jobstore's pool: the jobstore can be a
    throwaway SQLite database and its pool must remain available for the
    actual write. Pausing and archiving the expert do not require a Redis
    lease.
    """
    private_hire = private_hire_fields()
    expert = table(
        "Expert",
        column("id"),
        column("isArchived"),
        column("schedulesPausedAt"),
        *(column(name) for name in private_hire),
        schema=schema,
    )
    workflow = table("ExpertWorkflow", column("id"), column("expertId"), schema=schema)
    if not workflow_ids:
        raise ConflictError("This workflow is no longer active on the expert.")
    conditions = [
        workflow.c.id.in_(workflow_ids),
        expert.c.id == expert_id,
        expert.c.isArchived.is_(False),
        *_column_conditions(expert, private_hire),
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
    with contextlib.ExitStack() as stack:
        try:
            connection = stack.enter_context(_engine(url).begin())
            active = set(connection.execute(statement).scalars())
        except PoolTimeoutError as exc:
            raise ConflictError("Expert schedules are changing. Please retry.") from exc
        except OperationalError as exc:
            if getattr(exc.orig, "pgcode", None) != _LOCK_NOT_AVAILABLE:
                raise
            raise ConflictError("Expert schedules are changing. Please retry.") from exc
        if active != workflow_ids:
            raise ConflictError("This workflow is no longer active on the expert.")
        if not held():
            raise ConflictError("Expert schedules are changing. Please retry.")
        yield


def _column_conditions(
    columns: TableClause, values: dict[str, object]
) -> list[ColumnElement[bool]]:
    """*values*, a Prisma filter of plain column values, in SQLAlchemy Core.

    Raises:
        TypeError: a value is not a plain one (a relation or an operator),
            which this check cannot follow, so it must not silently drop it.
    """
    conditions: list[ColumnElement[bool]] = []
    for name, value in values.items():
        if isinstance(value, Enum):
            value = value.value
        if isinstance(value, bool):
            conditions.append(columns.c[name].is_(value))
        elif isinstance(value, str):
            conditions.append(columns.c[name] == value)
        else:
            raise TypeError(f"Expert.{name} = {value!r} has no column check")
    return conditions


@functools.cache
def _engine(url: str) -> Engine:
    """One small pool per database for the scheduler's installation checks.

    Each check holds a connection only for one job write. A check that finds
    every connection taken gives up after ``POOL_TIMEOUT_SECONDS``."""
    return create_engine(
        url,
        pool_size=2,
        max_overflow=3,
        pool_timeout=POOL_TIMEOUT_SECONDS,
        pool_pre_ping=True,
        connect_args={"connect_timeout": 5, "options": "-c lock_timeout=5000"},
    )
