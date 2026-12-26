"""Serialize explicit schedule restarts with workflow removal."""

import asyncio
import contextlib
from collections.abc import AsyncIterator, Iterator
from uuid import uuid4

from sqlalchemy import column, create_engine, select, table
from sqlalchemy.pool import NullPool

from backend.data.redis_client import get_redis, get_redis_async
from backend.executor.cluster_lock import AsyncClusterLock, ClusterLock
from backend.util.exceptions import ConflictError


def _trigger_key(user_id: str, expert_id: str) -> str:
    return f"expert:workflow-triggers:{user_id}:{expert_id}"


@contextlib.contextmanager
def workflow_creation_lock(user_id: str, expert_id: str) -> Iterator[None]:
    """Keep a new job from appearing after removal has listed its triggers."""
    lock = ClusterLock(
        redis=get_redis(),
        key=_trigger_key(user_id, expert_id),
        owner_id=uuid4().hex,
        timeout=300,
    )
    if lock.try_acquire() != lock.owner_id:
        raise ConflictError("Expert schedules are changing. Please retry.")
    try:
        yield
    finally:
        lock.release()


@contextlib.asynccontextmanager
async def workflow_trigger_lock(
    user_id: str, expert_id: str
) -> AsyncIterator[AsyncClusterLock]:
    # An expert can have two installations of one graph. Removal sweeps
    # both, so locking one installation ID would not cover every restart.
    # Trigger cleanup can take longer than a Prisma transaction. Keep the
    # installation available for retry until cleanup finishes, as before.
    lock = AsyncClusterLock(
        redis=await get_redis_async(),
        key=_trigger_key(user_id, expert_id),
        owner_id=uuid4().hex,
        timeout=300,
    )
    if await lock.try_acquire() != lock.owner_id:
        raise ConflictError("Could not lock this workflow. Please retry.")

    async def renew() -> None:
        while True:
            await asyncio.sleep(60)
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
    url: str, schema: str, user_id: str, expert_id: str, workflow_ids: set[str]
) -> Iterator[None]:
    """Keep the pause and installation checks valid through the local job write.

    Use an independent platform connection. The jobstore can be a throwaway
    SQLite database and its pool must remain available for the actual resume.
    Pausing and archiving the expert do not require a Redis lease.
    """
    expert = table(
        "Expert",
        column("id"),
        column("ownerUserId"),
        column("isArchived"),
        column("isTemplate"),
        column("visibility"),
        column("schedulesPausedAt"),
        schema=schema,
    )
    workflow = table("ExpertWorkflow", column("id"), column("expertId"), schema=schema)
    if not workflow_ids:
        raise ConflictError("This workflow is no longer active on the expert.")
    statement = (
        select(workflow.c.id)
        .select_from(workflow.join(expert, workflow.c.expertId == expert.c.id))
        .where(
            workflow.c.id.in_(workflow_ids),
            expert.c.id == expert_id,
            expert.c.ownerUserId == user_id,
            expert.c.isArchived.is_(False),
            expert.c.isTemplate.is_(False),
            expert.c.visibility == "PRIVATE",
            expert.c.schedulesPausedAt.is_(None),
        )
        .order_by(workflow.c.id)
        .with_for_update(read=True)
    )
    engine = create_engine(
        url,
        poolclass=NullPool,
        connect_args={"connect_timeout": 5, "options": "-c lock_timeout=5000"},
    )
    with engine.begin() as connection:
        result = connection.execute(statement)
        if set(result.scalars()) != workflow_ids:
            raise ConflictError("This workflow is no longer active on the expert.")
        yield
