"""The per-expert lease waits for a short holder, and only a resume requires
the expert's schedules not to be paused."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.data import expert_workflow_lock
from backend.util.exceptions import ConflictError
from backend.util.testing import DroppedCancel, cancel_left_running


class _Lease:
    """A lease someone else holds for the first *busy* tries."""

    def __init__(self, busy: int):
        self.owner_id = "me"
        self.busy = busy
        self.tries = 0
        self.released = False

    def try_acquire(self) -> str:
        self.tries += 1
        return "someone-else" if self.tries <= self.busy else self.owner_id

    def release(self) -> None:
        self.released = True


@pytest.fixture
def lease(monkeypatch: pytest.MonkeyPatch):
    def install(busy: int) -> _Lease:
        held = _Lease(busy)
        monkeypatch.setattr(expert_workflow_lock, "get_redis", MagicMock())
        monkeypatch.setattr(
            expert_workflow_lock, "ClusterLock", MagicMock(return_value=held)
        )
        return held

    return install


def test_a_create_waits_for_an_overlapping_one(lease):
    held = lease(busy=2)

    with expert_workflow_lock.workflow_creation_lock("user", "expert"):
        pass

    assert held.tries == 3
    assert held.released


def test_a_create_gives_up_once_the_wait_is_over(lease):
    held = lease(busy=10**9)

    with pytest.raises(ConflictError):
        with expert_workflow_lock.workflow_creation_lock("user", "expert", wait=0):
            pass

    assert held.tries == 1
    assert not held.released


async def test_a_resume_waits_for_the_lease(monkeypatch: pytest.MonkeyPatch):
    answers = iter(["someone-else", "someone-else", "me"])
    held = MagicMock(
        owner_id="me",
        try_acquire=AsyncMock(side_effect=lambda: next(answers)),
        release=AsyncMock(),
        refresh=AsyncMock(return_value=True),
    )
    monkeypatch.setattr(expert_workflow_lock, "get_redis_async", AsyncMock())
    monkeypatch.setattr(
        expert_workflow_lock, "AsyncClusterLock", MagicMock(return_value=held)
    )

    async with expert_workflow_lock.workflow_trigger_lock("user", "expert") as lock:
        assert lock is held

    assert held.try_acquire.await_count == 3
    held.release.assert_awaited_once()


async def test_the_heartbeat_ends_when_a_refresh_drops_the_cancel(
    monkeypatch: pytest.MonkeyPatch,
):
    """The holder's exit cancels the heartbeat and waits for it. A refresh
    that drops that cancel, as redis-py's can on Python 3.11, must not keep
    the heartbeat, and so the lease, going: the exit finishes and releases.
    The holder runs in a task of its own, since the wait swallows a cancel."""
    refresh = DroppedCancel()
    held = MagicMock(
        owner_id="me",
        try_acquire=AsyncMock(return_value="me"),
        release=AsyncMock(),
        refresh=refresh.call,
    )
    monkeypatch.setattr(expert_workflow_lock, "HEARTBEAT_SECONDS", 0.01)
    monkeypatch.setattr(expert_workflow_lock, "get_redis_async", AsyncMock())
    monkeypatch.setattr(
        expert_workflow_lock, "AsyncClusterLock", MagicMock(return_value=held)
    )

    async def hold() -> None:
        async with expert_workflow_lock.workflow_trigger_lock("user", "expert"):
            await refresh.in_flight.wait()

    holder = asyncio.create_task(hold())
    try:
        done, _ = await asyncio.wait([holder], timeout=10)
    finally:
        await cancel_left_running(holder)

    assert holder in done
    assert refresh.dropped
    held.release.assert_awaited_once()


@pytest.fixture
def platform(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    connection = MagicMock()
    connection.execute.return_value.scalars.return_value = ["workflow-1"]
    engine = MagicMock()
    engine.begin.return_value.__enter__.return_value = connection
    monkeypatch.setattr(expert_workflow_lock, "_engine", MagicMock(return_value=engine))
    return connection


def _check(require_unpaused: bool = True, held: bool = True):
    return expert_workflow_lock.active_installation(
        "postgresql://db",
        "platform",
        "expert",
        {"workflow-1"},
        require_unpaused=require_unpaused,
        held=lambda: held,
    )


@pytest.mark.parametrize("require_unpaused", [True, False])
def test_only_a_resume_requires_unpaused_schedules(
    platform: MagicMock, require_unpaused: bool
):
    with _check(require_unpaused):
        pass

    [statement], _ = platform.execute.call_args
    assert ('"schedulesPausedAt" IS NULL' in str(statement)) is require_unpaused
    # Access was decided by get_expert; this only keeps it a private hire.
    assert '"ownerType" =' in str(statement)
    assert "ownerUserId" not in str(statement)


def test_a_write_whose_lease_expired_does_not_go_ahead(platform: MagicMock):
    """Removal may already hold the lease and be about to list schedules."""
    with pytest.raises(ConflictError):
        with _check(held=False):
            pytest.fail("the job write must not run")


def test_checks_share_one_engine(monkeypatch: pytest.MonkeyPatch):
    create = MagicMock()
    monkeypatch.setattr(expert_workflow_lock, "create_engine", create)
    expert_workflow_lock._engine.cache_clear()
    try:
        first = expert_workflow_lock._engine("postgresql://db/one")
        assert expert_workflow_lock._engine("postgresql://db/one") is first
        create.assert_called_once()
    finally:
        expert_workflow_lock._engine.cache_clear()


@pytest.mark.parametrize(
    "stored, held", [("me", True), (b"me", True), ("removal", False), (None, False)]
)
def test_lease_held_reads_the_current_owner(
    monkeypatch: pytest.MonkeyPatch, stored: str | bytes | None, held: bool
):
    redis = MagicMock()
    redis.get.return_value = stored
    monkeypatch.setattr(
        expert_workflow_lock, "get_redis", MagicMock(return_value=redis)
    )
    lock = MagicMock(key="expert:workflow-triggers:user:expert", owner_id="me")

    assert expert_workflow_lock.lease_held(lock) is held
    redis.get.assert_called_once_with(lock.key)
