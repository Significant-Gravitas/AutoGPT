"""The per-expert lease waits for a short holder, and only a resume requires
the expert's schedules not to be paused."""

import asyncio
import re
from enum import Enum
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest
from prisma.enums import ResourceVisibility
from sqlalchemy.exc import OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError
from sqlalchemy.sql.util import find_tables

from backend.data import expert_access, expert_workflow_lock
from backend.util.exceptions import ConflictError
from backend.util.testing import DroppedCancel, cancel_left_running


class _Lease:
    """A lease someone else holds for the first *busy* tries."""

    def __init__(self, busy: int, holder: str = "someone-else"):
        self.owner_id = "me"
        self.busy = busy
        self.holder = holder
        self.tries = 0
        self.released = False

    def try_acquire(self) -> str:
        self.tries += 1
        return self.holder if self.tries <= self.busy else self.owner_id

    def release(self) -> None:
        self.released = True


@pytest.fixture
def lease(monkeypatch: pytest.MonkeyPatch):
    def install(busy: int, holder: str = "someone-else") -> _Lease:
        held = _Lease(busy, holder)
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


class _Clock:
    """A monotonic clock that only moves when the code under test sleeps."""

    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    fake = _Clock()
    monkeypatch.setattr(expert_workflow_lock, "monotonic", fake.monotonic)
    monkeypatch.setattr(expert_workflow_lock, "sleep", fake.sleep)
    return fake


def test_a_create_waits_only_its_own_short_wait_on_a_scheduler_thread(lease, clock):
    """A create holds one of the Scheduler's shared threads while it waits,
    so it gives up well before a resume would, with a retryable conflict."""
    held = lease(busy=10**9)
    assert expert_workflow_lock.CREATE_LEASE_WAIT_SECONDS <= 3
    assert (
        expert_workflow_lock.CREATE_LEASE_WAIT_SECONDS
        < expert_workflow_lock.LEASE_WAIT_SECONDS
    )

    with pytest.raises(ConflictError, match="Please retry"):
        with expert_workflow_lock.workflow_creation_lock("user", "expert"):
            pytest.fail("the create must not go ahead")

    assert clock.now == pytest.approx(expert_workflow_lock.CREATE_LEASE_WAIT_SECONDS)
    assert held.tries > 1
    assert not held.released


def test_a_create_still_gets_a_lease_freed_within_its_wait(lease, clock):
    held = lease(busy=4)

    with expert_workflow_lock.workflow_creation_lock("user", "expert"):
        pass

    assert clock.now < expert_workflow_lock.CREATE_LEASE_WAIT_SECONDS
    assert held.released


def test_a_create_gives_up_at_once_while_a_removal_holds_the_lease(lease):
    """A removal can hold the lease for minutes, and a create waits on a
    Scheduler thread, so it does not wait for one."""
    held = lease(busy=10**9, holder="removal:4f1c")

    with pytest.raises(ConflictError):
        with expert_workflow_lock.workflow_creation_lock("user", "expert"):
            pytest.fail("the create must not go ahead")

    assert held.tries == 1
    assert not held.released


@pytest.mark.parametrize("removal", [True, False])
async def test_only_a_removal_marks_its_lease(
    monkeypatch: pytest.MonkeyPatch, removal: bool
):
    held = MagicMock(
        owner_id="me",
        try_acquire=AsyncMock(return_value="me"),
        release=AsyncMock(),
        refresh=AsyncMock(return_value=True),
    )
    make_lock = MagicMock(return_value=held)
    monkeypatch.setattr(expert_workflow_lock, "get_redis_async", AsyncMock())
    monkeypatch.setattr(expert_workflow_lock, "AsyncClusterLock", make_lock)

    async with expert_workflow_lock.workflow_trigger_lock(
        "user", "expert", removal=removal
    ):
        pass

    owner_id = make_lock.call_args.kwargs["owner_id"]
    assert owner_id.startswith("removal:") is removal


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
        # Never SQLAlchemy's 30 s default on a Scheduler thread.
        assert (
            create.call_args.kwargs["pool_timeout"]
            == expert_workflow_lock.POOL_TIMEOUT_SECONDS
        )
    finally:
        expert_workflow_lock._engine.cache_clear()


def _lock_timeout() -> OperationalError:
    orig = Exception("canceling statement due to lock timeout")
    orig.pgcode = "55P03"  # type: ignore[attr-defined]
    return OperationalError("SELECT ...", {}, orig)


@pytest.mark.parametrize("where", ["connect", "lock"])
def test_a_check_that_cannot_get_its_connection_or_lock_is_a_conflict(
    monkeypatch: pytest.MonkeyPatch, where: str
):
    """Every connection of the small pool may be taken by checks waiting on
    the jobstore lock, or a row lock held past lock_timeout. Either way the
    create or resume is told to retry, not failed after a long wait."""
    engine = MagicMock()
    if where == "connect":
        engine.begin.return_value.__enter__.side_effect = PoolTimeoutError(
            "QueuePool limit of size 2 overflow 3 reached"
        )
    else:
        connection = engine.begin.return_value.__enter__.return_value
        connection.execute.side_effect = _lock_timeout()
    monkeypatch.setattr(expert_workflow_lock, "_engine", MagicMock(return_value=engine))

    with pytest.raises(ConflictError):
        with _check():
            pytest.fail("the job write must not run")


def test_another_database_error_is_not_turned_into_a_conflict(platform: MagicMock):
    platform.execute.side_effect = OperationalError(
        "SELECT ...", {}, Exception("server closed the connection")
    )

    with pytest.raises(OperationalError):
        with _check():
            pytest.fail("the job write must not run")


def test_a_pool_timeout_in_the_job_write_is_not_reported_as_a_conflict(
    platform: MagicMock,
):
    """Only the check's own connection and lock are mapped; the job write's
    errors are its own."""
    with pytest.raises(PoolTimeoutError):
        with _check():
            raise PoolTimeoutError("jobstore pool")


def _prisma_blocks(kind: str) -> dict[str, str]:
    schema = (Path(__file__).parents[2] / "schema.prisma").read_text()
    return dict(re.findall(rf"^{kind} (\w+) \{{(.*?)^\}}", schema, re.S | re.M))


def test_the_installation_check_names_tables_and_columns_schema_prisma_has(
    platform: MagicMock,
):
    """The check is written in SQLAlchemy Core against the platform tables by
    name, not through Prisma, so a rename in ``schema.prisma`` fails here
    instead of at run time in the Scheduler."""
    with _check():
        pass
    [statement], _ = platform.execute.call_args

    models = _prisma_blocks("model")
    tables = find_tables(statement)
    assert {t.name for t in tables} == {"Expert", "ExpertWorkflow"}
    for used in tables:
        body = models.get(used.name)
        assert body is not None, f"{used.name} is not a model in schema.prisma"
        assert "@@map" not in body, f"{used.name} is mapped to another table"
        fields = {
            m.group(1): m.group(0) for m in re.finditer(r"^\s{2}(\w+)\s.*$", body, re.M)
        }
        for name in used.c.keys():
            assert name in fields, f"{used.name}.{name} is not in schema.prisma"
            assert "@map(" not in fields[name], f"{used.name}.{name} is mapped"
    enums = _prisma_blocks("enum")
    assert re.search(r"^\s+USER\b", enums["OwnerType"], re.M)
    assert re.search(r"^\s+PRIVATE\b", enums["ResourceVisibility"], re.M)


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


def test_the_installation_check_keeps_the_owner_access_private_hire_rule(
    platform: MagicMock,
):
    """The check runs outside Prisma, so it must keep exactly the private-hire
    part of ``owner_access_where``: a change there changes it here too, rather
    than turning every resume and create into a 409."""
    with _check():
        pass
    [statement], _ = platform.execute.call_args
    # Unquoted: SQLAlchemy quotes only the mixed-case names.
    sql = str(statement.compile(compile_kwargs={"literal_binds": True})).replace(
        '"', ""
    )

    owner_access = expert_access.owner_access_where("user-1")
    shared = {k: v for k, v in owner_access.items() if k != "ownerUserId"}
    assert shared == expert_access.private_hire_fields()
    for name, value in shared.items():
        value = value.value if isinstance(value, Enum) else value
        expected = (
            f"Expert.{name} IS {str(value).lower()}"
            if isinstance(value, bool)
            else f"Expert.{name} = '{value}'"
        )
        assert expected in sql, f"{expected} missing from {sql}"


def test_the_installation_check_follows_a_changed_private_hire_rule(
    platform: MagicMock, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        expert_workflow_lock,
        "private_hire_fields",
        lambda: {"visibility": ResourceVisibility.TEAM, "isTemplate": True},
    )
    with _check():
        pass
    [statement], _ = platform.execute.call_args
    # Unquoted: SQLAlchemy quotes only the mixed-case names.
    sql = str(statement.compile(compile_kwargs={"literal_binds": True})).replace(
        '"', ""
    )

    assert "Expert.visibility = 'TEAM'" in sql
    assert "Expert.isTemplate IS true" in sql
    assert "ownerType" not in sql


def test_a_private_hire_rule_the_check_cannot_follow_is_refused(
    platform: MagicMock, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(
        expert_workflow_lock,
        "private_hire_fields",
        lambda: {"Team": {"is": {"archivedAt": None}}},
    )

    with pytest.raises(TypeError, match="Team"):
        with _check():
            pytest.fail("the job write must not run")
    platform.execute.assert_not_called()


async def test_a_selected_resume_gives_up_at_once_while_a_removal_holds_the_lease(
    monkeypatch: pytest.MonkeyPatch,
):
    held = MagicMock(
        owner_id="me",
        try_acquire=AsyncMock(return_value="removal:4f1c"),
        release=AsyncMock(),
        refresh=AsyncMock(return_value=True),
    )
    monkeypatch.setattr(expert_workflow_lock, "get_redis_async", AsyncMock())
    monkeypatch.setattr(
        expert_workflow_lock, "AsyncClusterLock", MagicMock(return_value=held)
    )

    with pytest.raises(ConflictError, match="Please retry"):
        async with expert_workflow_lock.workflow_trigger_lock(
            "user", "expert", 60, yield_to_removal=True
        ):
            pytest.fail("the resume must not go ahead")

    assert held.try_acquire.await_count == 1
    held.release.assert_not_awaited()


async def test_a_lease_that_yields_still_waits_for_a_create_or_resume(
    monkeypatch: pytest.MonkeyPatch,
):
    answers = iter(["someone-else", "me"])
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

    async with expert_workflow_lock.workflow_trigger_lock(
        "user", "expert", 5, yield_to_removal=True
    ):
        pass

    assert held.try_acquire.await_count == 2
    held.release.assert_awaited_once()
