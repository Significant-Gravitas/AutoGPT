"""The per-expert lease waits for a short holder, and only a resume requires
the expert's schedules not to be paused."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.data import expert_workflow_lock
from backend.util.exceptions import ConflictError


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


@pytest.mark.parametrize("require_unpaused", [True, False])
def test_only_a_resume_requires_unpaused_schedules(
    monkeypatch: pytest.MonkeyPatch, require_unpaused: bool
):
    connection = MagicMock()
    connection.execute.return_value.scalars.return_value = ["workflow-1"]
    engine = MagicMock()
    engine.begin.return_value.__enter__.return_value = connection
    monkeypatch.setattr(
        expert_workflow_lock, "create_engine", MagicMock(return_value=engine)
    )

    with expert_workflow_lock.active_installation(
        "postgresql://db",
        "platform",
        "user",
        "expert",
        {"workflow-1"},
        require_unpaused=require_unpaused,
    ):
        pass

    [statement], _ = connection.execute.call_args
    assert ('"schedulesPausedAt" IS NULL' in str(statement)) is require_unpaused
