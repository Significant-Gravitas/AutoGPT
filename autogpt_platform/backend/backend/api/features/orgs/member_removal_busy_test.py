"""A removal that fails, or is cancelled, gives the membership back
(`member_removal._give_back`). One whose undo stays busy for its whole limit
leaves the membership suspended: that is logged as an error, naming the
organization and the member, since nothing else records it, and the person
removing them is told to contact support, since asking again can't finish a
removal from a suspended membership."""

import asyncio
import logging
from collections.abc import Iterator
from datetime import timedelta
from unittest.mock import AsyncMock

import pytest

from backend.api.features.orgs import member_removal
from backend.util.exceptions import (
    REMOVAL_UNFINISHED_MESSAGE,
    OrganizationBusyError,
    RemovalUnfinishedError,
)


@pytest.fixture
def errors() -> Iterator[list[logging.LogRecord]]:
    """The errors the removal logs. The handler sits on the module's own
    logger: under the app's logging config, caplog's root handler sees
    nothing."""
    records: list[logging.LogRecord] = []

    class _Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            records.append(record)

    target = logging.getLogger(member_removal.__name__)
    handler = _Collect(level=logging.ERROR)
    target.addHandler(handler)
    try:
        yield records
    finally:
        target.removeHandler(handler)


@pytest.fixture(autouse=True)
def _started(monkeypatch: pytest.MonkeyPatch) -> None:
    """Starting the removal succeeds."""
    monkeypatch.setattr(member_removal.org_db, "start_org_member_removal", AsyncMock())
    monkeypatch.setattr(
        member_removal.team_db,
        "start_team_member_removal",
        AsyncMock(return_value="org-1"),
    )


def _restores(monkeypatch: pytest.MonkeyPatch, restore: AsyncMock) -> None:
    for step in (
        (member_removal.org_db, "restore_org_member"),
        (member_removal.team_db, "restore_team_member"),
    ):
        monkeypatch.setattr(*step, restore)


def _remove(removal: str):
    if removal == "organization":
        return member_removal.remove_org_member("org-1", "user-1", "admin-1")
    return member_removal.remove_team_member(
        "team-1", "user-1", org_id="org-1", requesting_user_id="admin-1"
    )


@pytest.fixture
def a_removal_that_fails_and_stays_busy(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clearing the member's part fails, and giving the membership back is
    refused busy on every try; no time to try again."""
    monkeypatch.setattr(member_removal, "FINISHING_BUSY_LIMIT", timedelta(0))
    monkeypatch.setattr(
        member_removal,
        "_clear_their_part",
        AsyncMock(side_effect=RuntimeError("clearing failed")),
    )
    _restores(monkeypatch, AsyncMock(side_effect=OrganizationBusyError()))


@pytest.mark.asyncio
@pytest.mark.usefixtures("a_removal_that_fails_and_stays_busy")
@pytest.mark.parametrize("removal", ["organization", "team"])
async def test_an_undo_that_stays_busy_is_logged_and_sends_them_to_support(
    removal: str, errors: list[logging.LogRecord]
):
    with pytest.raises(RemovalUnfinishedError) as raised:
        await _remove(removal)

    logged = [record.getMessage() for record in errors]
    assert len(logged) == 1
    assert all(part in logged[0] for part in ("org-1", "user-1", "left suspended"))
    assert ("team-1" in logged[0]) == (removal == "team")
    assert str(raised.value) == REMOVAL_UNFINISHED_MESSAGE
    assert isinstance(raised.value.__cause__, OrganizationBusyError)


class _Clearing:
    """Stands in for clearing the member's part: it waits until the removal
    is cancelled, having said it started."""

    def __init__(self) -> None:
        self.started = asyncio.Event()

    async def __call__(self, *_args: object, **_kwargs: object) -> None:
        self.started.set()
        await asyncio.Event().wait()


async def _cancelled_while_clearing(removal: str, clearing: _Clearing):
    """The removal, started and then cancelled while it clears the member's
    part: its task, cancelled once."""
    removing = asyncio.create_task(_remove(removal))
    await clearing.started.wait()
    removing.cancel()
    return removing


@pytest.mark.asyncio
@pytest.mark.parametrize("removal", ["organization", "team"])
async def test_a_cancelled_removal_still_gives_the_membership_back(
    removal: str, monkeypatch: pytest.MonkeyPatch, errors: list[logging.LogRecord]
):
    clearing = _Clearing()
    monkeypatch.setattr(member_removal, "_clear_their_part", clearing)
    restore = AsyncMock()
    _restores(monkeypatch, restore)

    removing = await _cancelled_while_clearing(removal, clearing)
    with pytest.raises(asyncio.CancelledError):
        await removing

    assert (restore.await_count, errors) == (1, [])


@pytest.mark.asyncio
async def test_a_removal_cancelled_again_while_giving_back_waits_for_it(
    monkeypatch: pytest.MonkeyPatch,
):
    """Cancelled a second time while it gives the membership back, the
    removal lets that finish first, then is cancelled."""
    clearing = _Clearing()
    monkeypatch.setattr(member_removal, "_clear_their_part", clearing)
    giving_back, finish = asyncio.Event(), asyncio.Event()
    given_back: list[str] = []

    async def restore(*_args: object) -> None:
        giving_back.set()
        await finish.wait()
        given_back.append("given back")

    _restores(monkeypatch, AsyncMock(side_effect=restore))

    removing = await _cancelled_while_clearing("organization", clearing)
    await giving_back.wait()
    removing.cancel()
    await asyncio.sleep(0)
    ended_before_it_was_given_back = removing.done()
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await removing

    assert (ended_before_it_was_given_back, given_back) == (False, ["given back"])


@pytest.mark.asyncio
async def test_an_undo_that_fails_after_a_second_cancel_is_reported_once(
    monkeypatch: pytest.MonkeyPatch, errors: list[logging.LogRecord]
):
    """Cancelled again while giving the membership back, and the undo then
    fails: the failure is logged once, as the membership left suspended, and
    read from the undo's task, so asyncio doesn't report it again, as a task
    exception never retrieved, once the task is collected."""
    clearing = _Clearing()
    monkeypatch.setattr(member_removal, "_clear_their_part", clearing)
    giving_back, finish = asyncio.Event(), asyncio.Event()
    undo: list[asyncio.Task[object]] = []

    async def restore(*_args: object) -> None:
        task = asyncio.current_task()
        assert task is not None
        undo.append(task)
        giving_back.set()
        await finish.wait()
        raise RuntimeError("undo failed")

    _restores(monkeypatch, AsyncMock(side_effect=restore))

    removing = await _cancelled_while_clearing("organization", clearing)
    await giving_back.wait()
    removing.cancel()
    await asyncio.sleep(0)
    finish.set()
    with pytest.raises(asyncio.CancelledError):
        await removing

    [task] = undo
    # What asyncio reports once the task is collected, unless something read
    # its exception (`Future.exception`): checked here, since the task lives
    # on with the removal's traceback past any collection the test can force.
    # `_log_traceback` is CPython's private flag on `asyncio.Future`; if a
    # Python renames it, this line fails with an AttributeError, not a wrong
    # value.
    assert (task.done(), task._log_traceback) == (True, False)
    assert ["left suspended" in record.getMessage() for record in errors] == [True]


@pytest.mark.asyncio
async def test_a_cancelled_removal_whose_undo_stays_busy_is_still_cancelled(
    monkeypatch: pytest.MonkeyPatch, errors: list[logging.LogRecord]
):
    """The membership is left suspended, and logged so; the removal ends
    cancelled, as it was, not with an error of its undo's."""
    monkeypatch.setattr(member_removal, "FINISHING_BUSY_LIMIT", timedelta(0))
    clearing = _Clearing()
    monkeypatch.setattr(member_removal, "_clear_their_part", clearing)
    _restores(monkeypatch, AsyncMock(side_effect=OrganizationBusyError()))

    removing = await _cancelled_while_clearing("organization", clearing)
    with pytest.raises(asyncio.CancelledError):
        await removing

    assert ["left suspended" in record.getMessage() for record in errors] == [True]
