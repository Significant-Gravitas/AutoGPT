"""A chat platform link's guard (`PlatformLinkOwnerGuard`): work done through
the link for its owner goes on while the link is still theirs, checked once a
second, holding nothing. A check that answers no stops the work at once.
Checks that get no answer are ridden out for
`ACCESS_CONFIRMATION_WINDOW_SECONDS`: nine of them and the work goes on, and
at the tenth second it stops.

Each test runs on a clock that moves only while the loop waits
(`run_on_a_controlled_clock`), with the guard's own clock on it, so the
real interval and grace are what is tested, with no real waiting."""

import asyncio

import pytest

from backend.data import db_accessors
from backend.data.db_accessors import (
    LiveResourceAccessUnconfirmed,
    PlatformLinkLost,
    PlatformLinkOwnerGuard,
)
from backend.util.testing import run_on_a_controlled_clock


async def _stopped_work(stopped: asyncio.Event) -> None:
    """Work that would run an hour, and notes when it is stopped."""
    try:
        await asyncio.sleep(3600)
    except asyncio.CancelledError:
        stopped.set()
        raise


def test_nine_unanswered_checks_go_on_and_the_tenth_second_stops_the_work(
    monkeypatch: pytest.MonkeyPatch,
):
    """The platform-linking service is out of reach, so no check answers:
    the work goes on through the checks at seconds one to nine, and the one
    at the tenth stops it."""

    async def scenario() -> tuple[list[float], bool, float]:
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(db_accessors, "monotonic", loop.time)
        started = loop.time()
        checked: list[float] = []
        stopped = asyncio.Event()

        async def unanswered() -> bool:
            checked.append(loop.time() - started)
            raise ConnectionError("the platform-linking service is out of reach")

        guard = PlatformLinkOwnerGuard(unanswered, "DISCORD:server-1")
        with pytest.raises(LiveResourceAccessUnconfirmed):
            await guard.run(_stopped_work(stopped), validated=True)
        return checked, stopped.is_set(), loop.time() - started

    checked, stopped, elapsed = run_on_a_controlled_clock(scenario())

    assert [round(at, 6) for at in checked] == [float(s) for s in range(1, 11)]
    assert stopped
    assert round(elapsed, 6) == 10.0


def test_a_check_answering_no_stops_the_work_at_once(
    monkeypatch: pytest.MonkeyPatch,
):
    """Two checks find the link still its owner's; the third finds it gone
    and stops the work then, with no grace."""

    async def scenario() -> tuple[bool, float]:
        loop = asyncio.get_running_loop()
        monkeypatch.setattr(db_accessors, "monotonic", loop.time)
        started = loop.time()
        answers = iter([True, True, False])
        stopped = asyncio.Event()

        async def owner() -> bool:
            return next(answers)

        guard = PlatformLinkOwnerGuard(owner, "DISCORD:server-1")
        with pytest.raises(PlatformLinkLost):
            await guard.run(_stopped_work(stopped), validated=True)
        return stopped.is_set(), loop.time() - started

    stopped, elapsed = run_on_a_controlled_clock(scenario())

    assert stopped
    assert round(elapsed, 6) == 3.0
