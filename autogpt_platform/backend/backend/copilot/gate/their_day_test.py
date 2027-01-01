"""The day that a judge is told with an outward call."""

import asyncio
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest

from backend.copilot.gate.policy import Effect
from backend.copilot.gate.subject import Subject
from backend.copilot.gate.their_day import day_for
from backend.copilot.gate.told import Told

_DAY = "backend.copilot.gate.their_day"
_SENDS = Subject(
    key="block:1", name="Send Email", effect=Effect.EXTERNAL, told=Told(kind="block")
)
_UTC_ALONE = (
    "Today is Wednesday, 30 December 2026, in UTC. Where the user is, it can be the day "
    "before or after."
)


async def _day(user, subject: Subject | None = _SENDS) -> tuple[str, AsyncMock]:
    """At 03:10 in UTC, when it is still the evening before in America."""
    clock = Mock(wraps=datetime)
    now = datetime(2026, 12, 30, 3, 10, tzinfo=UTC)
    clock.now.side_effect = now.astimezone
    read = AsyncMock(side_effect=user)
    db = SimpleNamespace(get_user_by_id=read)
    with patch(f"{_DAY}.datetime", clock), patch(f"{_DAY}.user_db", lambda: db):
        return await day_for("user-1", subject), read


def _living_in(zone: str | None):
    return [SimpleNamespace(timezone=zone)]


@pytest.mark.parametrize(
    "zone, day",
    [
        ("America/Chicago", "Today is Tuesday, 29 December 2026, where the user is."),
        ("Asia/Tokyo", "Today is Wednesday, 30 December 2026, where the user is."),
        # Never set, and no zone at all.
        ("not-set", _UTC_ALONE),
        (None, _UTC_ALONE),
    ],
)
async def test_it_is_the_day_where_the_person_is(zone, day):
    said, read = await _day(_living_in(zone))

    assert said == day
    read.assert_awaited_once_with("user-1")


async def test_a_zone_that_cannot_be_read_leaves_the_day_in_utc():
    assert (await _day(ConnectionError("down")))[0] == _UTC_ALONE


async def test_the_call_does_not_wait_long_for_it():
    async def never(_: str) -> None:
        await asyncio.Event().wait()

    with patch(f"{_DAY}._WAIT_S", 0.01):
        assert (await _day(never))[0] == _UTC_ALONE


@pytest.mark.parametrize("subject", [None, _SENDS.model_copy(update={"told": None})])
async def test_no_other_call_is_told_the_day_nor_waits_for_it(subject):
    said, read = await _day(_living_in("Asia/Tokyo"), subject)

    assert said == ""
    read.assert_not_awaited()
