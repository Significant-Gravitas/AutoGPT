"""Raising an alert condition, against the real Postgres."""

import asyncio
import contextlib
from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from prisma.actions import AlertConditionActions
from prisma.enums import AlertCause, AlertConditionStatus
from prisma.models import AlertCondition

from backend.data import alerts
from backend.data.expert_task_fixtures import task_user

pytestmark = pytest.mark.asyncio(loop_scope="session")

CAUSE_KEY = "awaiting_review:chat:two-cards"


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


async def test_two_raises_of_a_new_condition_at_once_keep_one_row(user_id, mocker):
    """Two approval cards parked in one parallel tool batch both sync the
    chat's alert at the same moment. Each holds its first read open for the
    other's, as two gate parks at once would; the raise lets only one read
    and create at a time, so the second updates the row the first made, with
    no error."""
    _first_reads_wait_for_each_other(mocker)

    first, second = await asyncio.wait_for(
        asyncio.gather(_raise(user_id, count=1), _raise(user_id, count=2)),
        timeout=10,
    )

    rows = await AlertCondition.prisma().find_many(
        where={"userId": user_id, "causeKey": CAUSE_KEY}
    )
    assert [row.id for row in rows] == [first.id] == [second.id]
    assert rows[0].status == AlertConditionStatus.PENDING
    assert rows[0].data in ({"count": 1}, {"count": 2})


async def _raise(user_id: str, count: int) -> alerts.AlertConditionDTO:
    return await alerts.raise_alert_condition(
        user_id=user_id,
        cause=AlertCause.AWAITING_REVIEW,
        cause_key=CAUSE_KEY,
        data={"count": count},
    )


def _first_reads_wait_for_each_other(mocker) -> None:
    """Hold each of the first two reads of the row, for a second at most,
    until both have run; any later read goes straight through. Without the
    raise's lock both read no row and both create it; with it the second read
    waits for the first raise to finish, so the first goes on alone."""
    real_find_unique = AlertConditionActions.find_unique
    reads: list[int] = []
    both_read = asyncio.Event()

    async def find_unique(self, *args, **kwargs):
        found = await real_find_unique(self, *args, **kwargs)
        reads.append(1)
        if len(reads) >= 2:
            both_read.set()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(both_read.wait(), timeout=1)
        return found

    mocker.patch.object(AlertConditionActions, "find_unique", find_unique)
