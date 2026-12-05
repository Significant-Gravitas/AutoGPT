"""Raising an alert condition, against the real Postgres."""

import asyncio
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
    chat's alert at the same moment: both read no row and both create it. The
    one that loses the race updates the row the other made, with no error."""
    _both_read_before_either_writes(mocker)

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


def _both_read_before_either_writes(mocker) -> None:
    """Hold the first two reads of the row until both have run, as two gate
    parks at once do; any later read goes straight through."""
    real_find_unique = AlertConditionActions.find_unique
    reads: list[int] = []
    both_read = asyncio.Event()

    async def find_unique(self, *args, **kwargs):
        found = await real_find_unique(self, *args, **kwargs)
        reads.append(1)
        if len(reads) >= 2:
            both_read.set()
        await both_read.wait()
        return found

    mocker.patch.object(AlertConditionActions, "find_unique", find_unique)
