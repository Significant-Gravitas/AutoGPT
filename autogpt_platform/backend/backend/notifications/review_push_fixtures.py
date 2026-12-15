"""The person's phone, stubbed, for tests of when a waiting approval rings it.
The review alert's push runs as in production up to the send; each claim
succeeds once, in memory rather than in Redis. The alert's reads of the
waiting queue can be answered here too, as Postgres would order them."""

import asyncio
from contextlib import asynccontextmanager
from operator import attrgetter
from unittest.mock import AsyncMock, MagicMock

from pytest_mock import MockerFixture

from backend.notifications import review_alerts
from backend.notifications.push import triggers


def stub_phone(mocker: MockerFixture) -> AsyncMock:
    """The send to the person's phones, which the test reads."""
    claimed: set[str] = set()

    async def claim_once(key: str, ttl_seconds: int) -> bool:
        if key in claimed:
            return False
        claimed.add(key)
        return True

    mocker.patch.object(triggers, "claim_once", side_effect=claim_once)
    return mocker.patch.object(triggers, "send_to_user", AsyncMock())


async def pushes_settled() -> None:
    """Wait for the pushes the review alerts started in the background."""
    await asyncio.gather(*list(review_alerts._push_tasks))


def first_by(rows: list, order):
    """The row Postgres returns first for a Prisma `order`."""
    for key in reversed(order if isinstance(order, list) else [order]):
        ((field, direction),) = key.items()
        rows = sorted(rows, key=attrgetter(field), reverse=direction == "desc")
    return rows[0] if rows else None


@asynccontextmanager
async def read_transaction():
    """The sync's read transaction; each test's doubles answer its reads."""
    yield MagicMock(spec_set=["execute_raw"], execute_raw=AsyncMock())
