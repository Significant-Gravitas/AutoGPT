"""The person's phone, stubbed, for tests of when a waiting approval rings it.
The review alert's push runs as in production up to the send; each claim
succeeds once, in memory rather than in Redis."""

import asyncio
from unittest.mock import AsyncMock

from pytest_mock import MockerFixture

from backend.notifications import review_alerts
from backend.notifications.push import delivery, triggers


def stub_phone(mocker: MockerFixture) -> AsyncMock:
    """The send to the person's phones, which the test reads."""
    claimed: set[str] = set()

    async def claim_once(key: str, ttl_seconds: int) -> bool:
        if key in claimed:
            return False
        claimed.add(key)
        return True

    mocker.patch.object(triggers, "claim_once", side_effect=claim_once)
    # The person is away from the web app, so the push goes out at once.
    mocker.patch.object(delivery, "is_active_on_web", AsyncMock(return_value=False))
    return mocker.patch.object(delivery, "send_to_user", AsyncMock())


async def pushes_settled() -> None:
    """Wait for the pushes the review alerts started in the background."""
    await asyncio.gather(*list(review_alerts._push_tasks))
