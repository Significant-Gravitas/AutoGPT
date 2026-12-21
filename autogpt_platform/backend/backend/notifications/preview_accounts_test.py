"""Preview, seed and load-test accounts never reach MailerLite: their fake
addresses only fill the account up to its plan's limit."""

from unittest.mock import AsyncMock

import pytest

from backend.data.notifications import (
    AudienceAction,
    NotificationResult,
    SubscriberField,
)
from backend.notifications import subscriber_fields


@pytest.mark.parametrize(
    "email",
    [
        "loadtest-ab12-3@previews.agpt.co",
        "Seed@PREVIEWS.AGPT.CO",
        " qa@previews.agpt.co ",
    ],
)
def test_a_preview_account_never_becomes_a_subscriber(email):
    event = subscriber_fields.audience_event(
        AudienceAction.CHECKOUT_OPENED, email, "u1"
    )

    assert event is None


@pytest.mark.parametrize(
    "email",
    ["sam@notpreviews.agpt.co", "sam@sub.previews.agpt.co", "sam@previews.agpt.com"],
)
def test_an_address_that_only_looks_like_a_preview_one_still_gets_an_event(email):
    event = subscriber_fields.audience_event(
        AudienceAction.CHECKOUT_OPENED, email, "u1"
    )

    assert event is not None


@pytest.mark.asyncio
async def test_nothing_is_queued_for_a_preview_account(monkeypatch):
    queued = AsyncMock(return_value=NotificationResult(success=True))
    monkeypatch.setattr(subscriber_fields, "queue_audience_change", queued)

    await subscriber_fields.queue_fields(
        "u1",
        "loadtest-ab12-3@previews.agpt.co",
        {SubscriberField.STATUS: "subscribed"},
    )
    await subscriber_fields.queue_fields(
        "u2", "sam@example.com", {SubscriberField.STATUS: "subscribed"}
    )

    queued.assert_awaited_once()
    assert queued.await_args.args[0].email == "sam@example.com"
