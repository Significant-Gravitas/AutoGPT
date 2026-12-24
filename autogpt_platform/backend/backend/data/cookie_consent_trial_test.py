"""The trial events PostHog forwards to Meta Ads (`trial_started`,
`trial_converted`) carry the account's Cookiebot marketing answer as the
database holds it when the event is sent, so a `$set` PostHog lost or
processed late can't leave one forwarded under a stale answer.

The notification service has no Prisma of its own, so the answer is read as
it reads it: from the real database, through the database manager the test
stack runs. Stripe, the trial row and the notice queue are stood in for, as
in notifications/trial_test.py.
"""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from prisma.models import User

from backend.data import db
from backend.data.notifications import NotificationResult
from backend.data.subscription_trial import TrialState
from backend.data.subscription_trial_config import AcceptedTrialOffer
from backend.notifications import trial as notices
from backend.util.test import SpinTestServer


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("kind", ["started", "converted"])
@pytest.mark.parametrize("stored", [True, False, None])
async def test_a_trial_event_sent_to_meta_carries_the_stored_marketing_answer(
    server: SpinTestServer,
    monkeypatch: pytest.MonkeyPatch,
    kind: notices.TrialNoticeKind,
    stored: bool | None,
):
    user_id = str(uuid4())
    await User.prisma().create(
        data={
            "id": user_id,
            "email": f"trial-consent-{user_id}@example.com",
            "cookieMarketingConsent": stored,
            "cookieMarketingConsentAt": (
                datetime.now(UTC) - timedelta(days=1) if stored is not None else None
            ),
        }
    )
    try:
        trial = _trial(user_id, converted=kind == "converted")
        with monkeypatch.context() as as_the_notification_service:
            as_the_notification_service.setattr(db, "is_connected", lambda: False)
            sent = await _notify(trial, kind)
    finally:
        await User.prisma().delete(where={"id": user_id})

    event, distinct_id, properties = sent
    assert (event.value, distinct_id) == (f"trial_{kind}", user_id)
    if stored is None:
        assert "$set" not in properties
    else:
        assert properties["$set"] == {"marketing_consent": stored}


async def _notify(trial: TrialState, kind: notices.TrialNoticeKind):
    subscription = {
        "id": trial.subscription_id,
        "customer": trial.customer_id,
        "status": "active" if kind == "converted" else "trialing",
        "trial_end": int((datetime.now(UTC) + timedelta(days=6)).timestamp()),
        "metadata": {
            "trial_enrollment_id": trial.id,
            "user_id": trial.user_id,
            "trial_checkout_attempt": str(trial.checkout_attempt),
        },
    }
    person = SimpleNamespace(
        id=trial.user_id,
        name="sam",
        email=f"trial-consent-{trial.user_id}@example.com",
        marketing_opt_out_at=None,
        timezone="UTC",
    )
    with (
        patch.object(notices, "stripe_call", AsyncMock(return_value=subscription)),
        patch.object(
            notices,
            "credit_db",
            return_value=MagicMock(
                get_subscription_trial=AsyncMock(return_value=trial)
            ),
        ),
        patch.object(
            notices,
            "user_db",
            return_value=MagicMock(get_user_by_id=AsyncMock(return_value=person)),
        ),
        patch.object(notices, "claim_once", AsyncMock(return_value=True)),
        patch.object(notices, "release_claim", AsyncMock()),
        patch.object(
            notices,
            "queue_notification_async",
            AsyncMock(return_value=NotificationResult(success=True)),
        ),
        patch.object(notices, "queue_trial_audience_change", AsyncMock()),
        patch.object(notices, "join_paying_audience", AsyncMock()),
        patch.object(notices, "_track_billing_event") as track,
    ):
        assert await notices.notify_trial(subscription, kind)
    track.assert_called_once()
    return track.call_args.args


def _trial(user_id: str, *, converted: bool) -> TrialState:
    now = datetime.now(UTC)
    return TrialState(
        id=f"trial-{user_id}",
        user_id=user_id,
        customer_id=f"cus_{user_id}",
        offer=AcceptedTrialOffer(
            version="offer-v1",
            new_users_from=now - timedelta(days=1),
            duration_days=7,
            tier="PRO",
            billing_cycle="monthly",
            daily_cost_limit=250_000,
            weekly_cost_limit=1_000_000,
            total_cost_limit=1_000_000,
            onboarding_credit_amount=300,
            price_id="price_pro",
            unit_amount=2000,
            currency="usd",
        ),
        checkout_session_id=f"cs_{user_id}",
        subscription_id=f"sub_{user_id}",
        checkout_attempt=0,
        success_url="https://example.com",
        cancel_url="https://example.com",
        checkout_metadata={},
        status="active" if converted else "trialing",
        card_verified_at=now,
        started_at=now - timedelta(days=1),
        ends_at=now + timedelta(days=6),
        consumed_at=now,
        converted_at=now if converted else None,
        conversion_invoice_id=f"in_{user_id}" if converted else None,
        cancel_at_period_end=False,
        cost_microdollars=0,
    )
