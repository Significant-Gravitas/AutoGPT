"""Stripe's webhook for a declined renewal of a paid plan in; the renewal
email and PostHog's ``renewal_failed`` event out, the event saying which plan
it was and why the bank declined it."""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import fastapi
import fastapi.testclient
import pytest_mock
from prisma.enums import NotificationType, SubscriptionTier

from backend.data.notifications import NotificationResult
from backend.data.subscription_payment_failure import PaymentFailureOutcome

from .billing.subscriptions.routes import router

app = fastapi.FastAPI()
app.include_router(router)
client = fastapi.testclient.TestClient(app)

ROUTES = "backend.api.features.billing.subscriptions.routes"
LIFECYCLE = "backend.notifications.lifecycle"


def test_a_declined_renewal_tells_posthog_why(
    mocker: pytest_mock.MockFixture,
) -> None:
    finalized_at = 1789196400
    invoice = {
        "id": "in_1",
        "customer": "cus_1",
        "subscription": "sub_1",
        # Bought as PRO; it has since moved to MAX, which the metadata never
        # says.
        "subscription_details": {
            "metadata": {
                "user_id": "user-1",
                "tier": "PRO",
                "billing_cycle": "monthly",
            }
        },
        "billing_reason": "subscription_cycle",
        "amount_due": 32000,
        "currency": "usd",
        "attempt_count": 1,
        "next_payment_attempt": 1789200000,
        "status_transitions": {"finalized_at": finalized_at},
        "payment_intent": "pi_1",
    }
    subscription = {
        "id": "sub_1",
        "customer": "cus_1",
        "status": "past_due",
        "items": {
            "data": [{"price": {"id": "price_max", "recurring": {"interval": "month"}}}]
        },
    }
    declined = {
        "id": "pi_1",
        "status": "requires_payment_method",
        "payment_method": None,
        "last_payment_error": {
            "type": "card_error",
            "code": "card_declined",
            "decline_code": "generic_decline",
            "advice_code": "do_not_try_again",
            "charge": "ch_1",
            "payment_method": {
                "type": "card",
                "card": {"brand": "mastercard", "funding": "credit", "country": "US"},
            },
        },
        "latest_charge": {"id": "ch_1", "outcome": {"type": "issuer_declined"}},
    }
    # No event id, so the webhook skips its Redis dedup claim.
    mocker.patch(
        "stripe.Webhook.construct_event",
        return_value={"type": "invoice.payment_failed", "data": {"object": invoice}},
    )
    mocker.patch(f"{ROUTES}.settings.secrets.stripe_webhook_secret", new="whsec_test")
    mocker.patch(
        f"{ROUTES}.handle_subscription_payment_failure",
        AsyncMock(return_value=PaymentFailureOutcome.NEEDS_ACTION),
    )
    mocker.patch(
        "stripe.PaymentIntent.retrieve_async", AsyncMock(return_value=declined)
    )
    mocker.patch(
        "stripe.Subscription.retrieve_async", AsyncMock(return_value=subscription)
    )
    mocker.patch(
        "backend.notifications.lifecycle_plan.build_price_to_tier_map",
        AsyncMock(return_value={"price_max": SubscriptionTier.MAX}),
    )
    mocker.patch(
        f"{LIFECYCLE}._user_for",
        AsyncMock(
            return_value=SimpleNamespace(
                id="user-1",
                email="sam@example.com",
                name="Sam Carter",
                welcome_email_sent_at=None,
                marketing_opt_out_at=None,
                timezone=None,
            )
        ),
    )
    mocker.patch(f"{LIFECYCLE}.claim_once", AsyncMock(return_value=True))
    email = mocker.patch(
        f"{LIFECYCLE}.queue_notification_async",
        AsyncMock(return_value=NotificationResult(success=True)),
    )
    posthog = MagicMock()
    mocker.patch("backend.util.posthog_client.get_posthog_client", return_value=posthog)

    response = client.post(
        "/credits/stripe_webhook",
        content=b"{}",
        headers={"stripe-signature": "t=1,v1=sig"},
    )

    assert response.status_code == 200
    [notice] = [call.args[0] for call in email.await_args_list]
    assert notice.type is NotificationType.PAYMENT_FAILED
    # The trial's own payment_failed stays a trial event.
    [event] = [
        call.kwargs
        for call in posthog.capture.call_args_list
        if call.kwargs["event"] in ("renewal_failed", "payment_failed")
    ]
    assert (event["event"], event["distinct_id"]) == ("renewal_failed", "user-1")
    assert event["timestamp"] == datetime.fromtimestamp(finalized_at, UTC)
    assert (
        event["properties"].items()
        >= {
            "subscription_tier": "MAX",
            "billing_cycle": "monthly",
            "amount_cents": 32000,
            "currency": "usd",
            "billing_reason": "subscription_cycle",
            "failure_reason": "generic_decline",
            "failure_code": "card_declined",
            "decline_code": "generic_decline",
            "advice_code": "do_not_try_again",
            "outcome_type": "issuer_declined",
            "payment_method_type": "card",
            "card_brand": "mastercard",
            "card_funding": "credit",
            "card_country": "US",
        }.items()
    )
