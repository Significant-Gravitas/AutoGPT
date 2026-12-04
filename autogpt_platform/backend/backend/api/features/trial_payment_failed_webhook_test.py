"""Stripe's webhook for a declined trial conversion charge in, PostHog's
``payment_failed`` event out, saying why the bank declined it."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import fastapi
import fastapi.testclient
import pytest_mock

from backend.data.notifications import NotificationResult
from backend.data.subscription_payment_failure import PaymentFailureOutcome
from backend.data.subscription_trial import TrialState

from .billing.subscriptions.routes import router

pytest_plugins = ("backend.data.subscription_trial_fixtures",)

app = fastapi.FastAPI()
app.include_router(router)
client = fastapi.testclient.TestClient(app)

ROUTES = "backend.api.features.billing.subscriptions.routes"
NOTICES = "backend.notifications.trial"


def test_a_declined_trial_conversion_tells_posthog_why(
    mocker: pytest_mock.MockFixture, trial: TrialState
) -> None:
    now = datetime.now(UTC)
    trial = trial.model_copy(
        update={
            "subscription_id": "sub_1",
            "status": "past_due",
            "card_verified_at": now - timedelta(days=7),
            "started_at": now - timedelta(days=7),
            "ends_at": now,
            "consumed_at": now - timedelta(days=7),
        }
    )
    metadata = {
        "user_id": trial.user_id,
        "trial_enrollment_id": trial.id,
        "trial_checkout_attempt": "0",
    }
    subscription = {
        "id": "sub_1",
        "customer": trial.customer_id,
        "status": "past_due",
        "trial_end": int(now.timestamp()),
        "metadata": metadata,
    }
    invoice = {
        "id": "in_1",
        "customer": trial.customer_id,
        "subscription": "sub_1",
        "subscription_details": {"metadata": metadata},
        "billing_reason": "subscription_cycle",
        "payment_intent": "pi_1",
    }
    declined = {
        "id": "pi_1",
        "status": "requires_payment_method",
        "payment_method": None,
        "last_payment_error": {
            "type": "card_error",
            "code": "card_declined",
            "decline_code": "insufficient_funds",
            "advice_code": "try_again_later",
            "charge": "ch_1",
            "payment_method": {
                "type": "card",
                "card": {"brand": "visa", "funding": "prepaid", "country": "IN"},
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
    paid_plan_email = mocker.patch(
        f"{ROUTES}.lifecycle.on_payment_failed", new_callable=AsyncMock
    )
    mocker.patch(
        "stripe.Subscription.retrieve_async", AsyncMock(return_value=subscription)
    )
    mocker.patch(
        "stripe.PaymentIntent.retrieve_async", AsyncMock(return_value=declined)
    )
    mocker.patch(f"{NOTICES}.sync_subscription_from_stripe", AsyncMock())
    mocker.patch(
        f"{NOTICES}.credit_db",
        return_value=MagicMock(get_subscription_trial=AsyncMock(return_value=trial)),
    )
    mocker.patch(
        f"{NOTICES}.user_db",
        return_value=MagicMock(
            get_user_by_id=AsyncMock(
                return_value=SimpleNamespace(
                    id=trial.user_id, name="Sam", email="sam@example.com"
                )
            )
        ),
    )
    mocker.patch(f"{NOTICES}.claim_once", AsyncMock(return_value=True))
    mocker.patch(f"{NOTICES}.queue_trial_audience_change", AsyncMock())
    trial_email = mocker.patch(
        f"{NOTICES}.queue_notification_async",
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
    trial_email.assert_awaited_once()
    paid_plan_email.assert_not_awaited()
    [event] = [
        call.kwargs
        for call in posthog.capture.call_args_list
        if call.kwargs["event"] == "payment_failed"
    ]
    assert event["distinct_id"] == trial.user_id
    assert (
        event["properties"].items()
        >= {
            "trial_id": trial.id,
            "payment_kind": "trial_conversion",
            "failure_reason": "insufficient_funds",
            "failure_code": "card_declined",
            "decline_code": "insufficient_funds",
            "advice_code": "try_again_later",
            "outcome_type": "issuer_declined",
            "payment_method_type": "card",
            "card_brand": "visa",
            "card_funding": "prepaid",
            "card_country": "IN",
        }.items()
    )
