"""A paid plan's failed renewal as PostHog's ``renewal_failed`` event: which
plan, how much, when, and why Stripe could not collect it."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import stripe
from prisma.enums import SubscriptionTier

from backend.data.stripe_invoice_payments import PaymentFailure
from backend.notifications import payment_failure_analytics

FINALIZED_AT = 1789200000
_REASON = {
    "failure_reason": "expired_card",
    "failure_code": "expired_card",
    "card_funding": "debit",
}
# Bought as a monthly PRO trial and converted in place to MAX yearly: the
# metadata still says PRO monthly, the price says MAX yearly.
_STALE_METADATA = {"tier": "PRO", "billing_cycle": "monthly"}
_SUBSCRIPTION = {
    "id": "sub_1",
    "metadata": _STALE_METADATA,
    "items": {
        "data": [
            {"price": {"id": "price_max_yearly", "recurring": {"interval": "year"}}}
        ]
    },
}


def _invoice(api_shape: str) -> dict:
    """A renewal invoice, naming its subscription where each Stripe API
    version puts it."""
    invoice = {
        "id": "in_1",
        "billing_reason": "subscription_cycle",
        "amount_due": 250000,
        "currency": "usd",
        "payment_intent": "pi_1",
        "status_transitions": {"finalized_at": FINALIZED_AT},
    }
    if api_shape == "basil":
        invoice["parent"] = {
            "subscription_details": {
                "subscription": "sub_1",
                "metadata": _STALE_METADATA,
            }
        }
    else:
        invoice["subscription"] = "sub_1"
        invoice["subscription_details"] = {"metadata": _STALE_METADATA}
    return invoice


@pytest.fixture
def stripe_reads():
    """The subscription and PaymentIntent reads, and the price-to-tier map."""
    with (
        patch.object(
            payment_failure_analytics,
            "stripe_call",
            AsyncMock(return_value=_SUBSCRIPTION),
        ) as subscription,
        patch.object(
            payment_failure_analytics,
            "payment_failure",
            AsyncMock(return_value=PaymentFailure(**_REASON)),
        ) as failure,
        patch(
            "backend.notifications.lifecycle_plan.build_price_to_tier_map",
            AsyncMock(return_value={"price_max_yearly": SubscriptionTier.MAX}),
        ),
    ):
        yield subscription, failure


@pytest.mark.asyncio
@pytest.mark.parametrize("api_shape", ["legacy", "basil"])
async def test_a_failed_renewal_says_which_plan_and_why(stripe_reads, api_shape):
    """The plan is the price it renews at, not the metadata it was bought
    with."""
    subscription, failure = stripe_reads
    invoice = _invoice(api_shape)
    with patch.object(payment_failure_analytics, "track") as track:
        await payment_failure_analytics.track_renewal_failed("user-1", invoice)

    subscription.assert_awaited_once_with(stripe.Subscription.retrieve_async, "sub_1")
    failure.assert_awaited_once_with(invoice)
    track.assert_called_once_with(
        "user-1",
        "renewal_failed",
        {
            "subscription_tier": "MAX",
            "billing_cycle": "yearly",
            "amount_cents": 250000,
            "currency": "usd",
            "billing_reason": "subscription_cycle",
            **_REASON,
        },
        dedup_key="in_1",
        timestamp=datetime.fromtimestamp(FINALIZED_AT, UTC),
    )


@pytest.mark.asyncio
async def test_the_event_goes_out_when_stripe_cannot_be_read(stripe_reads, caplog):
    """The email is already queued and claimed, so a failed lookup must not
    cost the event too."""
    subscription, failure = stripe_reads
    subscription.side_effect = stripe.APIConnectionError("Stripe is down")
    failure.side_effect = stripe.APIConnectionError("Stripe is down")
    with (
        patch.object(payment_failure_analytics, "track") as track,
        caplog.at_level("WARNING", logger=payment_failure_analytics.logger.name),
    ):
        await payment_failure_analytics.track_renewal_failed(
            "user-1", _invoice("legacy")
        )

    assert track.call_args.args[2] == {
        "amount_cents": 250000,
        "currency": "usd",
        "billing_reason": "subscription_cycle",
    }
    assert "Could not read the plan invoice in_1 renews" in caplog.text
    assert "Could not read why invoice in_1 failed" in caplog.text


@pytest.mark.asyncio
async def test_one_failure_sent_twice_on_different_days_is_one_event(stripe_reads):
    """The heads-up and the final notice for one first attempt can each send
    it, a day apart. PostHog merges the copies only when their id and day
    match, so both carry the invoice's own time, not the time they were sent."""
    posthog = MagicMock()
    with patch("backend.util.posthog_client.get_posthog_client", return_value=posthog):
        for _ in range(2):
            await payment_failure_analytics.track_renewal_failed(
                "user-1", _invoice("legacy")
            )

    first, second = (sent.kwargs for sent in posthog.capture.call_args_list)
    assert (first["uuid"], first["timestamp"]) == (second["uuid"], second["timestamp"])
    assert first["uuid"] is not None
    assert first["timestamp"] == datetime.fromtimestamp(FINALIZED_AT, UTC)
