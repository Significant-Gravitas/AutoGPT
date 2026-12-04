"""A paid plan's failed renewal as PostHog's ``payment_failed`` event: which
plan, how much, and why Stripe could not collect it."""

from unittest.mock import AsyncMock, patch

import pytest
import stripe

from backend.data.stripe_invoice_payments import PaymentFailure
from backend.notifications import payment_failed_event

_REASON = {
    "failure_reason": "expired_card",
    "failure_code": "expired_card",
    "card_funding": "debit",
}


def _invoice(api_shape: str) -> dict:
    """A renewal invoice whose subscription metadata names the plan, where
    each Stripe API version puts it."""
    details = {"metadata": {"tier": "PRO", "billing_cycle": "yearly"}}
    invoice = {
        "id": "in_1",
        "amount_due": 25000,
        "currency": "usd",
        "payment_intent": "pi_1",
    }
    if api_shape == "basil":
        invoice["parent"] = {"subscription_details": details}
    else:
        invoice["subscription_details"] = details
    return invoice


@pytest.mark.asyncio
@pytest.mark.parametrize("api_shape", ["legacy", "basil"])
@pytest.mark.parametrize("stripe_answers", [True, False])
async def test_a_failed_renewal_says_which_plan_and_why(
    api_shape, stripe_answers, caplog
):
    """The event goes out either way: the email is already queued and
    claimed, so a failed lookup must not cost the event too."""
    invoice = _invoice(api_shape)
    read_failure = AsyncMock(
        return_value=PaymentFailure(**_REASON),
        side_effect=(
            None if stripe_answers else stripe.APIConnectionError("Stripe is down")
        ),
    )
    with (
        patch.object(payment_failed_event, "payment_failure", read_failure),
        patch.object(payment_failed_event, "track") as track,
        caplog.at_level("WARNING", logger=payment_failed_event.logger.name),
    ):
        await payment_failed_event.track_renewal_failed("user-1", invoice)

    read_failure.assert_awaited_once_with(invoice)
    track.assert_called_once_with(
        "user-1",
        "payment_failed",
        {
            "payment_kind": "renewal",
            "subscription_tier": "PRO",
            "billing_cycle": "yearly",
            "amount_cents": 25000,
            "currency": "usd",
            **(_REASON if stripe_answers else {}),
        },
        dedup_key="in_1",
    )
    if not stripe_answers:
        assert "Could not read why invoice in_1 failed" in caplog.text
