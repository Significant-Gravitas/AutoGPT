"""PostHog events for a subscription charge Stripe could not collect, and why.

A trial's conversion charge sends ``payment_failed`` with the trial's notice
(``trial.notify_trial``), once per trial. A paid plan's renewal charge sends
``renewal_failed`` from the renewal email (``lifecycle.on_payment_failed``),
once per invoice, on its first failed attempt. Both carry the same reason
properties, from :func:`payment_failure_properties`.
"""

import asyncio
import logging
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from backend.data.credit import _invoice_subscription_id
from backend.data.stripe_client import stripe_call
from backend.data.stripe_invoice_payments import payment_failure
from backend.notifications.lifecycle_plan import tier_and_cycle_from_subscription
from backend.util.posthog_events import PostHogEvent
from backend.util.product_analytics import track

if TYPE_CHECKING:
    import stripe
else:
    from backend.data._lazy_stripe import stripe

logger = logging.getLogger(__name__)


async def track_renewal_failed(user_id: str, invoice: dict) -> None:
    """Send ``renewal_failed`` for a paid plan's failed renewal charge.

    Deduplicated on the invoice, at the time Stripe first tried to collect
    it. Stripe reports one failure in two events, and a first attempt can
    send the heads-up from one and the final notice from the other, even a
    day apart. PostHog merges the copies only when both id and day match.
    """
    plan, reason = await asyncio.gather(
        _renewed_plan(invoice), payment_failure_properties(invoice)
    )
    track(
        user_id,
        PostHogEvent.RENEWAL_FAILED,
        {
            **plan,
            "amount_cents": invoice.get("amount_due"),
            "currency": invoice.get("currency"),
            # subscription_cycle for a renewal; anything else is worth a look.
            "billing_reason": invoice.get("billing_reason"),
            **reason,
        },
        dedup_key=invoice.get("id") or None,
        timestamp=_first_attempt_time(invoice),
    )


async def payment_failure_properties(invoice: dict) -> dict[str, Any]:
    """Why Stripe could not collect the invoice, as event properties. Empty
    when that cannot be read: the email is already queued and claimed, so a
    Stripe error here must not cost the event."""
    try:
        failure = await payment_failure(invoice)
    except Exception:
        logger.warning(
            f"Could not read why invoice {invoice.get('id')} failed", exc_info=True
        )
        return {}
    return failure.model_dump(exclude_none=True) if failure else {}


async def _renewed_plan(invoice: dict) -> dict[str, Any]:
    """The tier and cycle the invoice renews, read from its subscription's
    price. The subscription's metadata keeps the tier the plan was bought at,
    through an in-place trial conversion to another tier or a scheduled
    downgrade. Empty when Stripe cannot be read, for the same reason as the
    failure properties."""
    sub_id = _invoice_subscription_id(invoice)
    if not sub_id:
        return {}
    try:
        subscription = await stripe_call(stripe.Subscription.retrieve_async, sub_id)
        tier, cycle = await tier_and_cycle_from_subscription(dict(subscription))
    except Exception:
        logger.warning(
            f"Could not read the plan invoice {invoice.get('id')} renews",
            exc_info=True,
        )
        return {}
    return {"subscription_tier": tier, "billing_cycle": cycle}


def _first_attempt_time(invoice: dict) -> datetime | None:
    """When Stripe first tried to collect the invoice: it charges a renewal
    as it finalizes it."""
    finalized_at = (invoice.get("status_transitions") or {}).get("finalized_at")
    return datetime.fromtimestamp(finalized_at, UTC) if finalized_at else None
