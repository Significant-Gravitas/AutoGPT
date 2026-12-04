"""PostHog events for a subscription charge Stripe could not collect, and why.

A trial's conversion charge sends ``payment_failed`` with the trial's notice
(``trial.notify_trial``), once per trial. A paid plan's renewal charge sends
``renewal_failed`` from the renewal email (``lifecycle.on_payment_failed``),
once per invoice, on its first failed attempt. Both carry the same reason
properties, from :func:`payment_failure_properties`.
"""

import logging
from typing import Any

from backend.data.credit import _invoice_subscription_metadata
from backend.data.stripe_invoice_payments import payment_failure
from backend.util.posthog_events import PostHogEvent
from backend.util.product_analytics import track

logger = logging.getLogger(__name__)


async def track_renewal_failed(user_id: str, invoice: dict) -> None:
    """Send ``renewal_failed`` for a paid plan's failed renewal charge.

    The plan comes from the subscription's metadata, as for
    ``payment_succeeded``: by now the failure handler has already cut the
    user's own tier. Deduplicated on the invoice: Stripe reports one failure
    in two events, and a first attempt can send the heads-up from one and the
    final notice from the other.
    """
    metadata = _invoice_subscription_metadata(invoice)
    track(
        user_id,
        PostHogEvent.RENEWAL_FAILED,
        {
            "subscription_tier": metadata.get("tier"),
            "billing_cycle": metadata.get("billing_cycle"),
            "amount_cents": invoice.get("amount_due"),
            "currency": invoice.get("currency"),
            **await payment_failure_properties(invoice),
        },
        dedup_key=invoice.get("id") or None,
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
