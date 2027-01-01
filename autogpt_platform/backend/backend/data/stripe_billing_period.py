"""A subscription's current billing period, whichever Stripe API version shaped it.

2025-03-31.basil moved ``current_period_start`` and ``current_period_end`` from
the Subscription to its items. Our own calls get the new shape; a webhook gets
the one its endpoint is pinned to, so both must be read.
"""

from pydantic import BaseModel


class BillingPeriod(BaseModel):
    start: int | None = None
    end: int | None = None


def billing_period(subscription: dict) -> BillingPeriod:
    """The first item's period stands for them all: our plans have one item,
    and classic billing mode bills every item on one cycle."""
    items = (subscription.get("items") or {}).get("data") or []
    item = items[0] if items else {}
    return BillingPeriod(
        start=subscription.get("current_period_start")
        or item.get("current_period_start"),
        end=subscription.get("current_period_end") or item.get("current_period_end"),
    )
