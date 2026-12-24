"""The coupon behind a customer's own discount, for a list of subscriptions.

Since Stripe API 2025-09-30.clover a discount names its coupon by id unless it
is expanded. In a subscription list the customer's is one level deeper than the
four Stripe expands, so it is read from the customer instead.
"""

from __future__ import annotations

from collections.abc import AsyncIterator

import stripe

from backend.data.stripe_client import stripe_call, stripe_dict
from backend.data.stripe_subscription_facts import StripeSubscriptionFacts


async def facts_with_customer_coupons(
    subscriptions: AsyncIterator[stripe.Subscription],
) -> list[StripeSubscriptionFacts]:
    """Each subscription's facts, its customer's discount included. Every
    coupon is read once. Raises if one can't be read: a free plan would
    otherwise look like a paid one."""
    coupons: dict[str, dict] = {}
    facts: list[StripeSubscriptionFacts] = []
    async for subscription in subscriptions:
        fields = stripe_dict(subscription)
        await _expand_customer_coupon(fields, coupons)
        facts.append(StripeSubscriptionFacts.model_validate(fields))
    return facts


async def _expand_customer_coupon(subscription: dict, coupons: dict[str, dict]) -> None:
    customer = subscription.get("customer")
    if not isinstance(customer, dict):
        return
    source = (customer.get("discount") or {}).get("source") or {}
    coupon_id = source.get("coupon")
    # A subscription's own discounts replace its customer's.
    if not isinstance(coupon_id, str) or subscription.get("discounts"):
        return
    if coupon_id not in coupons:
        # From the customer rather than the coupon itself, which Stripe no
        # longer returns once it is deleted, though the discount still applies.
        owner = stripe_dict(
            await stripe_call(
                stripe.Customer.retrieve_async,
                customer["id"],
                expand=["discount.source.coupon"],
            )
        )
        current = owner.get("discount")
        found = ((current or {}).get("source") or {}).get("coupon")
        if not isinstance(found, dict) or found.get("id") != coupon_id:
            # The discount changed since the list was read: this is the one now.
            customer["discount"] = current
            return
        coupons[coupon_id] = found
    source["coupon"] = coupons[coupon_id]
