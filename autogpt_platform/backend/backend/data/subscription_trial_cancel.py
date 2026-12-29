"""Schedule a trial's end, or take that back, while the trial keeps its access.

Stripe ends a cancel-pending trial at trial_end with no invoice. Neither change
sends a notice here: the customer.subscription.updated webhook does, once per
flip, keyed by the trial's notification revision.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

import stripe

from backend.data.credit import sync_subscription_from_stripe
from backend.data.feedback_prompts import TrialCancelReason
from backend.data.stripe_client import stripe_call, stripe_dict
from backend.data.subscription_checkout import (
    ANOTHER_PLAN_LIVE,
    SubscriptionCheckoutUnavailable,
    expire_other_subscription_checkouts,
    other_plan_is_live,
    subscription_checkout_lock,
)
from backend.data.subscription_trial import TrialState
from backend.data.subscription_trial_payment import read_subscription_card

TRIAL_ENDED = "This trial has ended. Manage the plan in billing."
NOTHING_TO_RESUME = "Nothing to resume."
TRIAL_BUSY = "Your trial is already being updated. Please retry."
CARD_NEEDED = "Update your card under Payment method, then resume your trial."
PREPAID_CARD_REFUSED = (
    "Trials don't accept prepaid cards. Add a credit or debit card under"
    " Payment method, then resume your trial."
)


# Stripe's own list of reasons, so the cancellation reads the same in its
# dashboard and churn reports as in ours.
_STRIPE_FEEDBACK: dict[
    TrialCancelReason,
    Literal["too_expensive", "low_quality", "missing_features", "unused", "other"],
] = {
    "too_expensive": "too_expensive",
    "no_results_yet": "low_quality",
    "missing_something": "missing_features",
    "only_trying": "unused",
    "other": "other",
}


class TrialChangeRefused(ValueError):
    """The live trial cannot take this change; the message is safe to show."""


async def schedule_trial_cancellation(
    trial: TrialState,
    reason: TrialCancelReason | None = None,
    comment: str | None = None,
) -> None:
    """Under the checkout lock, so it never lands on the paid plan that
    subscribing now converts the trial into. The optional *reason* and
    *comment* reach Stripe as the subscription's ``cancellation_details``."""
    details = _cancellation_details(reason, comment)
    try:
        async with subscription_checkout_lock(trial.user_id):
            await _schedule_locked(trial, details)
    except SubscriptionCheckoutUnavailable as exc:
        raise TrialChangeRefused(TRIAL_BUSY) from exc


async def resume_trial_subscription(trial: TrialState | None) -> None:
    if (
        trial is None
        or trial.subscription_id is None
        or trial.consumed_at is None
        or trial.converted_at is not None
    ):
        raise TrialChangeRefused(NOTHING_TO_RESUME)
    try:
        async with subscription_checkout_lock(trial.user_id):
            await _resume_locked(trial)
    except SubscriptionCheckoutUnavailable as exc:
        raise TrialChangeRefused(TRIAL_BUSY) from exc


async def _schedule_locked(
    trial: TrialState,
    details: stripe.params.SubscriptionModifyParamsCancellationDetails | None,
) -> None:
    subscription = await _live_trial_subscription(trial)
    if not stripe_dict(subscription).get("cancel_at_period_end"):
        change: stripe.params.SubscriptionModifyParams = {"cancel_at_period_end": True}
        if details:
            change["cancellation_details"] = details
        subscription = await _change_live_trial(subscription, change)
    await sync_subscription_from_stripe(stripe_dict(subscription))


def _cancellation_details(
    reason: TrialCancelReason | None, comment: str | None
) -> stripe.params.SubscriptionModifyParamsCancellationDetails | None:
    details: stripe.params.SubscriptionModifyParamsCancellationDetails = {}
    if reason is not None:
        details["feedback"] = _STRIPE_FEEDBACK[reason]
    if comment:
        details["comment"] = comment
    return details or None


async def _resume_locked(trial: TrialState) -> None:
    subscription = await _live_trial_subscription(trial)
    fields = stripe_dict(subscription)
    if (fields.get("trial_end") or 0) <= datetime.now(UTC).timestamp():
        raise await _synced_refusal(subscription, TRIAL_ENDED)
    if not fields.get("cancel_at_period_end"):
        raise await _synced_refusal(subscription, NOTHING_TO_RESUME)
    # Only a cancel-pending trial keeps access without a card Stripe can charge,
    # or on a prepaid one; resuming on either would end the access it still has.
    card = await read_subscription_card(subscription.id)
    if not card.has_verified_card(datetime.now(UTC)):
        raise TrialChangeRefused(CARD_NEEDED)
    if card.refuses_its_card():
        raise TrialChangeRefused(PREPAID_CARD_REFUSED)
    # A plan checkout opened while cancel-pending must not complete beside the
    # resumed trial: that would leave two live subscriptions. The checkout lock
    # keeps a new one from opening between this expiry and the resume.
    await expire_other_subscription_checkouts(trial.customer_id)
    # A plan already bought that way ends the trial only once its webhook (or
    # the stale-subscription cleanup) runs; resuming before then would let the
    # trial convert next to it and bill twice.
    if await other_plan_is_live(trial.customer_id, subscription.id):
        raise TrialChangeRefused(ANOTHER_PLAN_LIVE)
    subscription = await _change_live_trial(
        subscription, {"cancel_at_period_end": False}
    )
    await sync_subscription_from_stripe(stripe_dict(subscription))


async def _live_trial_subscription(trial: TrialState) -> stripe.Subscription:
    if trial.subscription_id is None:
        raise TrialChangeRefused(TRIAL_ENDED)
    subscription = await stripe_call(
        stripe.Subscription.retrieve_async, trial.subscription_id
    )
    fields = stripe_dict(subscription)
    metadata = fields.get("metadata") or {}
    if (
        fields.get("customer") != trial.customer_id
        or metadata.get("trial_enrollment_id") != trial.id
        or metadata.get("user_id") != trial.user_id
    ):
        raise TrialChangeRefused(TRIAL_ENDED)
    if fields.get("status") != "trialing":
        raise await _synced_refusal(subscription, TRIAL_ENDED)
    return subscription


async def _synced_refusal(
    subscription: stripe.Subscription, message: str
) -> TrialChangeRefused:
    """Stripe moved on before its webhook landed: save its state first, so the
    status the person reloads shows why the change was refused."""
    await sync_subscription_from_stripe(stripe_dict(subscription))
    return TrialChangeRefused(message)


async def _change_live_trial(
    subscription: stripe.Subscription, change: stripe.params.SubscriptionModifyParams
) -> stripe.Subscription:
    try:
        return await stripe_call(
            stripe.Subscription.modify_async, subscription.id, **change
        )
    except stripe.InvalidRequestError as exc:
        # Stripe rejects the update once the trial has ended between our read
        # and the write; anything else stays a retryable failure.
        latest = await stripe_call(stripe.Subscription.retrieve_async, subscription.id)
        if stripe_dict(latest).get("status") != "canceled":
            raise
        raise await _synced_refusal(latest, TRIAL_ENDED) from exc
