from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from prisma.enums import SubscriptionTier

from backend.data import subscription_trial_stripe as fulfillment

pytest_plugins = ("backend.data.subscription_trial_fixtures",)


@pytest.mark.asyncio
@pytest.mark.parametrize("comment", [None, "I want to cancel", "unrecognized_reason"])
async def test_ordinary_cancellation_is_not_labeled_as_rejection(
    trial, subscription, boundaries, comment
):
    subscription.update(status="canceled", cancellation_details={"comment": comment})
    await fulfillment._reconcile_locked(trial, "sub_1", boundaries)
    assert (
        boundaries.subscriptiontrial.update.await_args.kwargs["data"]["rejectionReason"]
        is None
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("missing_fingerprint", [False, True])
async def test_auto_cancellation_records_rejection_reason(
    trial, subscription, boundaries, missing_fingerprint
):
    reason = (
        "card_verification_failed"
        if missing_fingerprint
        else "intro_offer_already_used"
    )
    if missing_fingerprint:
        subscription["default_payment_method"]["card"]["fingerprint"] = None
    canceled = {**subscription, "status": "canceled"}
    with (
        patch.object(
            fulfillment, "claim_trial_identities", AsyncMock(return_value=False)
        ),
        patch.object(
            fulfillment.stripe.Subscription,
            "cancel_async",
            AsyncMock(return_value=canceled),
        ) as cancel,
    ):
        await fulfillment._reconcile_locked(trial, "sub_1", boundaries)
    assert cancel.await_args.kwargs["cancellation_details"] == {
        "comment": f"autogpt_trial:{reason}"
    }
    saved = boundaries.subscriptiontrial.update.await_args.kwargs["data"]
    assert saved["rejectionReason"] == reason
    assert saved["consumedAt"] is not None


@pytest.fixture
def refuses_prepaid(subscription):
    subscription["metadata"]["trial_refuses_prepaid"] = "true"


@pytest.fixture
def cancel(subscription):
    canceled = {**subscription, "status": "canceled"}
    with patch.object(
        fulfillment.stripe.Subscription,
        "cancel_async",
        AsyncMock(return_value=canceled),
    ) as cancel:
        yield cancel


@pytest.mark.asyncio
@pytest.mark.parametrize("already_running", [False, True])
@pytest.mark.parametrize("on_customer", [False, True])
async def test_a_prepaid_card_ends_the_trial(
    trial,
    subscription,
    boundaries,
    refuses_prepaid,
    cancel,
    already_running,
    on_customer,
):
    """At the start, or swapped in later as the trial's or the customer's card.
    Refused at the start, the trial has not begun and stays unused."""
    subscription["default_payment_method"]["card"]["funding"] = "prepaid"
    customer = {
        "id": "cus_1",
        "invoice_settings": {
            "default_payment_method": subscription["default_payment_method"]
        },
    }
    if on_customer:
        subscription["default_payment_method"] = None
    if already_running:
        now = datetime.now(UTC)
        trial = trial.model_copy(
            update={
                "status": "trialing",
                "subscription_id": "sub_1",
                "consumed_at": now,
                "card_verified_at": now,
            }
        )
    with (
        patch.object(
            fulfillment.stripe.Customer,
            "retrieve_async",
            AsyncMock(return_value=customer),
        ),
        patch.object(fulfillment, "claim_trial_identities", AsyncMock()) as claim,
    ):
        result = await fulfillment._reconcile_locked(trial, "sub_1", boundaries)
    assert result is not None and result[1] == SubscriptionTier.NO_TIER
    assert cancel.await_args.kwargs["cancellation_details"] == {
        "comment": "autogpt_trial:prepaid_card"
    }
    saved = boundaries.subscriptiontrial.update.await_args.kwargs["data"]
    assert saved["rejectionReason"] == "prepaid_card"
    assert saved["consumedAt"] == trial.consumed_at
    assert (saved["consumedAt"] is not None) is already_running
    claim.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_card_refused_at_the_start_is_not_written_down_again(
    trial, subscription, boundaries, refuses_prepaid
):
    """Stripe reports the cancellation too, and the page can confirm the trial
    again. A write would restart the time its place is kept for."""
    refused = trial.model_copy(
        update={
            "status": "canceled",
            "subscription_id": "sub_1",
            "rejection_reason": "prepaid_card",
        }
    )
    subscription.update(status="canceled")
    boundaries.user.find_unique_or_raise = AsyncMock(
        return_value=MagicMock(subscriptionTier=SubscriptionTier.PRO)
    )
    result = await fulfillment._reconcile_locked(refused, "sub_1", boundaries)
    # The plan they have since bought is left alone as well.
    assert result == (subscription, SubscriptionTier.PRO)
    boundaries.subscriptiontrial.update.assert_not_awaited()
    boundaries.user.update_many.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("funding", ["credit", "debit", "unknown", None])
async def test_other_cards_keep_the_trial(
    trial, subscription, boundaries, refuses_prepaid, cancel, funding
):
    subscription["default_payment_method"]["card"]["funding"] = funding
    result = await fulfillment._reconcile_locked(trial, "sub_1", boundaries)
    assert result is not None and result[1] == SubscriptionTier.TRIAL
    cancel.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_trial_from_before_the_rule_keeps_its_prepaid_card(
    trial, subscription, boundaries, cancel
):
    subscription["default_payment_method"]["card"]["funding"] = "prepaid"
    result = await fulfillment._reconcile_locked(trial, "sub_1", boundaries)
    assert result is not None and result[1] == SubscriptionTier.TRIAL
    cancel.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["active", "trialing"])
async def test_a_converted_plan_keeps_its_prepaid_card(
    trial, subscription, boundaries, refuses_prepaid, cancel, status
):
    """The mark stays on the subscription after it converts, but the rule is for
    trials: a paying customer may use a prepaid card."""
    now = datetime.now(UTC)
    trial = trial.model_copy(
        update={"subscription_id": "sub_1", "consumed_at": now, "converted_at": now}
    )
    subscription["default_payment_method"]["card"]["funding"] = "prepaid"
    subscription["status"] = status
    await fulfillment._reconcile_locked(trial, "sub_1", boundaries)
    cancel.assert_not_awaited()
    saved = boundaries.subscriptiontrial.update.await_args.kwargs["data"]
    assert saved["rejectionReason"] is None


@pytest.mark.asyncio
async def test_a_cancel_pending_trial_keeps_access_on_a_prepaid_card(
    trial, subscription, boundaries, refuses_prepaid, cancel
):
    subscription["default_payment_method"]["card"]["funding"] = "prepaid"
    subscription["cancel_at_period_end"] = True
    result = await fulfillment._reconcile_locked(trial, "sub_1", boundaries)
    assert result is not None and result[1] == SubscriptionTier.TRIAL
    cancel.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason,used", [("intro_offer_already_used", True), ("prepaid_card", False)]
)
async def test_reconciliation_recovers_rejection_from_stripe(
    trial, subscription, boundaries, reason, used
):
    subscription.update(
        status="canceled",
        cancellation_details={"comment": f"autogpt_trial:{reason}"},
    )
    await fulfillment._reconcile_locked(trial, "sub_1", boundaries)
    saved = boundaries.subscriptiontrial.update.await_args.kwargs["data"]
    assert saved["rejectionReason"] == reason
    assert (saved["consumedAt"] is not None) is used


@pytest.mark.asyncio
async def test_reconciliation_preserves_rejection_on_replay(
    trial, subscription, boundaries
):
    trial = trial.model_copy(update={"rejection_reason": "intro_offer_already_used"})
    subscription.update(status="canceled")
    await fulfillment._reconcile_locked(trial, "sub_1", boundaries)
    assert (
        boundaries.subscriptiontrial.update.await_args.kwargs["data"]["rejectionReason"]
        == "intro_offer_already_used"
    )
