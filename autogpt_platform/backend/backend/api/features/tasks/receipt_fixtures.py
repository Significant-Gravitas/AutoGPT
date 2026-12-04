"""Trials for the receipt's tests: one in memory, or one saved for a user.

The price is a made-up test price, read back from the offer like any other."""

from datetime import UTC, datetime, timedelta

from prisma.models import SubscriptionTrial
from prisma.types import SubscriptionTrialCreateInput

from backend.data.subscription_trial import TrialState
from backend.data.subscription_trial_config import AcceptedTrialOffer
from backend.util.json import SafeJson

TRIAL_DAYS = 7

OFFER = AcceptedTrialOffer(
    version="receipt-test-v1",
    new_users_from=datetime(2026, 1, 1, tzinfo=UTC),
    duration_days=TRIAL_DAYS,
    tier="PRO",
    billing_cycle="monthly",
    daily_cost_limit=100,
    weekly_cost_limit=100,
    total_cost_limit=100,
    onboarding_credit_amount=0,
    price_id="price_receipt_test",
    unit_amount=1900,
    currency="usd",
)


def trial_state(now: datetime, *, ends_in: timedelta, **fields: object) -> TrialState:
    """A running trial with a verified card that ends *ends_in* after *now*."""
    ends_at = now + ends_in
    values: dict[str, object] = {
        "id": "trial-receipt",
        "user_id": "user-receipt",
        "offer": OFFER,
        "customer_id": "cus_receipt",
        "checkout_session_id": None,
        "subscription_id": "sub_receipt",
        "checkout_attempt": 0,
        "success_url": "https://example.invalid/ok",
        "cancel_url": "https://example.invalid/no",
        "checkout_metadata": {},
        "status": "trialing",
        "card_verified_at": ends_at - timedelta(days=TRIAL_DAYS),
        "started_at": ends_at - timedelta(days=TRIAL_DAYS),
        "ends_at": ends_at,
        "consumed_at": ends_at - timedelta(days=TRIAL_DAYS),
        "converted_at": None,
        "cancel_at_period_end": False,
        "cost_microdollars": 0,
    }
    return TrialState.model_validate(values | fields)


async def save_trial(
    user_id: str,
    *,
    ends_in: timedelta,
    status: str = "trialing",
    cancel_at_period_end: bool = False,
) -> TrialState:
    """A running trial saved for *user_id*, ending *ends_in* from now."""
    trial = trial_state(datetime.now(UTC), ends_in=ends_in)
    data: SubscriptionTrialCreateInput = {
        "userId": user_id,
        "offer": SafeJson(OFFER.model_dump(mode="json")),
        "stripeCustomerId": f"cus_{user_id}",
        "stripeSubscriptionId": f"sub_{user_id}",
        "checkoutSuccessUrl": trial.success_url,
        "checkoutCancelUrl": trial.cancel_url,
        "status": status,
        "cardVerifiedAt": trial.card_verified_at,
        "startedAt": trial.started_at,
        "endsAt": trial.ends_at,
        "consumedAt": trial.consumed_at,
        "cancelAtPeriodEnd": cancel_at_period_end,
    }
    return TrialState.from_db(await SubscriptionTrial.prisma().create(data=data))
