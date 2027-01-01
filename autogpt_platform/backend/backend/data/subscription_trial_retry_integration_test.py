"""A trial whose prepaid card was refused as it started begins with another card.

The Checkout and reconcile code runs on a real database, with Stripe's side of
it held in memory.
"""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
import stripe
from prisma.enums import SubscriptionTier
from prisma.models import SubscriptionTrial, SubscriptionTrialClaim, User

from backend.data import db
from backend.data import subscription_trial_checkout as checkout
from backend.data import subscription_trial_eligibility as eligibility
from backend.data import subscription_trial_integration_fixtures as fixtures
from backend.data.subscription_trial import TrialState, get_subscription_trial
from backend.data.subscription_trial_rejection import TrialRejectionReason
from backend.data.subscription_trial_stripe import reconcile_trial_subscription
from backend.util.testing import migration_sql

enrollment = fixtures.enrollment
pytestmark = fixtures.pytestmark

MIGRATION = "20261226120000_prepaid_refusal_leaves_trial_unused"


class StripeCustomer:
    """The Checkouts and subscriptions Stripe holds for the trial's customer."""

    def __init__(self, trial: TrialState) -> None:
        self.trial = trial
        self.checkouts: list[dict] = []
        self.subscriptions: list[dict] = []

    async def finish_checkout(self, funding: str) -> None:
        """Complete the newest Checkout with a card, then hear about it."""
        now = datetime.now(UTC)
        subscription = {
            "id": f"sub_{uuid4()}",
            "customer": self.trial.customer_id,
            "status": "trialing",
            "metadata": self.checkouts[-1]["metadata"],
            "trial_start": int(now.timestamp()),
            "trial_end": int((now + timedelta(days=7)).timestamp()),
            "default_payment_method": {
                "id": "pm_1",
                "type": "card",
                "card": {
                    "exp_month": 12,
                    "exp_year": now.year + 3,
                    "fingerprint": f"fp_{uuid4()}",
                    "funding": funding,
                },
            },
            "items": {
                "data": [{"price": {"id": self.trial.offer.price_id}, "quantity": 1}],
                "has_more": False,
            },
        }
        self.subscriptions.append(subscription)
        self.checkouts[-1].update(status="complete", subscription=subscription["id"])
        await self.report(subscription)

    async def report(self, subscription: dict) -> None:
        await reconcile_trial_subscription(self.trial.user_id, subscription["id"])

    async def create_checkout(self, **params) -> stripe.checkout.Session:
        checkout_id = f"cs_{uuid4()}"
        self.checkouts.append(
            {
                "id": checkout_id,
                "status": "open",
                "url": f"https://checkout.stripe.com/{checkout_id}",
                "mode": params["mode"],
                "customer": params["customer"],
                "subscription": None,
                "payment_method_types": params["allowed_payment_method_types"],
                "payment_method_collection": params["payment_method_collection"],
                "wallet_options": params.get("wallet_options"),
                "metadata": params["metadata"],
            }
        )
        return await self.retrieve_checkout(checkout_id)

    async def retrieve_checkout(self, checkout_id: str) -> stripe.checkout.Session:
        found = next(item for item in self.checkouts if item["id"] == checkout_id)
        return stripe.checkout.Session.construct_from(found, "test-key")

    async def list_checkouts(self, **params) -> stripe.ListObject:
        return _page(self.checkouts, params.get("status"))

    async def retrieve_subscription(self, subscription_id: str, **_) -> dict:
        return next(sub for sub in self.subscriptions if sub["id"] == subscription_id)

    async def cancel_subscription(self, subscription_id: str, **params) -> dict:
        subscription = await self.retrieve_subscription(subscription_id)
        subscription.update(
            status="canceled",
            ended_at=int(datetime.now(UTC).timestamp()),
            cancellation_details=params.get("cancellation_details"),
        )
        return subscription

    async def list_subscriptions(self, **params) -> stripe.ListObject:
        status = params.get("status")
        return _page(self.subscriptions, None if status == "all" else status)


def _page(items: list[dict], status: str | None) -> stripe.ListObject:
    newest_first = [
        item for item in reversed(items) if status in (None, item["status"])
    ]
    return stripe.ListObject.construct_from(
        {"data": newest_first, "has_more": False}, "test-key"
    )


@pytest.fixture
def customer(enrollment, monkeypatch) -> StripeCustomer:
    customer = StripeCustomer(enrollment)
    session, subscription = stripe.checkout.Session, stripe.Subscription
    monkeypatch.setattr(session, "create_async", customer.create_checkout)
    monkeypatch.setattr(session, "retrieve_async", customer.retrieve_checkout)
    monkeypatch.setattr(session, "list_async", customer.list_checkouts)
    monkeypatch.setattr(subscription, "retrieve_async", customer.retrieve_subscription)
    monkeypatch.setattr(subscription, "cancel_async", customer.cancel_subscription)
    monkeypatch.setattr(subscription, "list_async", customer.list_subscriptions)
    monkeypatch.setattr(
        checkout, "get_trial_offer", AsyncMock(return_value=enrollment.offer)
    )
    monkeypatch.setattr(
        checkout, "_shows_no_charge_copy", AsyncMock(return_value=False)
    )
    new_user = MagicMock(
        created_at=enrollment.offer.new_users_from,
        subscription_tier=SubscriptionTier.NO_TIER,
    )
    monkeypatch.setattr(eligibility, "get_user_by_id", AsyncMock(return_value=new_user))
    return customer


async def start_trial(trial: TrialState) -> str:
    return await checkout.create_trial_checkout(
        trial.user_id, trial.offer.token, trial.success_url, trial.cancel_url, {}
    )


async def stored_row(trial: TrialState) -> SubscriptionTrial:
    return await SubscriptionTrial.prisma().find_unique_or_raise(where={"id": trial.id})


async def stored(trial: TrialState) -> TrialState:
    current = await get_subscription_trial(trial.user_id)
    assert current is not None
    return current


@pytest.mark.asyncio
async def test_another_card_starts_the_trial_a_prepaid_one_could_not(
    enrollment, customer
):
    first = await start_trial(enrollment)
    await customer.finish_checkout("prepaid")
    refused = await stored(enrollment)
    assert refused.rejection_reason == TrialRejectionReason.PREPAID_CARD
    assert refused.can_start and not refused.active

    # Stripe reports the cancellation too. Its place is kept from the refusal,
    # not from the last time anyone heard about it.
    row = await stored_row(enrollment)
    await customer.report(customer.subscriptions[0])
    assert await stored_row(enrollment) == row

    second = await start_trial(enrollment)
    assert second != first and second == customer.checkouts[-1]["url"]
    # Pressed twice, or in another tab, it is the same Checkout.
    assert await start_trial(enrollment) == second
    retrying = await stored(enrollment)
    assert (retrying.status, retrying.rejection_reason) == ("checkout_pending", None)

    # Stripe can still be reporting the first card's cancellation.
    await customer.report(customer.subscriptions[0])
    assert await stored(enrollment) == retrying

    # Left until it expires, the Checkout after it leaves Link out as well.
    customer.checkouts[-1]["status"] = "expired"
    await start_trial(enrollment)
    hidden = {"link": {"display": "never"}}
    assert [made["wallet_options"] for made in customer.checkouts] == [
        None,
        hidden,
        hidden,
    ]

    await customer.finish_checkout("debit")
    assert (await stored(enrollment)).active
    user = await User.prisma().find_unique_or_raise(where={"id": enrollment.user_id})
    assert user.subscriptionTier == SubscriptionTier.TRIAL
    with pytest.raises(checkout.TrialUnavailable, match="already been used"):
        await start_trial(enrollment)


@pytest.mark.asyncio
async def test_a_checkout_left_to_expire_keeps_link_on_the_next_one(
    enrollment, customer
):
    await start_trial(enrollment)
    customer.checkouts[-1]["status"] = "expired"
    await start_trial(enrollment)
    assert [made["wallet_options"] for made in customer.checkouts] == [None, None]


@pytest.mark.asyncio
async def test_a_prepaid_card_swapped_in_during_the_trial_ends_it_for_good(
    enrollment, customer
):
    await start_trial(enrollment)
    await customer.finish_checkout("credit")
    subscription = customer.subscriptions[0]
    subscription["default_payment_method"]["card"]["funding"] = "prepaid"
    await customer.report(subscription)

    ended = await stored(enrollment)
    assert ended.rejection_reason == TrialRejectionReason.PREPAID_CARD
    assert not ended.can_start
    with pytest.raises(checkout.TrialUnavailable, match="already been used"):
        await start_trial(enrollment)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "reason,began,freed",
    [
        ("prepaid_card", False, True),
        ("prepaid_card", True, False),
        ("intro_offer_already_used", False, False),
    ],
)
async def test_the_migration_frees_only_trials_a_prepaid_card_never_began(
    enrollment, reason, began, freed
):
    await SubscriptionTrial.prisma().update(
        where={"id": enrollment.id},
        data={
            "status": "canceled",
            "rejectionReason": reason,
            "consumedAt": datetime.now(UTC),
        },
    )
    if began:
        await SubscriptionTrialClaim.prisma().create(
            data={"key": str(uuid4()), "trialId": enrollment.id}
        )
    await db.prisma.execute_raw(migration_sql(MIGRATION))
    trial = await stored(enrollment)
    assert trial.can_start is freed
    assert (trial.consumed_at is None) is freed
