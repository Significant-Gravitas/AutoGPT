"""Real Postgres: a usage reset is paid for and granted together or not at
all, once per key, and a card payment grants nothing until Stripe says it is
paid, then exactly once."""

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
import stripe
from fastapi import HTTPException
from prisma.enums import SubscriptionTier
from prisma.errors import UniqueViolationError
from prisma.models import CreditTransaction, UsageReset, User

from backend.data import account_deletion
from backend.data import usage_clock_integration_fixtures as fixtures
from backend.data import usage_reset, usage_reset_card
from backend.data.credit import UserCredit
from backend.data.pro_activation import get_usage_activation_state
from backend.data.usage_clock import save_billing_clock
from backend.data.usage_reset import (
    ResetWindowChanged,
    buy_reset_with_credits,
    credit_transaction_key,
    find_reset_purchase,
    list_reset_purchases,
)
from backend.data.usage_reset_card import (
    CardResetsBlocked,
    CheckoutRefundDue,
    CheckoutUnsettled,
    card_reset_outcome,
    start_card_reset,
)
from backend.util.exceptions import InsufficientBalanceError
from backend.util.posthog_events import PostHogEvent
from backend.util.usage_windows import clock_from_state

billing_user = fixtures.billing_user
pytestmark = fixtures.pytestmark

DAY = 86_400
PRICE = 1_250
# The stored period is compared with the database's clock: it began two days
# ago. The first weekly window lasts 7.5 days, so even a long CI run
# after module import cannot hit the boundary.
START = int(time.time()) - 2 * DAY
NOW = START + 2 * DAY
WEEK_END = START + 7 * DAY + 12 * 3600
PERIOD = {
    "id": "sub_reset",
    "customer": "cus_x",
    "current_period_start": START,
    "current_period_end": START + 30 * DAY,
    "billing_cycle_anchor": START,
    "created": START - 90 * DAY,
}


@pytest.fixture(autouse=True)
def announced(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """The Redis announcement of a grant, which these tests don't need."""
    mark = AsyncMock()
    monkeypatch.setattr(usage_reset, "mark_reset", mark)
    return mark


async def _buy(user_id: str, key: str = "key-0001", sequence: int = 1):
    await save_billing_clock(user_id, PERIOD)
    return await buy_reset_with_credits(
        user_id,
        key,
        tier=SubscriptionTier.PRO,
        price_credits=PRICE,
        week_start=START,
        week_end=WEEK_END,
        sequence=sequence,
        now=NOW,
    )


async def _balance(user_id: str) -> int:
    return await UserCredit().get_credits(user_id)


async def _charges(user_id: str) -> list[CreditTransaction]:
    return await CreditTransaction.prisma().find_many(
        where={"userId": user_id, "transactionKey": {"startsWith": "USAGE-RESET-"}}
    )


async def _resets_now(user_id: str) -> tuple[int | None, int]:
    state = await get_usage_activation_state(user_id)
    return state.reset_week_start, state.reset_count


@pytest.mark.asyncio
async def test_buying_with_credits_takes_them_and_resets_the_window(
    billing_user, announced: AsyncMock
):
    await UserCredit().grant_credits(billing_user, 5_000, "test balance")

    bought = await _buy(billing_user)

    assert bought.charged and bought.balance == 3_750
    purchase = bought.purchase
    assert (purchase.status, purchase.paid_with) == ("granted", "credits")
    assert (purchase.week_start, purchase.week_end) == (START, WEEK_END)
    assert (purchase.sequence, purchase.granted_at) == (1, NOW)
    assert (purchase.price_credits, purchase.tier) == (PRICE, "PRO")
    assert await _balance(billing_user) == 3_750
    charge = (await _charges(billing_user))[0]
    assert charge.transactionKey == credit_transaction_key("key-0001")
    assert charge.amount == -PRICE
    # The usage state every limit check reads now carries the reset.
    assert await _resets_now(billing_user) == (START, 1)
    announced.assert_awaited_once_with(billing_user, START, 1)


@pytest.mark.asyncio
async def test_concurrent_purchases_with_the_same_key_charge_once(
    billing_user, monkeypatch: pytest.MonkeyPatch
):
    await UserCredit().grant_credits(billing_user, 5_000, "test balance")
    both_checked = asyncio.Barrier(2)
    check = usage_reset._still_in_window

    async def checked_together(*args):
        await check(*args)
        await asyncio.wait_for(both_checked.wait(), timeout=30)

    with monkeypatch.context() as patch:
        patch.setattr(usage_reset, "_still_in_window", checked_together)
        first, second = await asyncio.gather(_buy(billing_user), _buy(billing_user))
    replay = await _buy(billing_user)

    assert first.charged != second.charged
    assert not replay.charged
    assert first.purchase.id == second.purchase.id == replay.purchase.id
    assert await _balance(billing_user) == 3_750
    assert len(await _charges(billing_user)) == 1
    assert await _resets_now(billing_user) == (START, 1)


@pytest.mark.asyncio
async def test_a_reset_applies_only_on_its_purchased_plan(billing_user):
    await UserCredit().grant_credits(billing_user, 5_000, "test balance")
    await _buy(billing_user)

    await User.prisma().update(
        where={"id": billing_user}, data={"subscriptionTier": "MAX"}
    )
    state = await get_usage_activation_state(billing_user)
    assert state.reset_count == 0
    assert state.last_reset_sequence == 1

    bought = await buy_reset_with_credits(
        billing_user,
        "next-plan",
        tier=SubscriptionTier.MAX,
        price_credits=PRICE,
        week_start=START,
        week_end=WEEK_END,
        sequence=state.last_reset_sequence + 1,
        now=NOW,
    )
    assert bought.purchase.sequence == 2
    state = await get_usage_activation_state(billing_user)
    assert state.reset_count == 2 and state.last_reset_sequence == 2


@pytest.mark.asyncio
async def test_a_retry_after_the_balance_was_spent_gets_the_purchase_back(
    billing_user,
):
    """The first attempt took the last credits; its retry finds too few and
    must still be answered with the purchase, not with a refusal."""
    await UserCredit().grant_credits(billing_user, PRICE, "test balance")

    first = await _buy(billing_user)
    again = await _buy(billing_user)

    assert first.charged and not again.charged
    assert again.purchase.id == first.purchase.id and again.balance == 0


@pytest.mark.asyncio
async def test_too_few_credits_buy_nothing(billing_user):
    await UserCredit().grant_credits(billing_user, PRICE - 1, "test balance")

    with pytest.raises(InsufficientBalanceError):
        await _buy(billing_user)

    assert await _balance(billing_user) == PRICE - 1
    assert await _charges(billing_user) == []
    assert await find_reset_purchase(billing_user, "key-0001") is None
    assert await _resets_now(billing_user) == (None, 0)


@pytest.mark.asyncio
async def test_two_purchases_racing_for_the_same_reset_charge_once(
    billing_user, monkeypatch: pytest.MonkeyPatch
):
    """Two tabs, two keys, one limit reached: only one of them is the
    window's next reset. The other is refused and keeps its credits."""
    await UserCredit().grant_credits(billing_user, 5_000, "test balance")
    # Both must be past their last check, each believing it is the window's
    # first reset, before either charges.
    both_checked = asyncio.Barrier(2)
    check = usage_reset._still_in_window

    async def checked_together(*args):
        await check(*args)
        await asyncio.wait_for(both_checked.wait(), timeout=30)

    monkeypatch.setattr(usage_reset, "_still_in_window", checked_together)

    results = await asyncio.gather(
        _buy(billing_user, "key-tab-a"),
        _buy(billing_user, "key-tab-b"),
        return_exceptions=True,
    )

    refused = [r for r in results if isinstance(r, UniqueViolationError)]
    assert len(refused) == 1
    assert await _balance(billing_user) == 3_750
    assert len(await _charges(billing_user)) == 1
    assert await _resets_now(billing_user) == (START, 1)


@pytest.mark.asyncio
async def test_a_second_reset_in_the_same_window_counts_as_the_second(billing_user):
    await UserCredit().grant_credits(billing_user, 5_000, "test balance")

    await _buy(billing_user, "key-first")
    second = await _buy(billing_user, "key-second", sequence=2)

    assert second.charged and second.purchase.sequence == 2
    assert await _balance(billing_user) == 2_500
    assert await _resets_now(billing_user) == (START, 2)
    latest = await list_reset_purchases(billing_user)
    assert [p.sequence for p in latest] == [2, 1]


@pytest.mark.asyncio
async def test_only_the_latest_windows_resets_are_in_the_state(billing_user):
    await UserCredit().grant_credits(billing_user, 5_000, "test balance")
    await _buy(billing_user, "key-this-week")
    assert (await _resets_now(billing_user)) == (START, 1)
    await buy_reset_with_credits(
        billing_user,
        "key-next-week",
        tier=SubscriptionTier.PRO,
        price_credits=PRICE,
        week_start=WEEK_END,
        week_end=WEEK_END + 7 * DAY + 12 * 3600,
        sequence=1,
        now=WEEK_END + 60,
    )

    assert await _resets_now(billing_user) == (WEEK_END, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "price,week_end,sequence",
    [(0, WEEK_END, 1), (PRICE, START, 1), (PRICE, WEEK_END, 0)],
)
async def test_a_reset_needs_a_price_a_window_and_a_number(
    billing_user, price: int, week_end: int, sequence: int
):
    with pytest.raises(ValueError):
        await buy_reset_with_credits(
            billing_user,
            "key-0001",
            tier=SubscriptionTier.PRO,
            price_credits=price,
            week_start=START,
            week_end=week_end,
            sequence=sequence,
            now=NOW,
        )


class Stripe:
    """Stripe's side of a Checkout: the sessions opened, and what Stripe
    says about each when asked."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.sessions: dict[str, dict] = {}
        self.created: list[dict] = []
        self.both_creating: asyncio.Barrier | None = None
        self.all_reading: asyncio.Barrier | None = None
        self.events = MagicMock()
        monkeypatch.setattr(usage_reset_card, "stripe_call", self._call)
        monkeypatch.setattr(
            usage_reset_card,
            "existing_card_reset_customer",
            AsyncMock(return_value="cus_test"),
        )

    async def _call(self, function, *args, **kwargs):
        if function.__name__ == "expire_async":
            if self.sessions[args[0]]["status"] != "open":
                raise stripe.InvalidRequestError("not open", param=None)
            self.expires(args[0])
            return self.sessions[args[0]]
        if args:
            if self.all_reading is not None:
                await asyncio.wait_for(self.all_reading.wait(), timeout=30)
            return self.sessions[args[0]]
        if self.both_creating is not None:
            # Hold each request at Stripe until the other has arrived too.
            await asyncio.wait_for(self.both_creating.wait(), timeout=30)
        session = {
            "id": f"cs_test_{uuid4().hex}",
            "url": f"https://checkout.stripe.test/{len(self.created)}",
            "status": "open",
            "mode": kwargs["mode"],
            "payment_status": "unpaid",
            "metadata": kwargs["metadata"],
            "amount_subtotal": kwargs["line_items"][0]["price_data"]["unit_amount"],
            "payment_intent": None,
        }
        self.created.append(kwargs)
        self.sessions[session["id"]] = session
        return _Session(session)

    def pays(self, session_id: str) -> None:
        self.sessions[session_id].update(
            status="complete",
            payment_status="paid",
            payment_intent=f"pi_test_{uuid4().hex}",
        )

    def expires(self, session_id: str) -> None:
        self.sessions[session_id].update(status="expired", url=None)


class _Session(dict):
    @property
    def id(self) -> str:
        return self["id"]

    @property
    def url(self) -> str | None:
        return self["url"]


@pytest.fixture
def stripe_side(monkeypatch: pytest.MonkeyPatch) -> Stripe:
    monkeypatch.setattr(usage_reset_card, "announce_reset", AsyncMock())
    side = Stripe(monkeypatch)
    side.events = MagicMock()
    monkeypatch.setattr(usage_reset_card.posthog_client, "capture", side.events)
    return side


async def _grant_checkout(session_id: str, now: int, *, user_id: str | None = None):
    grant, _ = await card_reset_outcome(session_id, now, user_id=user_id)
    return grant


async def _open(user_id: str, key: str = "key-card-1", now: int = NOW):
    return await start_card_reset(
        user_id, key, tier=SubscriptionTier.PRO, price_credits=PRICE, now=now
    )


@pytest.mark.asyncio
async def test_opening_a_checkout_grants_nothing(billing_user, stripe_side: Stripe):
    await save_billing_clock(billing_user, PERIOD)

    checkout = await _open(billing_user)

    assert checkout.url == "https://checkout.stripe.test/0"
    assert (checkout.purchase.status, checkout.purchase.paid_with) == (
        "pending",
        "card",
    )
    assert checkout.purchase.week_start is None
    assert await _resets_now(billing_user) == (None, 0)
    asked = stripe_side.created[0]
    # The whole price, by card, for this user and this purchase only.
    assert asked["mode"] == "payment" and asked["payment_method_types"] == ["card"]
    assert asked["line_items"][0]["price_data"]["unit_amount"] == PRICE
    assert asked["line_items"][0]["quantity"] == 1
    assert asked["metadata"]["user_id"] == billing_user
    assert asked["metadata"]["purchase_key"] == "key-card-1"
    assert asked["customer"] == "cus_test"
    # It can only be paid while the weekly window it was opened in lasts.
    assert asked["expires_at"] == NOW + usage_reset_card.CHECKOUT_LIFETIME_SECONDS
    assert "session_id={CHECKOUT_SESSION_ID}" in asked["success_url"]


@pytest.mark.asyncio
async def test_a_closed_account_gets_no_checkout(
    billing_user, stripe_side: Stripe, monkeypatch: pytest.MonkeyPatch
):
    """Closing an account expires its open Checkouts; it must get no new one,
    also for the moments a token from before the close still works."""
    await save_billing_clock(billing_user, PERIOD)
    monkeypatch.setattr(
        account_deletion, "is_account_closed", AsyncMock(return_value=True)
    )

    with pytest.raises(HTTPException) as refused:
        await _open(billing_user)

    assert refused.value.status_code == 401
    assert stripe_side.created == []
    assert await UsageReset.prisma().count(where={"userId": billing_user}) == 0


@pytest.mark.asyncio
async def test_an_unpaid_checkout_is_never_granted(billing_user, stripe_side: Stripe):
    """Abandoned, declined, or stuck in 3-D Secure: Stripe doesn't call the
    session paid, so nothing is reset, however often it is asked about."""
    await save_billing_clock(billing_user, PERIOD)
    checkout = await _open(billing_user)
    session_id = checkout.purchase.checkout_session_id
    assert session_id

    assert await card_reset_outcome(session_id, NOW + 60) == (None, "not_paid")
    stripe_side.expires(session_id)
    assert await _grant_checkout(session_id, NOW + 3600) is None

    assert await _resets_now(billing_user) == (None, 0)
    assert (await list_reset_purchases(billing_user))[0].status == "pending"


@pytest.mark.asyncio
async def test_a_paid_checkout_is_granted_once_however_often_stripe_says_so(
    billing_user, stripe_side: Stripe
):
    await save_billing_clock(billing_user, PERIOD)
    checkout = await _open(billing_user)
    session_id = checkout.purchase.checkout_session_id
    assert session_id
    stripe_side.pays(session_id)

    # Every delivery must have read the purchase as pending and be asking
    # Stripe before any of them grants: the order in which an unconditional
    # update would grant six times.
    stripe_side.all_reading = asyncio.Barrier(6)

    grants = await asyncio.gather(
        *(_grant_checkout(session_id, NOW + 90) for _ in range(6))
    )
    stripe_side.all_reading = None
    late = await _grant_checkout(session_id, NOW + 5_000)

    assert all(grant is not None for grant in grants)
    assert sum(1 for grant in grants if grant and grant.granted_now) == 1
    assert late is not None and not late.granted_now
    purchase = late.purchase
    assert (purchase.status, purchase.sequence) == ("granted", 1)
    assert (purchase.week_start, purchase.week_end) == (START, WEEK_END)
    assert purchase.granted_at == NOW + 90
    assert (
        purchase.payment_intent_id == stripe_side.sessions[session_id]["payment_intent"]
    )
    assert await _resets_now(billing_user) == (START, 1)
    assert await UsageReset.prisma().count(where={"userId": billing_user}) == 1
    # Counted once, by the delivery that granted it.
    stripe_side.events.assert_called_once_with(
        billing_user,
        PostHogEvent.USAGE_RESET_PURCHASED,
        {"tier": "PRO", "price_credits": PRICE, "paid_with": "card"},
    )
    # No credits moved: the card paid the whole price.
    assert await _charges(billing_user) == []


@pytest.mark.asyncio
async def test_a_session_that_is_not_a_reset_or_not_the_buyers_is_ignored(
    billing_user, stripe_side: Stripe
):
    await save_billing_clock(billing_user, PERIOD)
    checkout = await _open(billing_user)
    session_id = checkout.purchase.checkout_session_id
    assert session_id
    stripe_side.pays(session_id)

    # A top-up's or a subscription's session: no purchase has it.
    assert await card_reset_outcome("cs_test_something_else", NOW) == (
        None,
        "unknown_session",
    )
    # Someone else returning with this session id.
    assert await _grant_checkout(session_id, NOW, user_id="another-user") is None
    assert await _resets_now(billing_user) == (None, 0)

    own = await _grant_checkout(session_id, NOW, user_id=billing_user)
    assert own is not None and own.granted_now


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        {"amount_subtotal": PRICE - 1},
        {"mode": "subscription"},
        {
            "metadata": {
                "usage_reset": "1",
                "user_id": "x",
                "purchase_key": "key-card-1",
            }
        },
        {"payment_status": "unpaid"},
    ],
)
async def test_a_session_that_does_not_pay_for_this_purchase_grants_nothing(
    billing_user, stripe_side: Stripe, change: dict
):
    await save_billing_clock(billing_user, PERIOD)
    checkout = await _open(billing_user)
    session_id = checkout.purchase.checkout_session_id
    assert session_id
    stripe_side.pays(session_id)
    stripe_side.sessions[session_id].update(change)

    assert await _grant_checkout(session_id, NOW) is None
    assert await _resets_now(billing_user) == (None, 0)


@pytest.mark.asyncio
async def test_a_payment_confirmed_after_the_window_ended_resets_the_new_one(
    billing_user, stripe_side: Stripe
):
    """Stripe's confirmation arrived late: the reset goes to the window the
    customer is in when it is granted, since that is when they get it."""
    await save_billing_clock(billing_user, PERIOD)
    checkout = await _open(billing_user)
    session_id = checkout.purchase.checkout_session_id
    assert session_id
    stripe_side.pays(session_id)

    grant = await _grant_checkout(session_id, WEEK_END + 120)

    assert grant is not None and grant.granted_now
    state = await get_usage_activation_state(billing_user)
    clock = clock_from_state(state, WEEK_END + 120)
    assert clock is not None and clock.windows.week_start == WEEK_END
    assert grant.purchase.week_start == WEEK_END
    assert grant.purchase.week_end == clock.windows.week_end
    assert await _resets_now(billing_user) == (WEEK_END, 1)


@pytest.mark.asyncio
async def test_late_card_payment_waits_for_a_confirmed_renewal(
    billing_user, stripe_side
):
    await save_billing_clock(billing_user, PERIOD)
    purchase_key = "late-renewal-reset"
    checkout = await _open(billing_user, purchase_key)
    session_id = checkout.purchase.checkout_session_id
    assert session_id is not None
    stripe_side.pays(session_id)
    renewed_at = PERIOD["current_period_end"]
    now = renewed_at + 120

    assert await card_reset_outcome(session_id, now) == (None, "clock_unavailable")
    pending = await find_reset_purchase(billing_user, purchase_key)
    assert pending is not None and pending.status == "pending"
    assert pending.payment_intent_id is not None and pending.sequence is None

    await save_billing_clock(
        billing_user,
        {
            **PERIOD,
            "current_period_start": renewed_at,
            "current_period_end": renewed_at + 30 * DAY,
        },
    )
    grant, reason = await card_reset_outcome(session_id, now)

    assert reason is None and grant is not None and grant.granted_now
    assert grant.purchase.week_start == renewed_at


@pytest.mark.asyncio
async def test_a_card_reset_after_a_credit_reset_is_the_windows_second(
    billing_user, stripe_side: Stripe
):
    await save_billing_clock(billing_user, PERIOD)
    await UserCredit().grant_credits(billing_user, PRICE, "test balance")
    await _buy(billing_user, "key-credits")
    checkout = await _open(billing_user)
    session_id = checkout.purchase.checkout_session_id
    assert session_id
    stripe_side.pays(session_id)

    grant = await _grant_checkout(session_id, NOW + 300)

    assert grant is not None and grant.purchase.sequence == 2
    assert await _resets_now(billing_user) == (START, 2)


@pytest.mark.asyncio
async def test_asking_again_returns_the_open_checkout_not_a_second_one(
    billing_user, stripe_side: Stripe
):
    await save_billing_clock(billing_user, PERIOD)

    first = await _open(billing_user)
    again = await _open(billing_user)

    assert again.url == first.url
    assert again.purchase.id == first.purchase.id
    assert len(stripe_side.created) == 1


@pytest.mark.asyncio
async def test_an_expired_checkout_is_replaced_on_the_same_purchase(
    billing_user, stripe_side: Stripe
):
    await save_billing_clock(billing_user, PERIOD)
    first = await _open(billing_user)
    assert first.purchase.checkout_session_id
    stripe_side.expires(first.purchase.checkout_session_id)

    again = await _open(billing_user, now=NOW + 3_600)

    assert again.url == "https://checkout.stripe.test/1"
    assert again.purchase.id == first.purchase.id
    assert again.purchase.checkout_session_id != first.purchase.checkout_session_id
    assert await UsageReset.prisma().count(where={"userId": billing_user}) == 1
    # The expired session can't grant anything any more.
    assert (
        await _grant_checkout(first.purchase.checkout_session_id, NOW + 3_700) is None
    )


@pytest.mark.asyncio
async def test_two_requests_replacing_an_expired_checkout_end_on_one_session(
    billing_user, stripe_side: Stripe
):
    """Each opens a new session, but the purchase can point at one: both
    customers-to-be are shown that one, so the other can never be paid and
    leave a payment with no purchase."""
    await save_billing_clock(billing_user, PERIOD)
    first = await _open(billing_user)
    assert first.purchase.checkout_session_id
    stripe_side.expires(first.purchase.checkout_session_id)

    # Neither may store its new session until both have seen the expired one
    # and asked Stripe for a replacement: the order that would let a naive
    # update overwrite a session a customer was already shown.
    stripe_side.both_creating = asyncio.Barrier(2)

    one, other = await asyncio.gather(
        _open(billing_user, now=NOW + 3_600), _open(billing_user, now=NOW + 3_600)
    )

    assert len(stripe_side.created) == 3

    row = await UsageReset.prisma().find_first_or_raise(where={"userId": billing_user})
    attached = stripe_side.sessions[row.stripeCheckoutSessionId or ""]
    assert one.url == other.url == attached["url"]
    assert one.purchase.checkout_session_id == row.stripeCheckoutSessionId
    assert other.purchase.checkout_session_id == row.stripeCheckoutSessionId
    # Paying it grants the reset.
    stripe_side.pays(row.stripeCheckoutSessionId or "")
    grant = await _grant_checkout(row.stripeCheckoutSessionId or "", NOW + 3_700)
    assert grant is not None and grant.granted_now


@pytest.mark.asyncio
async def test_a_checkout_that_could_still_be_paid_is_never_replaced(
    billing_user, stripe_side: Stripe
):
    """Completed but not what the purchase asked for, or in a state Stripe
    hasn't settled: no new session takes its place, so a payment on it can't
    end up without a purchase."""
    await save_billing_clock(billing_user, PERIOD)
    first = await _open(billing_user)
    session_id = first.purchase.checkout_session_id
    assert session_id
    stripe_side.sessions[session_id].update(status="complete", url=None)

    with pytest.raises(CheckoutUnsettled):
        await _open(billing_user, now=NOW + 60)

    assert len(stripe_side.created) == 1
    row = await UsageReset.prisma().find_first_or_raise(where={"userId": billing_user})
    assert (row.stripeCheckoutSessionId, row.status) == (session_id, "pending")
    # Once Stripe reports it paid, the same retry grants it.
    stripe_side.pays(session_id)
    settled = await _open(billing_user, now=NOW + 120)
    assert settled.url is None and settled.purchase.status == "granted"


@pytest.mark.asyncio
async def test_a_second_tab_is_given_the_checkout_that_is_already_open(
    billing_user, stripe_side: Stripe
):
    """Two tabs, two keys, one limit reached: one checkout, so one payment."""
    await save_billing_clock(billing_user, PERIOD)

    first = await _open(billing_user, "key-tab-a")
    second = await _open(billing_user, "key-tab-b")

    assert second.url == first.url
    assert second.purchase.id == first.purchase.id
    assert len(stripe_side.created) == 1
    assert await UsageReset.prisma().count(where={"userId": billing_user}) == 1
    # Once that one is paid or expired, a new purchase opens its own.
    assert first.purchase.checkout_session_id
    stripe_side.expires(first.purchase.checkout_session_id)
    third = await _open(billing_user, "key-tab-c")
    assert third.url != first.url and len(stripe_side.created) == 2


@pytest.mark.asyncio
async def test_an_open_checkout_at_an_old_price_is_closed_before_it_is_replaced(
    billing_user, stripe_side: Stripe
):
    """The price changed and the customer agreed to the new one: they are
    not sent to a checkout for the old price, and the old one can no longer
    be paid."""
    await save_billing_clock(billing_user, PERIOD)
    first = await _open(billing_user)
    old_session = first.purchase.checkout_session_id
    assert old_session

    again = await start_card_reset(
        billing_user,
        "key-card-1",
        tier=SubscriptionTier.PRO,
        price_credits=PRICE - 250,
        now=NOW + 60,
    )

    assert stripe_side.sessions[old_session]["status"] == "expired"
    assert again.purchase.id == first.purchase.id
    assert again.purchase.price_credits == PRICE - 250
    assert again.purchase.checkout_session_id != old_session
    assert stripe_side.created[-1]["line_items"][0]["price_data"]["unit_amount"] == (
        PRICE - 250
    )


@pytest.mark.asyncio
async def test_an_old_price_checkout_paid_at_that_moment_is_not_replaced(
    billing_user, stripe_side: Stripe, monkeypatch: pytest.MonkeyPatch
):
    """Stripe refuses to close a session that was just paid: the purchase
    keeps it, so the payment keeps its purchase."""
    await save_billing_clock(billing_user, PERIOD)
    first = await _open(billing_user)
    session_id = first.purchase.checkout_session_id
    assert session_id
    retrieve = stripe_side._call

    async def paid_just_before_closing(function, *args, **kwargs):
        if function.__name__ == "expire_async":
            stripe_side.pays(args[0])
        return await retrieve(function, *args, **kwargs)

    monkeypatch.setattr(usage_reset_card, "stripe_call", paid_just_before_closing)

    with pytest.raises(CheckoutUnsettled):
        await start_card_reset(
            billing_user,
            "key-card-1",
            tier=SubscriptionTier.PRO,
            price_credits=PRICE - 250,
            now=NOW + 60,
        )

    row = await UsageReset.prisma().find_first_or_raise(where={"userId": billing_user})
    assert row.stripeCheckoutSessionId == session_id
    grant = await _grant_checkout(session_id, NOW + 90)
    assert grant is not None and grant.granted_now


@pytest.mark.asyncio
async def test_a_checkout_paid_after_changing_plan_is_not_granted(
    billing_user, stripe_side: Stripe
):
    """A Pro-priced checkout left open, an upgrade to Max, then the payment:
    $12.50 does not buy a Max weekly limit. The purchase is closed for a refund."""
    await save_billing_clock(billing_user, PERIOD)
    checkout = await _open(billing_user)
    session_id = checkout.purchase.checkout_session_id
    assert session_id
    await User.prisma().update(
        where={"id": billing_user}, data={"subscriptionTier": "MAX"}
    )
    stripe_side.pays(session_id)

    assert await card_reset_outcome(session_id, NOW + 120) == (None, "refund_due")

    assert await _resets_now(billing_user) == (None, 0)
    closed = (await list_reset_purchases(billing_user))[0]
    assert closed.status == "refund_due"
    paid_with = stripe_side.sessions[session_id]["payment_intent"]
    assert closed.payment_intent_id == paid_with
    stripe_side.events.assert_not_called()

    # Support refunds it. The refund's webhook takes no credits and doesn't
    # ask Stripe to retry: the payment is known to have bought no credits.
    refund = stripe.Refund.construct_from(
        {"id": "re_test_plan_changed", "amount": PRICE, "payment_intent": paid_with},
        "sk_test_none",
    )
    assert await UserCredit()._find_top_up(refund) is None

    # Stripe still calls the refunded session paid. Back on the plan it was
    # priced for, nothing can grant it any more: not a webhook redelivery,
    # not the customer's return, not a retry of the purchase.
    await User.prisma().update(
        where={"id": billing_user}, data={"subscriptionTier": "PRO"}
    )
    assert await card_reset_outcome(session_id, NOW + 600) == (None, "refund_due")
    assert await card_reset_outcome(session_id, NOW + 600, user_id=billing_user) == (
        None,
        "refund_due",
    )
    with pytest.raises(CheckoutRefundDue):
        await _open(billing_user, now=NOW + 600)
    assert await _resets_now(billing_user) == (None, 0)


@pytest.mark.asyncio
async def test_credits_are_not_charged_for_a_window_the_customer_has_left(
    billing_user,
):
    """A renewal or an upgrade moved the clock between the eligibility check
    and the charge: the reset would belong to a window the limiter no
    longer reads."""
    await UserCredit().grant_credits(billing_user, 5_000, "test balance")
    await save_billing_clock(billing_user, PERIOD)

    with pytest.raises(ResetWindowChanged):
        await buy_reset_with_credits(
            billing_user,
            "key-old-window",
            tier=SubscriptionTier.PRO,
            price_credits=PRICE,
            week_start=START - 7 * DAY,
            week_end=START,
            sequence=1,
            now=NOW,
        )
    with pytest.raises(ResetWindowChanged):
        await buy_reset_with_credits(
            billing_user,
            "key-old-plan",
            tier=SubscriptionTier.MAX,
            price_credits=PRICE,
            week_start=START,
            week_end=WEEK_END,
            sequence=1,
            now=NOW,
        )

    assert await _balance(billing_user) == 5_000
    assert await _charges(billing_user) == []
    assert await _resets_now(billing_user) == (None, 0)


@pytest.mark.asyncio
async def test_a_key_credits_already_paid_for_opens_no_checkout_to_pay_again(
    billing_user, stripe_side: Stripe
):
    await save_billing_clock(billing_user, PERIOD)
    await UserCredit().grant_credits(billing_user, PRICE, "test balance")
    await _buy(billing_user, "key-both-ways")

    checkout = await _open(billing_user, "key-both-ways")

    assert checkout.url is None
    assert (checkout.purchase.status, checkout.purchase.paid_with) == (
        "granted",
        "credits",
    )
    assert stripe_side.created == []


@pytest.mark.asyncio
async def test_asking_again_after_paying_grants_instead_of_charging_again(
    billing_user, stripe_side: Stripe
):
    """The customer paid, the webhook is late, and the app retries the
    purchase: it is granted from the payment made, with no second checkout."""
    await save_billing_clock(billing_user, PERIOD)
    first = await _open(billing_user)
    assert first.purchase.checkout_session_id
    stripe_side.pays(first.purchase.checkout_session_id)

    again = await _open(billing_user, now=NOW + 30)

    assert again.url is None and again.purchase.status == "granted"
    assert len(stripe_side.created) == 1
    assert await _resets_now(billing_user) == (START, 1)
    # This path grants too, so it counts the purchase; the webhook that
    # arrives afterwards finds it granted and counts nothing more.
    stripe_side.events.assert_called_once()
    assert stripe_side.events.call_args.args[1] == PostHogEvent.USAGE_RESET_PURCHASED
    late = await _grant_checkout(first.purchase.checkout_session_id, NOW + 60)
    assert late is not None and not late.granted_now
    stripe_side.events.assert_called_once()


@pytest.mark.asyncio
async def test_a_payment_without_a_billing_clock_is_not_silently_dropped(
    billing_user, stripe_side: Stripe
):
    checkout = await _open(billing_user)
    session_id = checkout.purchase.checkout_session_id
    assert session_id
    stripe_side.pays(session_id)

    # No Stripe period is stored, but the account's own monthly clock is
    # there, so the paid reset is still granted.
    grant = await _grant_checkout(session_id, NOW)

    assert grant is not None and grant.purchase.status == "granted"


@pytest.mark.asyncio
async def test_a_refund_of_a_paid_reset_that_could_not_be_granted_yet_takes_no_credits(
    billing_user, stripe_side: Stripe, monkeypatch: pytest.MonkeyPatch
):
    """Paid, but the grant failed (here: no clock to place it on) and the
    purchase is still pending. Its payment is already known as a reset's."""
    await save_billing_clock(billing_user, PERIOD)
    checkout = await _open(billing_user)
    session_id = checkout.purchase.checkout_session_id
    assert session_id
    stripe_side.pays(session_id)
    monkeypatch.setattr(usage_reset_card, "clock_from_state", lambda *_: None)
    assert await card_reset_outcome(session_id, NOW) == (None, "clock_unavailable")

    pending = (await list_reset_purchases(billing_user))[0]
    assert pending.status == "pending" and pending.payment_intent_id
    refund = stripe.Refund.construct_from(
        {
            "id": "re_test_pending",
            "amount": PRICE,
            "payment_intent": pending.payment_intent_id,
        },
        "sk_test_none",
    )
    assert await UserCredit()._find_top_up(refund) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("reversal", ["refund", "lost_dispute"])
async def test_a_settled_reversal_blocks_new_card_resets_without_taking_credits(
    billing_user, stripe_side: Stripe, reversal: str, monkeypatch: pytest.MonkeyPatch
):
    await save_billing_clock(billing_user, PERIOD)
    credit = UserCredit()
    await credit.grant_credits(billing_user, 2_000, "test balance")
    checkout = await _open(billing_user)
    session_id = checkout.purchase.checkout_session_id
    assert session_id
    stripe_side.pays(session_id)
    grant = await _grant_checkout(session_id, NOW)
    assert grant is not None and grant.purchase.payment_intent_id
    already_open = await _open(billing_user, "already-open-key")

    fields = {
        "amount": PRICE,
        "payment_intent": grant.purchase.payment_intent_id,
    }
    if reversal == "refund":
        event = stripe.Refund.construct_from(
            {
                **fields,
                "id": "re_test_reset",
                "status": "succeeded",
                "charge": "ch_reset",
            },
            "sk_test_none",
        )
        charge = MagicMock(amount=PRICE, amount_refunded=PRICE // 2)
        monkeypatch.setattr(
            stripe.Charge, "retrieve_async", AsyncMock(return_value=charge)
        )
        await credit.deduct_credits(event)
        assert (await card_reset_outcome(session_id, NOW))[0] is not None
        charge.amount_refunded = PRICE
    else:
        event = stripe.Dispute.construct_from(
            {**fields, "id": "dp_test_reset", "status": "lost"}, "sk_test_none"
        )
    await credit.deduct_credits(event)
    await credit.deduct_credits(event)

    assert await card_reset_outcome(session_id, NOW) == (None, "payment_reversed")
    assert await _balance(billing_user) == 2_000
    assert await _resets_now(billing_user) == (START, 1)
    reversed_purchase = await find_reset_purchase(billing_user, "key-card-1")
    assert reversed_purchase is not None and reversed_purchase.status == "reversed"
    with pytest.raises(CardResetsBlocked):
        await start_card_reset(
            billing_user,
            "new-card-key",
            tier=SubscriptionTier.PRO,
            price_credits=PRICE,
            now=NOW,
        )

    open_session = already_open.purchase.checkout_session_id
    assert open_session is not None
    stripe_side.pays(open_session)
    assert await card_reset_outcome(open_session, NOW) == (None, "refund_due")
    assert await _resets_now(billing_user) == (START, 1)

    from backend.api.features.admin.rate_limit_admin_routes import (
        admin_clear_card_reset_block,
    )

    cleared = await admin_clear_card_reset_block(billing_user, "admin-user")
    assert cleared.cleared == 1
    await credit.deduct_credits(event)  # A replay does not reapply a cleared block.
    assert await card_reset_outcome(session_id, NOW) == (None, "payment_reversed")
    assert (await _open(billing_user, "new-card-key-after-admin")).url


@pytest.mark.asyncio
async def test_admin_clear_only_updates_the_users_reversed_grants(billing_user):
    other_user = str(uuid4())
    await User.prisma().create(
        data={"id": other_user, "email": f"{other_user}@example.com"}
    )
    try:
        for user_id, key, sequence in (
            (billing_user, "reversed-grant", 1),
            (billing_user, "reversed-without-grant", None),
            (other_user, "other-reversed-grant", 1),
        ):
            await UsageReset.prisma().create(
                data={
                    "userId": user_id,
                    "purchaseKey": key,
                    "tier": SubscriptionTier.PRO,
                    "priceCredits": PRICE,
                    "paidWith": "card",
                    "status": "reversed",
                    "weekStart": START if sequence is not None else None,
                    "sequence": sequence,
                }
            )

        assert await usage_reset_card.card_resets_blocked(billing_user)
        assert await usage_reset_card.clear_card_reset_block(billing_user) == 1
        assert not await usage_reset_card.card_resets_blocked(billing_user)
        assert await usage_reset_card.card_resets_blocked(other_user)
        without_grant = await find_reset_purchase(
            billing_user, "reversed-without-grant"
        )
        assert without_grant is not None and without_grant.status == "reversed"
    finally:
        await fixtures.remove_user(other_user)


@pytest.mark.asyncio
async def test_dispute_blocks_card_resets_until_won(billing_user, stripe_side):
    from backend.data import credit

    await save_billing_clock(billing_user, PERIOD)
    checkout = await _open(billing_user)
    session_id = checkout.purchase.checkout_session_id
    assert session_id is not None
    stripe_side.pays(session_id)
    grant = await _grant_checkout(session_id, NOW)
    assert grant is not None and grant.purchase.payment_intent_id is not None
    intent = grant.purchase.payment_intent_id

    def dispute(status: str) -> stripe.Dispute:
        return stripe.Dispute.construct_from(
            {
                "id": "dp_test",
                "payment_intent": intent,
                "status": status,
                "amount": PRICE,
            },
            None,
        )

    await credit.UserCredit().handle_dispute(dispute("needs_response"))
    assert await usage_reset_card.card_resets_blocked(billing_user)
    await credit.UserCredit().deduct_credits(dispute("won"))
    assert not await usage_reset_card.card_resets_blocked(billing_user)
    await credit.UserCredit().handle_dispute(dispute("needs_response"))
    assert not await usage_reset_card.card_resets_blocked(billing_user)
    assert await _resets_now(billing_user) == (START, 1)


@pytest.mark.asyncio
async def test_refund_for_erased_accounts_paid_reset_is_acknowledged(
    billing_user, stripe_side, monkeypatch
):
    from backend.data import credit

    checkout = await _open(billing_user)
    session_id = checkout.purchase.checkout_session_id
    assert session_id is not None
    stripe_side.pays(session_id)
    grant = await _grant_checkout(session_id, NOW)
    assert grant is not None and grant.purchase.payment_intent_id is not None
    intent = grant.purchase.payment_intent_id

    await User.prisma().delete(where={"id": billing_user})
    try:
        assert await card_reset_outcome(session_id, NOW) == (None, "unknown_session")
        monkeypatch.setattr(
            credit,
            "stripe_call",
            AsyncMock(
                return_value=stripe.Charge.construct_from(
                    {"amount": PRICE, "amount_refunded": PRICE}, None
                )
            ),
        )
        refund = stripe.Refund.construct_from(
            {
                "id": "re_test",
                "charge": "ch_test",
                "payment_intent": intent,
                "status": "succeeded",
                "amount": PRICE,
            },
            None,
        )
        await credit.UserCredit().deduct_credits(refund)

        row = await UsageReset.prisma().find_unique_or_raise(
            where={"stripePaymentIntentId": intent}
        )
        assert row.userId is None and row.status == "reversed"
    finally:
        await UsageReset.prisma().delete_many(where={"stripePaymentIntentId": intent})
