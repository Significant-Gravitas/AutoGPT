"""A top-up request repeated after its charge's outcome was lost, against the
real ledger and a Stripe that keeps its idempotency rule: a key returns its
first charge, and is refused when the parameters differ."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
import stripe
from prisma.enums import CreditTransactionType
from prisma.models import CreditTransaction, User, UserBalance

from backend.data import credit
from backend.data.credit import CardDeclinedError, UserCredit
from backend.data.top_up_payment import NOT_CHARGED_METADATA

pytestmark = pytest.mark.asyncio(loop_scope="session")


class StrictStripe:
    def __init__(self) -> None:
        self.payments: dict[str, stripe.PaymentIntent] = {}
        self._sent: dict[str, dict] = {}
        self.lose_next_answer = False
        self.decline = False

    async def create(self, *, idempotency_key: str, **params) -> stripe.PaymentIntent:
        if self._sent.setdefault(idempotency_key, params) != params:
            raise stripe.IdempotencyError("Keys can only be reused with the same body")
        if self.decline:
            raise stripe.CardError("Your card was declined.", None, "card_declined")
        if idempotency_key not in self.payments:
            self.payments[idempotency_key] = stripe.PaymentIntent.construct_from(
                {
                    "id": f"pi_{uuid4().hex}",
                    "status": "succeeded",
                    "amount": params["amount"],
                    "currency": params["currency"],
                    "metadata": params["metadata"],
                },
                "sk_test",
            )
        if self.lose_next_answer:
            self.lose_next_answer = False
            raise stripe.APIConnectionError("timed out")
        return self.payments[idempotency_key]


@pytest.fixture
def strict_stripe(monkeypatch: pytest.MonkeyPatch) -> StrictStripe:
    fake = StrictStripe()
    card = MagicMock(id="pm_1")
    monkeypatch.setattr(stripe.PaymentIntent, "create_async", fake.create)
    monkeypatch.setattr(
        stripe.PaymentMethod, "list_async", AsyncMock(return_value=[card])
    )
    monkeypatch.setattr(
        credit, "get_stripe_customer_id", AsyncMock(return_value="cus_1")
    )
    monkeypatch.setattr(credit, "_track_billing_event", MagicMock())
    return fake


@pytest.fixture
async def indebted_user(server) -> AsyncIterator[str]:
    """Owes $10, so one $5 refill leaves the balance under any threshold."""
    user_id = str(uuid4())
    await User.prisma().create(
        data={"id": user_id, "email": f"{user_id}@example.com", "timezone": "UTC"}
    )
    await UserBalance.prisma().create(data={"userId": user_id, "balance": -1000})
    yield user_id
    await CreditTransaction.prisma().delete_many(where={"userId": user_id})
    await UserBalance.prisma().delete_many(where={"userId": user_id})
    await User.prisma().delete(where={"id": user_id})


async def _top_up(user_id: str, key: str = "click-1", amount: int = 500) -> None:
    await UserCredit().top_up_credits(user_id, amount, idempotency_key=key)


async def _top_ups(user_id: str) -> list[CreditTransaction]:
    return await CreditTransaction.prisma().find_many(
        where={"userId": user_id, "type": CreditTransactionType.TOP_UP}
    )


async def test_a_charge_whose_answer_was_lost_holds_the_next_one_back(
    strict_stripe: StrictStripe, indebted_user: str
):
    """For as long as it may still go through; one declined outright never does."""
    wallet = UserCredit()
    strict_stripe.decline = True
    with pytest.raises(CardDeclinedError):
        await _top_up(indebted_user)
    assert not await wallet.awaits_confirmation(indebted_user)
    strict_stripe.decline = False
    strict_stripe.lose_next_answer = True
    with pytest.raises(stripe.APIConnectionError):
        await _top_up(indebted_user)
    assert await wallet.awaits_confirmation(indebted_user)

    await CreditTransaction.prisma().update_many(
        where={"userId": indebted_user},
        data={"createdAt": datetime.now(UTC) - timedelta(minutes=5)},
    )
    assert not await wallet.awaits_confirmation(indebted_user)


async def test_a_retry_after_the_reconciliation_credited_it_does_not_charge(
    strict_stripe: StrictStripe, indebted_user: str
):
    strict_stripe.lose_next_answer = True
    with pytest.raises(stripe.APIConnectionError):
        await _top_up(indebted_user)
    [payment] = strict_stripe.payments.values()
    [row] = await _top_ups(indebted_user)
    await UserCredit().activate_paid_top_up(indebted_user, row.transactionKey, payment)

    await _top_up(indebted_user)

    assert len(strict_stripe.payments) == 1
    assert len(await _top_ups(indebted_user)) == 1
    assert await UserCredit().get_credits(indebted_user) == -500


async def test_a_declined_retry_leaves_the_lost_charge_to_the_reconciliation(
    strict_stripe: StrictStripe, indebted_user: str
):
    """The first call may have charged a card, so its row isn't marked as
    charging nothing, which the reconciliation job would skip. The retry has a
    row of its own."""
    strict_stripe.lose_next_answer = True
    with pytest.raises(stripe.APIConnectionError):
        await _top_up(indebted_user)
    strict_stripe.decline = True
    with pytest.raises(CardDeclinedError):
        await _top_up(indebted_user)

    rows = sorted(await _top_ups(indebted_user), key=lambda row: row.createdAt)
    assert [row.isActive for row in rows] == [False, False]
    charged_nothing = [NOT_CHARGED_METADATA in dict(r.metadata or {}) for r in rows]
    assert charged_nothing == [False, True]


async def test_a_request_declined_outright_can_charge_when_repeated(
    strict_stripe: StrictStripe, indebted_user: str
):
    strict_stripe.decline = True
    with pytest.raises(CardDeclinedError):
        await _top_up(indebted_user)
    strict_stripe.decline = False
    await _top_up(indebted_user)

    assert len(strict_stripe.payments) == 1
    assert await UserCredit().get_credits(indebted_user) == -500


async def test_separate_requests_charge_separately(
    strict_stripe: StrictStripe, indebted_user: str
):
    await _top_up(indebted_user, "click-1")
    await _top_up(indebted_user, "click-2")

    assert len(strict_stripe.payments) == 2
    assert await UserCredit().get_credits(indebted_user) == 0
