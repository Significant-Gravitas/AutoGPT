"""A top-up named by a request key charges at most once for that request."""

from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.data.credit import UserCredit


def _card(pm_id: str) -> MagicMock:
    card = MagicMock()
    card.id = pm_id
    return card


def _succeeded(intent_id: str) -> MagicMock:
    intent = MagicMock()
    intent.status = "succeeded"
    intent.id = intent_id
    intent.amount = 500
    intent.currency = "usd"
    return intent


@contextmanager
def _ledger(credit: UserCredit, *, already_credited: bool, card_id: str = "pm_1"):
    with (
        patch(
            "backend.data.credit._top_up_credited_for_request",
            new_callable=AsyncMock,
            return_value=already_credited,
        ) as credited,
        patch(
            "backend.data.credit._pending_top_up_for_request",
            new_callable=AsyncMock,
            return_value=None,
        ),
        patch.object(
            credit,
            "_add_transaction",
            new_callable=AsyncMock,
            return_value=(0, "tx_pending"),
        ) as add,
        patch.object(
            credit,
            "_enable_transaction",
            new_callable=AsyncMock,
            return_value=(500, "pi_ok"),
        ) as enable,
        patch(
            "backend.data.credit.get_stripe_customer_id",
            new_callable=AsyncMock,
            return_value="cus_123",
        ),
        patch(
            "backend.data.credit.stripe.PaymentMethod.list_async",
            new_callable=AsyncMock,
            return_value=[_card(card_id)],
        ),
        patch(
            "backend.data.credit.stripe.PaymentIntent.create_async",
            new_callable=AsyncMock,
            return_value=_succeeded("pi_ok"),
        ) as payment_intent,
        patch("backend.data.credit._track_billing_event"),
    ):
        yield credited, add, enable, payment_intent


@pytest.mark.asyncio
async def test_a_request_already_credited_is_not_charged_again():
    credit = UserCredit()
    with _ledger(credit, already_credited=True) as (credited, add, _, intent):
        await credit.top_up_credits("user-1", 500, idempotency_key="click-1")

    credited.assert_awaited_once_with("user-1", "click-1", 500)
    add.assert_not_awaited()
    intent.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_new_request_charges_under_its_key():
    credit = UserCredit()
    with _ledger(credit, already_credited=False) as (_, add, _, intent):
        await credit.top_up_credits("user-1", 500, idempotency_key="click-1")

    assert add.await_args.kwargs["metadata"].data["idempotency_key"] == "click-1"
    stripe_key = intent.await_args.kwargs["idempotency_key"]
    assert stripe_key.startswith("top-up-")


@pytest.mark.asyncio
async def test_separate_requests_get_separate_stripe_keys_within_stripes_limit():
    credit = UserCredit()
    long_user = "u" * 36
    # Stripe's ids run to about 27 characters.
    card_id = "pm_" + "x" * 24
    with _ledger(credit, already_credited=False, card_id=card_id) as (
        _,
        _,
        _,
        intent,
    ):
        await credit.top_up_credits(long_user, 500, idempotency_key="a" * 200)
        await credit.top_up_credits(long_user, 500, idempotency_key="b" * 200)

    first, second = (c.kwargs["idempotency_key"] for c in intent.await_args_list)
    assert first != second
    # Stripe refuses idempotency keys longer than 255 characters.
    assert len(first) <= 255 and len(second) <= 255


@pytest.mark.asyncio
async def test_a_top_up_without_a_key_charges_as_before():
    credit = UserCredit()
    with _ledger(credit, already_credited=False) as (credited, _, _, intent):
        await credit.top_up_credits("user-1", 500)

    credited.assert_not_awaited()
    assert "idempotency_key" not in intent.await_args.kwargs
