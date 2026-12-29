"""An invoice's payments, read in either API shape: why Stripe could not
collect it, and whether a payment is still settling."""

from unittest.mock import AsyncMock, call

import pytest
import stripe

from backend.data import stripe_invoice_payments
from backend.data.stripe_invoice_payments import (
    PaymentFailure,
    paid_by_stripe_collection,
    paid_outside_stripe,
    payment_failure,
    payment_in_progress,
)

_EXPAND = ["latest_charge", "payment_method"]
_PREPAID_VISA = {
    "type": "card",
    "card": {"brand": "visa", "funding": "prepaid", "country": "IN"},
}


def _declined(payment_intent_id: str = "pi_1", latest_charge: str = "ch_1") -> dict:
    """A PaymentIntent the bank declined, as Stripe returns it expanded: the
    declined card moves onto the error."""
    return {
        "id": payment_intent_id,
        "status": "requires_payment_method",
        "payment_method": None,
        "last_payment_error": {
            "type": "card_error",
            "code": "card_declined",
            "decline_code": "insufficient_funds",
            "advice_code": "try_again_later",
            "charge": "ch_1",
            "payment_method": _PREPAID_VISA,
        },
        "latest_charge": {
            "id": latest_charge,
            "outcome": {"type": "issuer_declined", "advice_code": "try_again_later"},
        },
    }


_INSUFFICIENT_FUNDS = PaymentFailure(
    failure_reason="insufficient_funds",
    failure_code="card_declined",
    decline_code="insufficient_funds",
    advice_code="try_again_later",
    outcome_type="issuer_declined",
    payment_method_type="card",
    card_brand="visa",
    card_funding="prepaid",
    card_country="IN",
)


@pytest.fixture
def payment_intents(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    retrieve = AsyncMock(return_value=_declined())
    monkeypatch.setattr(stripe.PaymentIntent, "retrieve_async", retrieve)
    return retrieve


@pytest.mark.asyncio
async def test_a_decline_gives_the_bank_reason_outcome_and_card(payment_intents):
    failure = await payment_failure({"id": "in_1", "payment_intent": "pi_1"})

    assert failure == _INSUFFICIENT_FUNDS
    payment_intents.assert_awaited_once_with("pi_1", expand=_EXPAND)


@pytest.mark.asyncio
async def test_a_basil_invoice_is_read_through_its_open_payment(payment_intents):
    invoice = {
        "id": "in_1",
        "payments": {
            "data": [
                {
                    "status": "canceled",
                    "payment": {"type": "payment_intent", "payment_intent": "pi_0"},
                },
                {
                    "status": "open",
                    "payment": {"type": "payment_intent", "payment_intent": "pi_1"},
                },
            ]
        },
    }

    assert await payment_failure(invoice) == _INSUFFICIENT_FUNDS
    payment_intents.assert_awaited_once_with("pi_1", expand=_EXPAND)


@pytest.mark.asyncio
async def test_a_payment_that_records_no_failure_is_passed_over(payment_intents):
    payment_intents.side_effect = [
        {"id": "pi_0", "status": "requires_payment_method", "last_payment_error": None},
        _declined(),
    ]
    invoice = {
        "id": "in_1",
        "payments": {
            "data": [
                {
                    "status": "open",
                    "payment": {"type": "payment_intent", "payment_intent": "pi_0"},
                },
                {
                    "status": "open",
                    "payment": {"type": "payment_intent", "payment_intent": "pi_1"},
                },
            ]
        },
    }

    assert await payment_failure(invoice) == _INSUFFICIENT_FUNDS
    assert payment_intents.await_args_list == [
        call("pi_0", expand=_EXPAND),
        call("pi_1", expand=_EXPAND),
    ]


@pytest.mark.asyncio
async def test_a_webhook_invoice_without_its_payments_is_fetched_again(
    payment_intents, monkeypatch: pytest.MonkeyPatch
):
    """A basil webhook payload has neither ``payment_intent`` nor expanded
    ``payments``; the invoice is fetched again at the SDK's version."""
    monkeypatch.setattr(stripe, "api_version", "2025-02-24.acacia")
    retrieve_invoice = AsyncMock(return_value={"id": "in_1", "payment_intent": "pi_1"})
    monkeypatch.setattr(stripe.Invoice, "retrieve_async", retrieve_invoice)

    assert await payment_failure({"id": "in_1"}) == _INSUFFICIENT_FUNDS
    retrieve_invoice.assert_awaited_once_with("in_1")


@pytest.mark.asyncio
async def test_a_bank_asking_for_3d_secure_is_authentication_required(
    payment_intents,
):
    payment_intents.return_value = {
        "id": "pi_1",
        "status": "requires_action",
        "last_payment_error": None,
        "payment_method": _PREPAID_VISA,
        "latest_charge": None,
    }

    assert await payment_failure({"id": "in_1", "payment_intent": "pi_1"}) == (
        PaymentFailure(
            failure_reason="authentication_required",
            payment_method_type="card",
            card_brand="visa",
            card_funding="prepaid",
            card_country="IN",
        )
    )


@pytest.mark.asyncio
async def test_the_card_is_the_declined_one_not_one_attached_since(payment_intents):
    payment_intents.return_value = _declined() | {
        "payment_method": {
            "type": "card",
            "card": {"brand": "mastercard", "funding": "credit", "country": "US"},
        }
    }

    failure = await payment_failure({"id": "in_1", "payment_intent": "pi_1"})

    assert failure == _INSUFFICIENT_FUNDS


@pytest.mark.asyncio
async def test_an_earlier_attempts_charge_lends_no_outcome(payment_intents):
    payment_intents.return_value = _declined(latest_charge="ch_0")

    failure = await payment_failure({"id": "in_1", "payment_intent": "pi_1"})

    assert failure is not None
    assert failure.outcome_type is None
    assert failure.decline_code == "insufficient_funds"


@pytest.mark.parametrize(
    "latest_charge, advice_code", [("ch_1", "try_again_later"), ("ch_0", None)]
)
def test_an_error_without_advice_takes_the_failed_charges(latest_charge, advice_code):
    payment_intent = _declined(latest_charge=latest_charge)
    del payment_intent["last_payment_error"]["advice_code"]

    failure = stripe_invoice_payments._failure_of(payment_intent)

    assert failure is not None
    assert failure.advice_code == advice_code


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invoice, payment_intent",
    [
        ({"id": "in_1", "payment_intent": None}, None),
        ({"id": "in_1", "payment_intent": "pi_1"}, {"status": "succeeded"}),
        ({"id": "in_1", "payment_intent": "pi_1"}, {"status": "processing"}),
    ],
)
async def test_no_recorded_failure_is_none(payment_intents, invoice, payment_intent):
    payment_intents.return_value = payment_intent

    assert await payment_failure(invoice) is None
    assert payment_intents.await_count == int(payment_intent is not None)


@pytest.mark.parametrize(
    "error, status, reason",
    [
        (
            {"code": "card_declined", "decline_code": "do_not_honor"},
            "requires_payment_method",
            "do_not_honor",
        ),
        ({"code": "expired_card"}, "requires_payment_method", "expired_card"),
        (
            {"code": "authentication_required"},
            "requires_payment_method",
            "authentication_required",
        ),
        ({"message": "An error occurred."}, "requires_payment_method", "unknown"),
    ],
)
def test_the_reason_is_the_most_specific_code_stripe_gave(error, status, reason):
    failure = stripe_invoice_payments._failure_of(
        {"status": status, "last_payment_error": error}
    )

    assert failure is not None
    assert failure.failure_reason == reason


def _payment(kind: str) -> dict:
    return {"status": "paid", "payment": {"type": kind, kind: "id_1"}}


def _basil_invoice(*payments: tuple[str, str]) -> dict:
    """An invoice in the basil shape, from (status, PaymentIntent id) pairs."""
    return {
        "id": "in_1",
        "payments": {
            "data": [
                {
                    "status": status,
                    "payment": {"type": "payment_intent", "payment_intent": pi_id},
                }
                for status, pi_id in payments
            ]
        },
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invoice",
    [
        {"id": "in_1", "payment_intent": "pi_1"},
        _basil_invoice(("canceled", "pi_0"), ("open", "pi_1")),
    ],
)
@pytest.mark.parametrize(
    "status, in_progress",
    [("processing", True), ("requires_payment_method", False)],
)
async def test_a_payment_is_in_progress_while_its_payment_intent_processes(
    payment_intents, invoice, status, in_progress
):
    payment_intents.return_value = {"id": "pi_1", "status": status}

    assert await payment_in_progress(invoice) is in_progress
    payment_intents.assert_awaited_once_with("pi_1")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invoice",
    [{"id": "in_1", "payment_intent": None}, _basil_invoice(("canceled", "pi_0"))],
)
async def test_an_invoice_with_no_live_payment_has_none_in_progress(
    payment_intents, invoice
):
    assert await payment_in_progress(invoice) is False
    payment_intents.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_invoice_that_names_no_payment_counts_as_in_progress(
    payment_intents, monkeypatch: pytest.MonkeyPatch
):
    """Fetched again, the invoice still carries neither shape. The caller then
    only cuts access and leaves the invoice for Stripe to settle."""
    monkeypatch.setattr(stripe, "api_version", "2025-03-31.basil")
    retrieve_invoice = AsyncMock(return_value={"id": "in_1"})
    monkeypatch.setattr(stripe.Invoice, "retrieve_async", retrieve_invoice)

    assert await payment_in_progress({"id": "in_1"}) is True
    retrieve_invoice.assert_awaited_once_with("in_1", expand=["payments"])
    payment_intents.assert_not_awaited()


@pytest.mark.parametrize(
    "invoice,outside",
    [
        ({"paid_out_of_band": True}, True),
        ({"paid_out_of_band": False}, False),
        ({"payments": {"data": [_payment("payment_intent")]}}, False),
        ({"payments": {"data": [_payment("payment_record")]}}, True),
        # It does not say, so the wallet's own record has to.
        ({}, False),
        ({"payments": {"data": []}}, False),
        # A credit note covered it: Stripe marks it paid and cancels the payment.
        (_basil_invoice(("canceled", "pi_1")), False),
    ],
    ids=[
        "acacia-yes",
        "acacia-no",
        "card",
        "recorded",
        "not-expanded",
        "no-payment",
        "credited",
    ],
)
def test_an_invoice_paid_outside_stripe_is_told_apart_in_either_shape(invoice, outside):
    assert paid_outside_stripe({"id": "in_1", "status": "paid", **invoice}) is outside


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payments, collected",
    [
        ([_payment("payment_intent")], True),
        ([_payment("payment_record")], False),
        ([], True),
        (_basil_invoice(("canceled", "pi_1"))["payments"]["data"], True),
    ],
    ids=["card", "recorded", "nothing-to-pay", "credited"],
)
async def test_only_a_payment_recorded_outside_stripe_was_not_settled_in_it(
    payments, collected
):
    """A wallet debit is refunded unless its own out-of-band payment is what
    settled the invoice, so an invoice a credit note covered must not look
    like one the wallet paid. The same invoices read this way before basil."""
    invoice = {"id": "in_1", "status": "paid", "payments": {"data": payments}}
    assert await paid_by_stripe_collection(invoice) is collected
