"""Read how an invoice was paid, or why it was not, whatever Stripe API
version shaped it.

Stripe API 2025-03-31.basil removed ``paid``, ``paid_out_of_band``, ``charge``
and ``payment_intent`` from the Invoice and moved its payments to
``invoice.payments`` (InvoicePayment objects, returned only when expanded).
Webhook payloads use the endpoint's API version while our own calls use the
SDK's pinned one, so the same handler can see either shape and must never
read a missing field as "no".
"""

import logging
from typing import Any

import stripe
from pydantic import BaseModel

from backend.data.stripe_client import stripe_call, stripe_dict

logger = logging.getLogger(__name__)

_BASIL = "2025-03-31"
# InvoicePayment types Stripe collected itself, as opposed to a payment
# recorded out of band.
_COLLECTED_PAYMENT_TYPES = ("payment_intent", "charge")


class PaymentFailure(BaseModel):
    """Why Stripe could not collect an invoice. The field names are the
    ``payment_failed`` event's PostHog properties."""

    # The most specific reason Stripe gave: the bank's decline code, else
    # Stripe's error code, else ``authentication_required`` when the bank
    # asked for 3-D Secure, else ``unknown`` for an error without a code.
    failure_reason: str
    failure_code: str | None = None
    decline_code: str | None = None
    # How to proceed: ``try_again_later``, ``do_not_try_again`` or
    # ``confirm_card_data``.
    advice_code: str | None = None
    # ``issuer_declined`` (the bank), ``blocked`` (Stripe Radar) or ``invalid``.
    outcome_type: str | None = None
    payment_method_type: str | None = None
    card_brand: str | None = None
    card_funding: str | None = None
    card_country: str | None = None


async def paid_by_stripe_collection(invoice: dict) -> bool | None:
    """Whether the paid invoice was settled within Stripe (a card, a bank debit,
    or a credit note that left nothing to pay) rather than marked paid out of band.

    None when the invoice does not say, which callers must treat as unknown.
    """
    if invoice.get("status") != "paid":
        return False
    if "paid_out_of_band" not in invoice and _payments(invoice) is None:
        invoice = await _retrieve_with_payments(invoice["id"])
    if "paid_out_of_band" in invoice:
        return invoice.get("status") == "paid" and not invoice["paid_out_of_band"]
    payments = _payments(invoice)
    if payments is None:
        return None
    return not _recorded_outside_stripe(payments)


def paid_outside_stripe(invoice: dict) -> bool:
    """Whether the paid invoice, as given, says it was marked paid out of band.
    One that does not say (from basil on, without its payments) is not."""
    if "paid_out_of_band" in invoice:
        return bool(invoice["paid_out_of_band"])
    payments = _payments(invoice)
    return payments is not None and _recorded_outside_stripe(payments)


async def payment_in_progress(invoice: dict) -> bool:
    """Whether a payment on the invoice is still settling, e.g. a bank debit.

    When the invoice does not say, it answers True: the caller then only cuts
    access and leaves the subscription and invoice for Stripe to settle.
    """
    payment_intent_ids = await _payment_intent_ids(invoice)
    if payment_intent_ids is None:
        logger.error(
            f"Cannot tell whether a payment on invoice {invoice.get('id')} is"
            " processing; treating it as in progress"
        )
        return True
    for payment_intent_id in payment_intent_ids:
        payment_intent = await stripe_call(
            stripe.PaymentIntent.retrieve_async, payment_intent_id
        )
        if stripe_dict(payment_intent).get("status") == "processing":
            return True
    return False


async def payment_failure(invoice: dict) -> PaymentFailure | None:
    """Why Stripe could not collect the invoice, from the first of its
    PaymentIntents, in the order the invoice lists them, that records a
    failure; None when none does."""
    for payment_intent_id in await _payment_intent_ids(invoice) or []:
        payment_intent = await stripe_call(
            stripe.PaymentIntent.retrieve_async,
            payment_intent_id,
            expand=["latest_charge", "payment_method"],
        )
        if failure := _failure_of(stripe_dict(payment_intent)):
            return failure
    return None


def stripe_id(value: Any) -> str:
    """The id of a Stripe reference, whether it arrived as an id or expanded."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return value.get("id") or ""
    return ""


async def _payment_intent_ids(invoice: dict) -> list[str] | None:
    """The PaymentIntents collecting the invoice; None when it does not say."""
    if "payment_intent" not in invoice and _payments(invoice) is None:
        invoice = await _retrieve_with_payments(invoice["id"])
    if "payment_intent" in invoice:
        ids = [stripe_id(invoice.get("payment_intent"))]
    elif (payments := _payments(invoice)) is not None:
        ids = [
            stripe_id(_payment_source(payment).get("payment_intent"))
            for payment in payments
            if payment.get("status") != "canceled"
        ]
    else:
        return None
    return [payment_intent_id for payment_intent_id in ids if payment_intent_id]


def _failure_of(payment_intent: dict) -> PaymentFailure | None:
    """The failure a PaymentIntent records, if any.

    A decline moves the payment method from the PaymentIntent onto
    ``last_payment_error``. A bank asking for 3-D Secure may leave no error,
    only the ``requires_action`` status. ``latest_charge`` can be an earlier
    attempt's, so its outcome counts only when it is the charge that failed.
    """
    error = payment_intent.get("last_payment_error") or {}
    needs_action = payment_intent.get("status") == "requires_action"
    if not error and not needs_action:
        return None
    failed_charge = error.get("charge")
    charge = payment_intent.get("latest_charge") or {}
    outcome = (
        (charge.get("outcome") or {})
        if failed_charge and charge.get("id") == failed_charge
        else {}
    )
    method = error.get("payment_method") or payment_intent.get("payment_method") or {}
    card = method.get("card") or {}
    return PaymentFailure(
        failure_reason=(
            error.get("decline_code")
            or error.get("code")
            or ("authentication_required" if needs_action else "unknown")
        ),
        failure_code=error.get("code"),
        decline_code=error.get("decline_code"),
        advice_code=error.get("advice_code") or outcome.get("advice_code"),
        outcome_type=outcome.get("type"),
        payment_method_type=method.get("type"),
        card_brand=card.get("brand"),
        card_funding=card.get("funding"),
        card_country=card.get("country"),
    )


async def _retrieve_with_payments(invoice_id: str) -> dict:
    """The invoice at the SDK's version, with its payments where that has them."""
    if stripe.api_version < _BASIL:
        return stripe_dict(await stripe_call(stripe.Invoice.retrieve_async, invoice_id))
    return stripe_dict(
        await stripe_call(
            stripe.Invoice.retrieve_async, invoice_id, expand=["payments"]
        )
    )


def _payments(invoice: dict) -> list[dict] | None:
    """``invoice.payments`` when the invoice carries it (basil or later, expanded)."""
    payments = invoice.get("payments")
    return payments.get("data") if payments else None


def _recorded_outside_stripe(payments: list[dict]) -> bool:
    """An invoice nobody paid, because a credit note or a discount covered it,
    has no paid payment: that is not a payment outside Stripe."""
    paid = [
        _payment_source(payment).get("type")
        for payment in payments
        if payment.get("status") == "paid"
    ]
    return bool(paid) and not any(kind in _COLLECTED_PAYMENT_TYPES for kind in paid)


def _payment_source(payment: dict) -> dict:
    return payment.get("payment") or {}
