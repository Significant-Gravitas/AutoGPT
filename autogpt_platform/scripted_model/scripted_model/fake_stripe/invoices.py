"""The invoice that charges a subscription's period, and the payment that pays it.

Stripe makes one when a subscription starts (``subscription_create``) and at
each renewal (``subscription_cycle``), and charges the subscription's card at
once. The platform grants a paid plan only on such a settled invoice, so these
carry what it checks: paid, nothing remaining, a paid-at time, and a line for
the subscription's price over the period it pays for. An invoice names its
payments only when asked to expand them (``StripeApi._expand``).
"""

from typing import Any

from . import resources
from .store import StripeObject, new_id

INVOICE_PAGE = "/stripe/invoices"


def subscription_invoice(
    subscription: StripeObject,
    billing_reason: str,
    created: int,
    *,
    describe: dict[str, str],
    public_url: str,
) -> tuple[StripeObject, tuple[StripeObject, StripeObject]]:
    """The paid invoice for the subscription's current period, and its payment:
    the payment intent, and the invoice payment that ties the two together.

    ``describe`` names each price (its product's name). The invoice has no
    number yet: ``Subscriptions.number_invoice`` gives it one as it is
    stored.
    """
    invoice_id = new_id("in")
    lines = [
        _line(item, subscription, invoice_id, describe)
        for item in subscription["items"]["data"]
    ]
    total = sum(line["amount"] for line in lines)
    payment = resources.subscription_payment(
        subscription, total, billing_reason, created
    )
    invoice = {
        "id": invoice_id,
        "object": "invoice",
        "amount_due": total,
        "amount_overpaid": 0,
        "amount_paid": total,
        "amount_paid_off_stripe": 0,
        "amount_remaining": 0,
        "amount_shipping": 0,
        "attempt_count": 1,
        "attempted": True,
        "auto_advance": False,
        "automatic_tax": {"enabled": False},
        "billing_reason": billing_reason,
        "collection_method": "charge_automatically",
        "created": created,
        "currency": subscription["currency"],
        "customer": subscription["customer"],
        "default_tax_rates": [],
        "description": None,
        "discounts": [],
        "hosted_invoice_url": f"{public_url}{INVOICE_PAGE}/{invoice_id}",
        "invoice_pdf": None,
        "issuer": {"type": "self"},
        "lines": {
            "object": "list",
            "data": lines,
            "has_more": False,
            "url": f"/v1/invoices/{invoice_id}/lines",
        },
        "livemode": False,
        "metadata": {},
        "next_payment_attempt": None,
        "number": None,
        "parent": {
            "type": "subscription_details",
            "quote_details": None,
            "subscription_details": {
                "metadata": subscription["metadata"],
                "subscription": subscription["id"],
            },
        },
        "payment_settings": {
            "default_mandate": None,
            "payment_method_options": None,
            "payment_method_types": None,
        },
        "period_end": created,
        "period_start": created,
        "post_payment_credit_notes_amount": 0,
        "pre_payment_credit_notes_amount": 0,
        "starting_balance": 0,
        "status": "paid",
        "status_transitions": {
            "finalized_at": created,
            "marked_uncollectible_at": None,
            "paid_at": created,
            "voided_at": None,
        },
        "subtotal": total,
        "total": total,
        "total_taxes": [],
    }
    return invoice, (payment, resources.invoice_payment(invoice_id, payment))


def invoice_number(customer_id: str, sequence: int) -> str:
    """Stripe numbers a customer's invoices ``<prefix>-0001``, ``-0002``..."""
    prefix = customer_id.removeprefix("cus_")[:8].upper()
    return f"{prefix}-{sequence:04d}"


def _line(
    item: dict[str, Any],
    subscription: StripeObject,
    invoice_id: str,
    describe: dict[str, str],
) -> dict[str, Any]:
    price = item["price"]
    quantity = int(item["quantity"])
    amount = int(price["unit_amount"]) * quantity
    interval = price["recurring"]["interval"]
    name = describe.get(price["id"], price["id"])
    start, end = resources.period(subscription)
    return {
        "id": new_id("il"),
        "object": "line_item",
        "amount": amount,
        "currency": price["currency"],
        "description": f"{quantity} × {name} (at {resources.money(int(price['unit_amount']), price['currency'])} / {interval})",
        "discount_amounts": [],
        "discountable": True,
        "discounts": [],
        "invoice": invoice_id,
        "livemode": False,
        "metadata": {},
        "parent": {
            "type": "subscription_item_details",
            "invoice_item_details": None,
            "subscription_item_details": {
                "invoice_item": None,
                "proration": False,
                "proration_details": {"credited_items": None},
                "subscription": subscription["id"],
                "subscription_item": item["id"],
            },
        },
        "period": {"start": start, "end": end},
        "pricing": {
            "type": "price_details",
            "price_details": {"price": price["id"], "product": price["product"]},
            "unit_amount_decimal": price["unit_amount_decimal"],
        },
        "quantity": quantity,
        "subtotal": amount,
        "taxes": [],
    }
