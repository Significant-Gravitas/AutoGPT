"""Turning a Stripe subscription payload into the plan slots the billing
emails are written from.

Every sentence in those emails is assembled from these values — "this month's
renewal" vs "this year's renewal", the plan name, the amount — so getting them
from Stripe rather than from our own copy is what keeps the copy honest.
"""

import logging
from datetime import datetime, timezone
from typing import Literal

import stripe
from prisma.enums import SubscriptionTier

from backend.data.credit import build_price_to_tier_map
from backend.data.notifications import CardDetails, SubscriptionPlan
from backend.data.stripe_client import stripe_call, stripe_dict
from backend.data.subscription_activation_evidence import line_price
from backend.notifications.stripe_payloads import StripeInvoice
from backend.util.logging import TruncatedLogger

logger = TruncatedLogger(logging.getLogger(__name__), prefix="[Lifecycle]")

_ZERO_DECIMAL_CURRENCIES = {
    "bif",
    "clp",
    "djf",
    "gnf",
    "jpy",
    "kmf",
    "krw",
    "mga",
    "pyg",
    "rwf",
    "ugx",
    "vnd",
    "vuv",
    "xaf",
    "xof",
    "xpf",
}


async def plan_from_subscription(subscription: dict) -> SubscriptionPlan:
    """Read the plan the customer is actually on out of a Stripe subscription."""
    price = _first_price(subscription)
    cycle = _cycle(price)
    name = await _tier_name(price.get("id"))
    return SubscriptionPlan(
        name=name,
        cycle=cycle,
        cycle_noun="month" if cycle == "monthly" else "year",
        label=f"{name} · {cycle}",
        price_display=f"{format_amount(price.get('unit_amount'), price.get('currency', 'usd'))} / {'month' if cycle == 'monthly' else 'year'}",
    )


async def plan_from_invoice(invoice: dict) -> SubscriptionPlan:
    """Same, from the invoice shape the payment events carry."""
    price = await _invoice_price(invoice)
    cycle = _cycle(price)
    name = await _tier_name(price.get("id"))
    return SubscriptionPlan(
        name=name,
        cycle=cycle,
        cycle_noun="month" if cycle == "monthly" else "year",
        label=f"{name} · {cycle}",
        price_display=f"{format_amount(price.get('unit_amount'), price.get('currency', 'usd'))} / {'month' if cycle == 'monthly' else 'year'}",
    )


async def tier_and_cycle_from_subscription(
    subscription: dict,
) -> tuple[str | None, Literal["monthly", "yearly"]]:
    """The tier key (``PRO``) and cycle, in the form analytics reports them."""
    price = _first_price(subscription)
    tier = await _tier(price.get("id"))
    return (tier.value if tier else None), _cycle(price)


def card_from_invoice(invoice: dict) -> CardDetails:
    """Card brand and last four for the "Card ···· 4242" row.

    Falls back to neutral wording rather than inventing digits — and, because
    it reads through `StripeInvoice`, never raises on an unexpanded webhook
    payload where the nested objects are ID strings.
    """
    card = StripeInvoice.parse(invoice).card
    return CardDetails(
        brand=str((card.brand if card else None) or "Card").title(),
        last4=str((card.last4 if card else None) or "••••"),
    )


def format_amount(minor_units: int | None, currency: str) -> str:
    """Stripe amounts are in the currency's minor unit, except where they
    aren't."""
    if minor_units is None:
        return "Not available"
    symbol = currency_symbol(currency)
    if currency.lower() in _ZERO_DECIMAL_CURRENCIES:
        return f"{symbol}{minor_units:,}"
    return f"{symbol}{minor_units / 100:,.2f}"


def currency_symbol(currency: str) -> str:
    return {"usd": "$", "eur": "€", "gbp": "£"}.get(currency.lower(), "")


def format_date(timestamp: int | None) -> str:
    """The one fact these emails exist to state, so it is never relative."""
    if not timestamp:
        return "Not available"
    moment = datetime.fromtimestamp(timestamp, tz=timezone.utc)
    return f"{moment.day} {moment.strftime('%b %Y')}"


async def _invoice_price(invoice: dict) -> dict:
    """The price of the invoice's first line. Since Stripe API 2025-03-31.basil
    a line carries only the price's id."""
    lines = (invoice.get("lines") or {}).get("data") or []
    if not lines:
        return {}
    if price := lines[0].get("price"):
        return price
    price_id = line_price(lines[0])
    if not price_id:
        return {}
    return stripe_dict(await stripe_call(stripe.Price.retrieve_async, price_id))


def _first_price(subscription: dict) -> dict:
    items = (subscription.get("items") or {}).get("data") or []
    return (items[0].get("price") or {}) if items else {}


def _cycle(price: dict) -> Literal["monthly", "yearly"]:
    interval = ((price.get("recurring") or {}).get("interval")) or "month"
    return "yearly" if interval == "year" else "monthly"


async def _tier_name(price_id: str | None) -> str:
    tier = await _tier(price_id)
    return tier.value.title() if tier else "AutoGPT"


async def _tier(price_id: str | None) -> SubscriptionTier | None:
    if not price_id:
        return None
    try:
        return (await build_price_to_tier_map()).get(price_id)
    except Exception:
        logger.warning(f"Could not resolve tier for price {price_id}", exc_info=True)
        return None
