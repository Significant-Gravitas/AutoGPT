"""The currency an invoice is booked in, for a company with multicurrency on.

Such a company books each transaction in its customer's currency. QuickBooks
takes that currency when CurrencyRef is left out, but it books an invoice made
through the API at an exchange rate of 1 unless the rate is sent, even when the
company holds a rate for the day (measured on a sandbox company, 2026-12-19).
That misstates every home-currency amount, so the rate is read from
QuickBooks' own exchange rates and sent with the invoice.
"""

from typing import Any

from pydantic import AliasPath, BaseModel, Field

from ._api import QuickBooksClient, QuickBooksCustomer


async def invoice_currency(
    client: QuickBooksClient, customer_id: str
) -> dict[str, Any]:
    """CurrencyRef and ExchangeRate for an invoice to this customer; nothing
    for a company with one currency."""
    prefs = _CurrencyPrefs.model_validate(await client.get("/preferences"))
    if not prefs.multicurrency:
        return {}
    customer = await client.read(QuickBooksCustomer, "Customer", customer_id)
    currency = customer.currency or prefs.home_currency
    if not currency or currency == prefs.home_currency:
        return {"CurrencyRef": {"value": currency}} if currency else {}
    reply = await client.get("/exchangerate", {"sourcecurrencycode": currency})
    rate = _ExchangeRate.model_validate(reply).rate
    if rate is None:
        raise ValueError(
            f"QuickBooks has no {currency} exchange rate for today, so this "
            f"invoice would be booked at 1 {currency} = 1 {prefs.home_currency}. "
            "Add today's rate in QuickBooks' currency settings, then try again."
        )
    return {"CurrencyRef": {"value": currency}, "ExchangeRate": rate}


class _CurrencyPrefs(BaseModel):
    multicurrency: bool = Field(
        default=False,
        validation_alias=AliasPath(
            "Preferences", "CurrencyPrefs", "MultiCurrencyEnabled"
        ),
    )
    home_currency: str = Field(
        default="",
        validation_alias=AliasPath(
            "Preferences", "CurrencyPrefs", "HomeCurrency", "value"
        ),
    )


class _ExchangeRate(BaseModel):
    # QuickBooks answers without the object when it has no rate for the day.
    rate: float | None = Field(
        default=None, gt=0, validation_alias=AliasPath("ExchangeRate", "Rate")
    )
