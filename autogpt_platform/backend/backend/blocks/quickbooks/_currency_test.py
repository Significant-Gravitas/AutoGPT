"""The currency an invoice is created in, against a mocked HTTP layer.

Shapes follow what a sandbox company with multicurrency on answered on
2026-12-19 (home currency USD, EUR added at 1.06735)."""

from unittest.mock import AsyncMock, Mock, patch

import pytest

from backend.blocks.quickbooks._api import QuickBooksClient
from backend.blocks.quickbooks._config import TEST_CREDENTIALS
from backend.blocks.quickbooks._currency import invoice_currency
from backend.blocks.quickbooks.invoices import QuickBooksCreateInvoiceBlock
from backend.util import json

SANDBOX = "https://sandbox-quickbooks.api.intuit.com/v3/company/9341453050298464"
RATE = {
    "ExchangeRate": {
        "SourceCurrencyCode": "EUR",
        "TargetCurrencyCode": "USD",
        "Rate": 1.06735,
        "AsOfDate": "2026-12-18",
    },
    "time": "2026-12-18T19:12:00-08:00",
}


def _response(body: object) -> Mock:
    response = Mock(ok=True, status=200)
    response.content = json.dumps(body).encode()
    response.json.return_value = body
    return response


def _prefs(multicurrency: bool) -> dict:
    currency = {"MultiCurrencyEnabled": multicurrency, "HomeCurrency": {"value": "USD"}}
    return {"Preferences": {"CurrencyPrefs": currency}, "time": "x"}


def _customer(currency: str) -> dict:
    return {
        "Customer": {
            "Id": "58",
            "DisplayName": "Café Lumière",
            "CurrencyRef": {"value": currency},
        },
        "time": "x",
    }


async def _currency_fields(*replies: object) -> tuple[dict, list]:
    http = Mock()
    http.request = AsyncMock(side_effect=[_response(reply) for reply in replies])
    with patch.object(QuickBooksClient, "raw_requests", return_value=http):
        fields = await invoice_currency(QuickBooksClient(TEST_CREDENTIALS), "58")
    return fields, http.request.await_args_list


async def test_a_company_with_one_currency_gets_no_currency_fields():
    fields, calls = await _currency_fields(_prefs(multicurrency=False))

    assert fields == {}
    assert [call.args for call in calls] == [("GET", f"{SANDBOX}/preferences")]


async def test_a_home_currency_customer_names_the_currency_and_no_rate():
    fields, calls = await _currency_fields(_prefs(multicurrency=True), _customer("USD"))

    assert fields == {"CurrencyRef": {"value": "USD"}}
    assert [call.args[1] for call in calls] == [
        f"{SANDBOX}/preferences",
        f"{SANDBOX}/customer/58",
    ]


async def test_a_foreign_currency_customer_gets_its_currency_at_todays_rate():
    fields, calls = await _currency_fields(
        _prefs(multicurrency=True), _customer("EUR"), RATE
    )

    assert fields == {"CurrencyRef": {"value": "EUR"}, "ExchangeRate": 1.06735}
    assert calls[2].args == ("GET", f"{SANDBOX}/exchangerate")
    assert calls[2].kwargs["params"] == {
        "sourcecurrencycode": "EUR",
        "minorversion": "75",
    }


async def test_with_no_rate_for_today_the_invoice_is_refused_not_booked_at_par():
    # What QuickBooks answered for a date it held no EUR rate for.
    no_rate = {"ExchangeRate": {}}

    with pytest.raises(ValueError, match="no EUR exchange rate for today"):
        await _currency_fields(_prefs(multicurrency=True), _customer("EUR"), no_rate)


async def test_creating_an_invoice_sends_its_currency_fields_in_the_one_post():
    reads, once = Mock(), Mock()
    reads.request = AsyncMock(
        side_effect=[
            _response(_prefs(multicurrency=True)),
            _response(_customer("EUR")),
            _response(RATE),
        ]
    )
    created = {"Id": "149", "CurrencyRef": {"value": "EUR"}, "ExchangeRate": 1.06735}
    once.request = AsyncMock(return_value=_response({"Invoice": created}))
    with patch.object(
        QuickBooksClient,
        "raw_requests",
        side_effect=lambda attempts=3: {3: reads, 1: once}[attempts],
    ):
        invoice = await QuickBooksCreateInvoiceBlock.create(
            TEST_CREDENTIALS, {"CustomerRef": {"value": "58"}, "Line": []}
        )

    [post] = once.request.await_args_list
    assert post.args == ("POST", f"{SANDBOX}/invoice")
    assert post.kwargs["json"] == {
        "CustomerRef": {"value": "58"},
        "Line": [],
        "CurrencyRef": {"value": "EUR"},
        "ExchangeRate": 1.06735,
    }
    assert (invoice.currency, invoice.exchange_rate) == ("EUR", 1.06735)
