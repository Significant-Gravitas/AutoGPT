"""Xero client, filters, invoice body and block logic against a mocked HTTP layer."""

import asyncio
from datetime import date, datetime, timezone
from unittest.mock import AsyncMock, Mock, patch

import aiohttp
import pytest

from backend.blocks.xero._api import (
    API_URL,
    XeroAccount,
    XeroBill,
    XeroClient,
    XeroContact,
    XeroError,
    XeroInvoice,
    XeroItem,
    XeroOrganisation,
    XeroPayment,
    XeroTaxRate,
)
from backend.blocks.xero._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    TEST_TENANT_ID,
)
from backend.blocks.xero._filters import billable_params, quoted
from backend.blocks.xero.bills import XeroFindBillsBlock, XeroGetBillBlock, bill_params
from backend.blocks.xero.invoices import (
    XeroCreateInvoiceBlock,
    XeroFindInvoicesBlock,
    XeroGetInvoiceBlock,
    XeroInvoiceLineInput,
    XeroSendInvoiceBlock,
    invoice_params,
    invoice_payload,
)
from backend.blocks.xero.lookups import (
    AccountKind,
    XeroFindAccountsBlock,
    XeroFindContactsBlock,
    XeroFindItemsBlock,
    XeroFindTaxRatesBlock,
    account_params,
    contact_params,
)
from backend.blocks.xero.payments import XeroFindPaymentsBlock, payment_params
from backend.copilot.tools.utils import credential_rejection_status
from backend.data.execution import ExecutionContext
from backend.util import json
from backend.util.exceptions import BlockError, BlockExecutionError
from backend.util.request import HTTPServerError

TODAY = date(2026, 11, 28)
INVOICE_ID = "243216c5-369e-4056-ac67-05388f86dc81"
CONTACT_ID = "025867f1-d741-4d6b-b1af-9ac774b59ba7"

# Shaped as Xero answers a paged GET /Invoices (field names from its docs).
INVOICE = {
    "Type": "ACCREC",
    "InvoiceID": INVOICE_ID,
    "InvoiceNumber": "INV-0042",
    "Reference": "PO 77",
    "Contact": {"ContactID": CONTACT_ID, "Name": "City Agency"},
    "Date": "/Date(1793577600000+0000)/",
    "DateString": "2026-11-02T00:00:00",
    "DueDate": "/Date(1796169600000+0000)/",
    "DueDateString": "2026-12-02T00:00:00",
    "Status": "AUTHORISED",
    "LineAmountTypes": "Exclusive",
    "LineItems": [
        {
            "ItemCode": "PM",
            "Description": "Onsite project management",
            "Quantity": "1.0000",
            "UnitAmount": "1800.00",
            "TaxType": "OUTPUT",
            "TaxAmount": "225.00",
            "LineAmount": "1800.00",
            "AccountCode": "200",
            "LineItemID": "52208ff9-528a-4985-a9ad-b2b1d4210e38",
        }
    ],
    "SubTotal": "1800.00",
    "TotalTax": "225.00",
    "Total": "2025.00",
    "CurrencyCode": "USD",
    "CurrencyRate": "1.000000",
    "AmountDue": "2025.00",
    "AmountPaid": "0.00",
    "SentToContact": False,
}


def _response(status: int, body: object = None, headers: dict | None = None) -> Mock:
    response = Mock(ok=200 <= status < 300, status=status, headers=headers or {})
    if isinstance(body, bytes):
        response.content = body
    else:
        response.content = b"" if body is None else json.dumps(body).encode()
    response.json.return_value = body
    return response


def _client(*responses: Mock, credentials=TEST_CREDENTIALS) -> tuple[XeroClient, Mock]:
    http = Mock()
    http.request = AsyncMock(side_effect=list(responses))
    with patch.object(XeroClient, "raw_requests", return_value=http):
        return XeroClient(credentials), http


@pytest.fixture
def no_wait():
    with patch("backend.blocks.xero._api.sleep", new=AsyncMock()) as sleep:
        yield sleep


async def test_a_list_names_the_organisation_and_reads_flat_invoices():
    client, http = _client(_response(200, {"Invoices": [INVOICE]}))

    [invoice] = await client.list(XeroInvoice, "Invoices", {"page": "1"})

    call = http.request.await_args
    assert call.args == ("GET", f"{API_URL}/Invoices")
    assert call.kwargs["params"] == {"page": "1"}
    assert call.kwargs["timeout"].total == 60
    assert call.kwargs["headers"] == {
        "Authorization": "Bearer mock-xero-access-token",
        "Accept": "application/json",
        "xero-tenant-id": TEST_TENANT_ID,
    }
    assert (invoice.number, invoice.date, invoice.due_date) == (
        "INV-0042",
        "2026-11-02",
        "2026-12-02",
    )
    assert (invoice.total, invoice.amount_due, invoice.contact_name) == (
        2025.0,
        2025.0,
        "City Agency",
    )
    [line] = invoice.lines
    assert (line.item_code, line.quantity, line.unit_price, line.amount) == (
        "PM",
        1.0,
        1800.0,
        1800.0,
    )


def test_a_date_only_in_dotnet_form_reads_as_its_utc_day():
    payment = XeroPayment.model_validate(
        {"PaymentID": "x", "Date": "/Date(1455667200000+0000)/", "Amount": 500.0}
    )

    assert payment.date == "2016-02-17"


def test_a_contact_reads_its_first_phone_and_balances():
    contact = XeroContact.model_validate(
        {
            "ContactID": CONTACT_ID,
            "Name": "ABC Limited",
            "IsCustomer": "true",
            "Phones": [
                {
                    "PhoneType": "DEFAULT",
                    "PhoneNumber": "1111111",
                    "PhoneAreaCode": "04",
                },
                {"PhoneType": "FAX"},
            ],
            "Balances": {
                "AccountsReceivable": {"Outstanding": 760.0, "Overdue": 0},
                "AccountsPayable": {"Outstanding": 231.6},
            },
        }
    )

    assert (contact.phone, contact.is_customer, contact.is_supplier) == (
        "04 1111111",
        True,
        False,
    )
    assert (contact.owed_to_you, contact.you_owe) == (760.0, 231.6)


@pytest.mark.parametrize(
    "record_id",
    ["INV-0042", "../Contacts", "", "243216c5", "243216c5-369e-4056-ac67-05388f86dc8"],
)
async def test_an_id_that_is_not_a_guid_is_refused_before_any_request(record_id: str):
    client, http = _client()

    with pytest.raises(ValueError, match="looks like"):
        await client.get_one(XeroInvoice, "Invoices", record_id)

    http.request.assert_not_awaited()


async def test_a_read_of_one_record_asks_for_four_place_prices():
    client, http = _client(_response(200, {"Invoices": [INVOICE]}))

    invoice = await client.get_one(XeroInvoice, "Invoices", INVOICE_ID.upper())

    assert invoice.id == INVOICE_ID
    call = http.request.await_args
    assert call.args == ("GET", f"{API_URL}/Invoices/{INVOICE_ID}")
    assert call.kwargs["params"] == {"unitdp": "4"}


async def test_a_read_of_a_contact_asks_for_no_price_places():
    client, http = _client(_response(200, {"Contacts": [{"ContactID": CONTACT_ID}]}))

    await client.get_one(XeroContact, "Contacts", CONTACT_ID)

    assert http.request.await_args.kwargs["params"] is None


async def test_the_base_currency_is_read_from_the_organisation():
    client, http = _client(
        _response(200, {"Organisations": [{"Name": "Maple", "BaseCurrency": "GBP"}]})
    )

    assert await client.base_currency() == "GBP"
    assert http.request.await_args.args == ("GET", f"{API_URL}/Organisation")


@pytest.mark.parametrize(
    "zone, today",
    [
        # 03:00 UTC on 28 November.
        ("EASTERNSTANDARDTIME", date(2026, 11, 27)),
        ("NEWZEALANDSTANDARDTIME", date(2026, 11, 28)),
        ("Eastern Standard Time", date(2026, 11, 27)),
        ("UTC08", date(2026, 11, 27)),
        ("SOMEWHERENEW", date(2026, 11, 28)),
        ("", date(2026, 11, 28)),
    ],
)
def test_the_date_is_the_one_where_the_organisation_is(zone: str, today: date):
    organisation = XeroOrganisation.model_validate({"Timezone": zone})

    moment = datetime(2026, 11, 28, 3, tzinfo=timezone.utc)
    assert organisation.date_at(moment) == today


@pytest.mark.parametrize(
    "zone, today",
    [
        # 23:30 UTC on 28 November.
        ("WEUROPESTANDARDTIME", date(2026, 11, 29)),
        ("WAUSTRALIASTANDARDTIME", date(2026, 11, 29)),
        ("CENAUSTRALIASTANDARDTIME", date(2026, 11, 29)),
        ("CENTRALSTANDARDTIMEMEXICO", date(2026, 11, 28)),
    ],
)
def test_a_zone_whose_windows_name_has_punctuation_is_known(zone: str, today: date):
    organisation = XeroOrganisation.model_validate({"Timezone": zone})

    moment = datetime(2026, 11, 28, 23, 30, tzinfo=timezone.utc)
    assert organisation.date_at(moment) == today


@pytest.mark.parametrize("block", [XeroFindInvoicesBlock, XeroFindBillsBlock])
async def test_overdue_means_past_due_where_the_organisation_is(block):
    """At 9 in the evening in New York it is already tomorrow in UTC, and what
    is due today is not late yet."""
    evening = datetime(2026, 11, 28, 2, tzinfo=timezone.utc)
    http = Mock()
    http.request = AsyncMock(
        side_effect=[
            _response(200, {"Organisations": [{"Timezone": "EASTERNSTANDARDTIME"}]}),
            _response(200, {"Invoices": []}),
        ]
    )
    with (
        patch.object(XeroClient, "raw_requests", return_value=http),
        patch(
            "backend.blocks.xero._api.datetime",
            Mock(wraps=datetime, now=lambda tz: evening),
        ),
    ):
        await _outputs(block, status="overdue")

    assert "DueDate<DateTime(2026, 11, 27)" in (
        http.request.await_args.kwargs["params"]["where"]
    )


@pytest.mark.parametrize("block", [XeroFindInvoicesBlock, XeroFindBillsBlock])
async def test_overdue_fails_when_the_organisation_cannot_be_looked_up(block):
    """Guessing the day could call something late a day early."""
    http = Mock()
    http.request = AsyncMock(return_value=_response(403, {"Title": "Forbidden"}))
    with (
        patch.object(XeroClient, "raw_requests", return_value=http),
        pytest.raises(XeroError, match="refused this request"),
    ):
        await _outputs(block, status="overdue")

    asked = [call.args[1] for call in http.request.await_args_list]
    assert asked == [f"{API_URL}/Organisation"]


@pytest.mark.parametrize("status", ["any", "unpaid", "paid", "draft"])
async def test_other_statuses_do_not_ask_for_the_organisations_date(status: str):
    http = Mock()
    http.request = AsyncMock(return_value=_response(200, {"Invoices": []}))
    with patch.object(XeroClient, "raw_requests", return_value=http):
        await _outputs(XeroFindInvoicesBlock, status=status)

    assert http.request.await_count == 1


@pytest.mark.parametrize(
    "block, number",
    [
        (XeroFindInvoicesBlock, {"invoice_number": "INV-0042"}),
        (XeroFindBillsBlock, {"bill_number": "B-7"}),
    ],
)
async def test_a_number_is_looked_up_without_the_organisations_date(block, number):
    http = Mock()
    http.request = AsyncMock(return_value=_response(200, {"Invoices": []}))
    with patch.object(XeroClient, "raw_requests", return_value=http):
        await _outputs(block, status="overdue", **number)

    assert http.request.await_count == 1


async def test_a_read_that_finds_nothing_says_so():
    client, _ = _client(_response(200, {"Invoices": []}))

    with pytest.raises(XeroError, match="no record") as caught:
        await client.get_one(XeroInvoice, "Invoices", INVOICE_ID)

    assert caught.value.status_code == 404


async def test_a_signed_out_organisation_reaches_the_reconnect_path():
    client, _ = _client(_response(401, {"Title": "Unauthorized"}))

    with pytest.raises(XeroError, match="Connect Xero again") as caught:
        await client.list(XeroInvoice, "Invoices")

    assert credential_rejection_status(caught.value) == 401


async def test_a_validation_error_says_what_xero_said():
    exception = {
        "ErrorNumber": 10,
        "Type": "ValidationException",
        "Message": "A validation exception occurred",
        "Elements": [
            {
                "ValidationErrors": [
                    {"Message": "Email address must be valid"},
                    {"Message": "Account code '999' is not a valid code"},
                ]
            }
        ],
    }
    reply = _response(400, exception)
    client, _ = _client(reply)

    with pytest.raises(XeroError) as caught:
        await client.create_invoice({"Type": "ACCREC"})

    assert str(caught.value) == (
        "Xero error 400: Email address must be valid; Account code '999' is not "
        "a valid code"
    )
    assert (caught.value.status_code, caught.value.body) == (400, reply.content)


async def test_an_error_body_that_is_no_api_exception_is_not_quoted():
    reply = _response(400, b"echoed: Bearer secret-ish")
    client, _ = _client(reply)

    with pytest.raises(XeroError) as caught:
        await client.list(XeroInvoice, "Invoices")

    assert str(caught.value) == "Xero error 400"
    assert caught.value.body == reply.content


async def test_a_minute_limit_is_waited_out_as_xero_says(no_wait: AsyncMock):
    client, http = _client(
        _response(429, b"", {"Retry-After": "7", "X-Rate-Limit-Problem": "minute"}),
        _response(200, {"Invoices": [INVOICE]}),
    )

    invoices = await client.list(XeroInvoice, "Invoices")

    assert len(invoices) == 1
    assert http.request.await_count == 2
    no_wait.assert_awaited_once_with(7)


@pytest.mark.parametrize(
    "headers, wording",
    [
        (
            {"Retry-After": "40000", "X-Rate-Limit-Problem": "day"},
            "daily allowance of Xero API calls for this app. Try again in about "
            "11 hours",
        ),
        ({"X-Rate-Limit-Problem": "invoice-email"}, "invoice emails today"),
    ],
    ids=["daily-limit", "invoice-email-limit"],
)
async def test_a_limit_no_run_can_wait_out_fails_at_once_and_says_which(
    no_wait: AsyncMock, headers: dict, wording: str
):
    client, http = _client(_response(429, b"", headers))

    with pytest.raises(XeroError, match=wording) as caught:
        await client.list(XeroInvoice, "Invoices")

    assert caught.value.status_code == 429
    assert http.request.await_count == 1
    no_wait.assert_not_awaited()


@pytest.mark.parametrize("problem", ["concurrent", "appminute"])
async def test_a_limit_without_a_wait_is_retried_after_a_short_pause(
    no_wait: AsyncMock, problem: str
):
    client, http = _client(
        _response(429, b"", {"X-Rate-Limit-Problem": problem}),
        _response(200, {"Invoices": [INVOICE]}),
    )

    invoices = await client.list(XeroInvoice, "Invoices")

    assert len(invoices) == 1
    assert http.request.await_count == 2
    no_wait.assert_awaited_once_with(1)


async def test_too_many_calls_at_once_says_to_run_fewer(no_wait: AsyncMock):
    client, http = _client(
        *[_response(429, b"", {"X-Rate-Limit-Problem": "concurrent"})] * 3
    )

    with pytest.raises(XeroError, match="fewer Xero blocks running at once"):
        await client.list(XeroInvoice, "Invoices")

    assert http.request.await_count == 3


async def test_an_outage_is_retried_then_is_a_server_error(no_wait: AsyncMock):
    client, http = _client(
        *[_response(503, b"The Organisation is offline") for _ in range(3)]
    )

    with pytest.raises(HTTPServerError, match="offline for a moment") as caught:
        await client.list(XeroInvoice, "Invoices")

    assert caught.value.status_code == 503
    assert http.request.await_count == 3


async def test_a_new_invoice_is_put_with_a_key_xero_dedupes_a_retry_by(
    no_wait: AsyncMock,
):
    client, http = _client(
        _response(429, b"", {"Retry-After": "1"}),
        _response(200, {"Invoices": [INVOICE]}),
    )

    invoice = await client.create_invoice({"Type": "ACCREC"})

    assert invoice.id == INVOICE_ID
    first, second = http.request.await_args_list
    assert first.args == ("PUT", f"{API_URL}/Invoices")
    assert first.kwargs["json"] == {"Invoices": [{"Type": "ACCREC"}]}
    assert first.kwargs["params"] == {"unitdp": "4"}
    key = first.kwargs["headers"]["Idempotency-Key"]
    assert len(key) == 128
    assert second.kwargs["headers"]["Idempotency-Key"] == key


async def test_a_lost_reply_to_a_new_invoice_is_sent_again_with_the_same_key(
    no_wait: AsyncMock,
):
    client, http = _client(
        aiohttp.ServerDisconnectedError(),
        _response(200, {"Invoices": [INVOICE]}),
    )

    invoice = await client.create_invoice({"Type": "ACCREC"})

    assert invoice.id == INVOICE_ID
    first, second = http.request.await_args_list
    key = first.kwargs["headers"]["Idempotency-Key"]
    assert second.kwargs["headers"]["Idempotency-Key"] == key


@pytest.mark.parametrize(
    "answers, sends",
    [
        ([TimeoutError(), TimeoutError(), _response(200, {"Invoices": [INVOICE]})], 2),
        ([TimeoutError(), _response(429, b"", {"Retry-After": "60"})], 2),
    ],
    ids=["two_timeouts", "timeout_then_rate_limit"],
)
async def test_a_write_is_not_resent_once_xero_may_have_forgotten_its_key(
    no_wait: AsyncMock, answers: list, sends: int
):
    """Xero keeps a key for six minutes from the first call; a send after that
    is a new invoice."""
    client, http = _client(*answers)
    # Slow enough that two sends outlast the key.
    clock = [0.0]

    async def slow(*args, **kwargs):
        clock[0] += 300
        return await reply(*args, **kwargs)

    reply, http.request = http.request, AsyncMock(side_effect=slow)
    with (
        patch("backend.blocks.xero._api.monotonic", side_effect=lambda: clock[0]),
        pytest.raises(HTTPServerError, match="Check Find Xero Invoices"),
    ):
        await client.create_invoice({"Type": "ACCREC"})

    assert http.request.await_count == sends


async def test_a_rate_limit_after_a_lost_reply_still_says_the_invoice_may_exist(
    no_wait: AsyncMock,
):
    daily_limit = _response(429, b"", {"Retry-After": "40000"})
    client, http = _client(aiohttp.ServerDisconnectedError(), daily_limit)

    with pytest.raises(HTTPServerError, match="Check Find Xero Invoices"):
        await client.create_invoice({"Type": "ACCREC"})

    assert http.request.await_count == 2


async def test_a_new_invoice_that_xero_never_answers_may_exist(no_wait: AsyncMock):
    client, http = _client(*[TimeoutError()] * 3)

    with pytest.raises(HTTPServerError, match="Check Find Xero Invoices"):
        await client.create_invoice({"Type": "ACCREC"})

    assert http.request.await_count == 3
    keys = {
        c.kwargs["headers"]["Idempotency-Key"] for c in http.request.await_args_list
    }
    assert len(keys) == 1


@pytest.mark.parametrize(
    "write, wording",
    [
        (lambda client: client.create_invoice({"Type": "ACCREC"}), "may have created"),
        (lambda client: client.email_invoice(INVOICE_ID), "may have emailed"),
    ],
    ids=["create", "email"],
)
async def test_a_write_that_fails_on_xeros_side_is_not_resent_and_may_have_happened(
    no_wait: AsyncMock, write, wording: str
):
    """Xero keeps a keyed write's error as its answer to that key, so sending
    it again could only repeat the error."""
    client, http = _client(_response(500, {"Message": "An error occurred"}))

    with pytest.raises(HTTPServerError, match=wording) as caught:
        await write(client)

    assert caught.value.status_code == 500
    assert http.request.await_count == 1


def _garbled() -> Mock:
    response = _response(200, b"<html>")
    response.json.side_effect = ValueError("not JSON")
    return response


@pytest.mark.parametrize(
    "answer",
    [
        _garbled(),
        _response(200, {"Invoices": []}),
        _response(200, {"Invoices": [{**INVOICE, "Total": "unreadable"}]}),
        _response(200, {"Invoices": [{**INVOICE, "InvoiceID": " "}]}),
    ],
    ids=["not_json", "no_invoice", "malformed", "unusable_id"],
)
async def test_an_unusable_reply_to_a_new_invoice_says_it_may_exist(answer: Mock):
    client, http = _client(answer)

    with pytest.raises(HTTPServerError, match="Check Find Xero Invoices"):
        await client.create_invoice({"Type": "ACCREC"})

    assert http.request.await_count == 1


@pytest.mark.parametrize("digits", [30, 400])
def test_a_date_out_of_range_is_a_validation_error(digits: int):
    date = f"/Date({'9' * digits})/"
    with pytest.raises(ValueError, match="out of range"):
        XeroInvoice.model_validate({**INVOICE, "DateString": date})


@pytest.mark.parametrize(
    "call, wording",
    [
        (lambda client: client.create_invoice({"Type": "ACCREC"}), "may have created"),
        (lambda client: client.email_invoice(INVOICE_ID), "may have emailed"),
        (lambda client: client.list(XeroInvoice, "Invoices"), "redirect"),
    ],
    ids=["create", "email", "read"],
)
async def test_a_redirect_is_an_error_and_is_not_followed(call, wording: str):
    redirect = _response(307, headers={"Location": "https://example.com"})
    # aiohttp counts everything below 400 as ok.
    redirect.ok = True
    client, http = _client(redirect)

    with pytest.raises(HTTPServerError, match=wording):
        await call(client)

    assert http.request.await_args.kwargs["allow_redirects"] is False
    assert http.request.await_count == 1


async def test_a_read_whose_reply_is_lost_is_not_sent_again():
    client, http = _client(aiohttp.ServerDisconnectedError())

    with pytest.raises(aiohttp.ServerDisconnectedError):
        await client.list(XeroInvoice, "Invoices")

    assert http.request.await_count == 1


async def test_a_lost_reply_to_an_email_is_sent_again_with_the_same_key(
    no_wait: AsyncMock,
):
    """The key is what keeps the customer from getting the invoice twice."""
    client, http = _client(TimeoutError(), _response(204))

    await client.email_invoice(INVOICE_ID)

    first, second = http.request.await_args_list
    key = first.kwargs["headers"]["Idempotency-Key"]
    assert second.args == first.args
    assert second.kwargs["headers"]["Idempotency-Key"] == key


def test_overdue_without_a_date_is_refused():
    with pytest.raises(ValueError, match="today's date"):
        billable_params("ACCREC", "overdue", "", "", None, None, 10, None)


async def test_emailing_posts_an_empty_body_and_takes_no_content():
    client, http = _client(_response(204))

    assert await client.email_invoice(INVOICE_ID) is None

    call = http.request.await_args
    assert call.args == ("POST", f"{API_URL}/Invoices/{INVOICE_ID}/Email")
    assert call.kwargs["json"] == {}
    assert "Idempotency-Key" in call.kwargs["headers"]


@pytest.mark.parametrize(
    "metadata", [{}, {"tenant_id": ""}, {"tenant_id": "../connections"}]
)
def test_a_connection_without_an_organisation_asks_to_reconnect(metadata: dict):
    broken = TEST_CREDENTIALS.model_copy(update={"metadata": metadata})

    with pytest.raises(XeroError, match="Connect Xero again") as caught:
        XeroClient(broken)

    assert credential_rejection_status(caught.value) == 401


@pytest.mark.parametrize(
    "status, number, expected",
    [
        ("any", "", {}),
        ("unpaid", "", {"Statuses": "AUTHORISED"}),
        (
            "overdue",
            "",
            {"Statuses": "AUTHORISED", "extra": "DueDate<DateTime(2026, 11, 28)"},
        ),
        ("paid", "", {"Statuses": "PAID"}),
        ("draft", "", {"Statuses": "DRAFT,SUBMITTED"}),
        # A number names one document, so it is found whatever its status.
        ("unpaid", "INV-0042", {"InvoiceNumbers": "INV-0042"}),
    ],
)
def test_invoice_and_bill_status_filters(status: str, number: str, expected: dict):
    invoices = XeroFindInvoicesBlock.Input(
        credentials=TEST_CREDENTIALS_INPUT, status=status, invoice_number=number
    )
    bills = XeroFindBillsBlock.Input(
        credentials=TEST_CREDENTIALS_INPUT, status=status, bill_number=number
    )

    for params, kind in (
        (invoice_params(invoices, TODAY), "ACCREC"),
        (bill_params(bills, TODAY), "ACCPAY"),
    ):
        extra = [expected["extra"]] if "extra" in expected else []
        assert params == {
            **{k: v for k, v in expected.items() if k != "extra"},
            "where": " AND ".join([f'Type=="{kind}"', *extra]),
            "order": "DueDate",
            "page": "1",
            "pageSize": "100",
            "unitdp": "4",
        }


def test_invoice_filters_combine_customer_and_due_range():
    data = XeroFindInvoicesBlock.Input(
        credentials=TEST_CREDENTIALS_INPUT,
        status="any",
        contact_id=f" {CONTACT_ID.upper()} ",
        due_from=date(2026, 11, 1),
        due_to=date(2026, 11, 30),
        limit=5,
    )

    params = invoice_params(data, TODAY)

    assert params["ContactIDs"] == CONTACT_ID
    assert params["where"] == (
        'Type=="ACCREC" AND DueDate>=DateTime(2026, 11, 01) AND '
        "DueDate<=DateTime(2026, 11, 30)"
    )
    assert params["pageSize"] == "5"


@pytest.mark.parametrize(
    "contact_id, number, wording",
    [
        ("City Agency", "", "looks like"),
        ("", "INV-1,INV-2", "comma"),
    ],
)
def test_a_filter_value_that_would_change_the_query_is_refused(
    contact_id: str, number: str, wording: str
):
    with pytest.raises(ValueError, match=wording):
        billable_params("ACCREC", "any", contact_id, number, None, None, 10, TODAY)


def test_a_where_string_refuses_a_quote_or_backslash():
    assert quoted("a@b.example") == '"a@b.example"'
    for value in ('a"b', "a\\b"):
        with pytest.raises(ValueError, match="can't contain"):
            quoted(value)


@pytest.mark.parametrize(
    "fields, expected",
    [
        ({}, {"page": "1", "pageSize": "25", "order": "Name"}),
        (
            {"search": " city ", "role": "customer"},
            {
                "page": "1",
                "pageSize": "25",
                "order": "Name",
                "searchTerm": "city",
                "where": "IsCustomer==true",
            },
        ),
        (
            {"email": "AP@hicks.example", "role": "supplier", "limit": 3},
            {
                "page": "1",
                "pageSize": "3",
                "order": "Name",
                "where": 'EmailAddress=="AP@hicks.example" AND IsSupplier==true',
            },
        ),
    ],
    ids=["all", "customers-by-name", "supplier-by-email"],
)
def test_contact_search_parameters(fields: dict, expected: dict):
    data = XeroFindContactsBlock.Input(credentials=TEST_CREDENTIALS_INPUT, **fields)

    assert contact_params(data) == expected


@pytest.mark.parametrize(
    "kind, where",
    [
        ("any", 'Status=="ACTIVE"'),
        ("revenue", 'Status=="ACTIVE" AND Class=="REVENUE"'),
        ("expense", 'Status=="ACTIVE" AND Class=="EXPENSE"'),
        ("bank", 'Status=="ACTIVE" AND Type=="BANK"'),
    ],
)
def test_account_kinds(kind: AccountKind, where: str):
    assert account_params(kind) == {"where": where, "order": "Code"}


def test_payment_filters_by_direction_contact_and_date():
    data = XeroFindPaymentsBlock.Input(
        credentials=TEST_CREDENTIALS_INPUT,
        direction="paid",
        contact_id=CONTACT_ID,
        paid_from=date(2026, 11, 1),
    )

    assert payment_params(data) == {
        "where": (
            'PaymentType=="ACCPAYPAYMENT" AND Status=="AUTHORISED" AND '
            "Date>=DateTime(2026, 11, 01) AND "
            f'Invoice.Contact.ContactID==guid("{CONTACT_ID}")'
        ),
        "order": "Date DESC",
        "page": "1",
        "pageSize": "100",
    }


def _create(**overrides) -> XeroCreateInvoiceBlock.Input:
    fields = {
        "credentials": TEST_CREDENTIALS_INPUT,
        "contact_id": CONTACT_ID,
        "lines": [
            {"description": "Onsite project management", "unit_price": 1800},
            {"item_code": "PM", "quantity": 3, "unit_price": 19.99995},
        ],
        **overrides,
    }
    return XeroCreateInvoiceBlock.Input(**fields)


def test_an_invoice_body_is_a_draft_with_tax_added_by_default():
    assert invoice_payload(_create()) == {
        "Type": "ACCREC",
        "Contact": {"ContactID": CONTACT_ID},
        "LineItems": [
            {
                "Quantity": 1.0,
                "Description": "Onsite project management",
                "UnitAmount": 1800.0,
            },
            # Xero keeps four decimal places, rounded half up.
            {"Quantity": 3.0, "ItemCode": "PM", "UnitAmount": 20.0},
        ],
        "LineAmountTypes": "Exclusive",
        "Status": "DRAFT",
    }


def test_an_invoice_body_carries_the_optional_fields_only_when_given():
    payload = invoice_payload(
        _create(
            approve=True,
            prices_include_tax=True,
            due_date="2026-12-31",
            invoice_date="2026-12-01",
            invoice_number="INV-2001",
            reference="PO 77",
            lines=[
                {
                    "description": "Design",
                    "account_code": " 200 ",
                    "tax_type": "OUTPUT2",
                }
            ],
        )
    )

    assert payload == {
        "Type": "ACCREC",
        "Contact": {"ContactID": CONTACT_ID},
        "LineItems": [
            {
                "Quantity": 1.0,
                "Description": "Design",
                "AccountCode": "200",
                "TaxType": "OUTPUT2",
            }
        ],
        "LineAmountTypes": "Inclusive",
        "Status": "AUTHORISED",
        "Date": "2026-12-01",
        "DueDate": "2026-12-31",
        "InvoiceNumber": "INV-2001",
        "Reference": "PO 77",
    }


def test_an_invoice_line_says_what_it_is_for():
    with pytest.raises(ValueError, match="description or an item code"):
        XeroInvoiceLineInput(unit_price=5)


def test_an_invoice_with_no_lines_is_refused():
    with pytest.raises(ValueError, match="at least one line"):
        invoice_payload(_create(lines=[]))


def test_approving_an_invoice_without_a_due_date_is_refused():
    # Xero refuses it too: its API ignores the organisation's payment terms.
    with pytest.raises(ValueError, match="needs a due date"):
        invoice_payload(_create(approve=True))


@pytest.mark.parametrize(
    "default_currency, sent", [("EUR", "EUR"), ("", None)], ids=["eur", "base"]
)
async def test_an_invoice_is_raised_in_the_customers_currency_at_xeros_rate(
    default_currency: str, sent: str | None
):
    client, http = _client(
        _response(
            200,
            {
                "Contacts": [
                    {"ContactID": CONTACT_ID, "DefaultCurrency": default_currency}
                ]
            },
        ),
        _response(200, {"Invoices": [INVOICE]}),
    )
    with patch("backend.blocks.xero.invoices.XeroClient", return_value=client):
        await XeroCreateInvoiceBlock.create(
            TEST_CREDENTIALS, invoice_payload(_create())
        )

    read, put = http.request.await_args_list
    assert read.args == ("GET", f"{API_URL}/Contacts/{CONTACT_ID}")
    [body] = put.kwargs["json"]["Invoices"]
    assert body.get("CurrencyCode") == sent
    # Xero takes the day's rate when none is sent; a guessed one misstates it.
    assert "CurrencyRate" not in body


@pytest.mark.parametrize(
    "block, fetch, model, amount, output",
    [
        (XeroFindInvoicesBlock, "find_invoices", XeroInvoice, "AmountDue", "total_due"),
        (XeroFindBillsBlock, "find_bills", XeroBill, "AmountDue", "total_due"),
    ],
    ids=["invoices", "bills"],
)
async def test_a_total_across_currencies_is_in_the_base_currency(
    block, fetch, model, amount, output
):
    """Xero's rate is foreign units per base unit: 110 EUR at 1.1 is 100 base."""
    rows = [
        model.model_validate({"InvoiceID": "1", amount: 100}),
        model.model_validate({"InvoiceID": "2", amount: 110, "CurrencyRate": 1.1}),
    ]
    with patch.object(block, fetch, AsyncMock(return_value=rows)):
        outputs = await _outputs(block)

    assert outputs[output] == 200.0


def _payment(amount: float, currency: str, rate: float) -> XeroPayment:
    return XeroPayment.model_validate(
        {
            "PaymentID": "b26fd49a-cbae-470a-a8f8-bcbc119e0379",
            "Amount": amount,
            "CurrencyRate": rate,
            "Invoice": {"CurrencyCode": currency},
        }
    )


async def test_payments_are_totalled_in_the_base_currency_whichever_side_is_foreign():
    """A EUR invoice paid at 1.1 is 100 GBP. A GBP bill paid from a USD account
    at 1.27 is 100 GBP too: that rate is the bank account's, and the amount is
    already in the bill's currency, the base one."""
    rows = [_payment(110, "EUR", 1.1), _payment(100, "GBP", 1.27)]
    with (
        patch.object(
            XeroFindPaymentsBlock, "find_payments", AsyncMock(return_value=rows)
        ),
        patch.object(
            XeroFindPaymentsBlock, "base_currency", AsyncMock(return_value="GBP")
        ),
    ):
        outputs = await _outputs(XeroFindPaymentsBlock)

    assert outputs["total"] == 200.0


async def test_payments_at_a_rate_of_one_need_no_base_currency_lookup():
    rows = [_payment(100, "USD", 1.0), _payment(50.5, "USD", 1.0)]
    with (
        patch.object(
            XeroFindPaymentsBlock, "find_payments", AsyncMock(return_value=rows)
        ),
        patch.object(XeroFindPaymentsBlock, "base_currency", AsyncMock()) as base,
    ):
        outputs = await _outputs(XeroFindPaymentsBlock)

    assert outputs["total"] == 150.5
    base.assert_not_awaited()


async def _outputs(block, **inputs) -> dict:
    return dict(
        [
            item
            async for item in block().run(
                block.Input(credentials=TEST_CREDENTIALS_INPUT, **inputs),
                credentials=TEST_CREDENTIALS,
            )
        ]
    )


async def test_items_are_matched_by_name_or_code_whatever_the_case():
    items = [
        XeroItem(id="1", code="PM", name="Project management"),
        XeroItem(id="2", code="RED-SWEATER", name="Sweater"),
        XeroItem(id="3", code="X", name="Projector hire"),
    ]
    data = XeroFindItemsBlock.Input(
        credentials=TEST_CREDENTIALS_INPUT, name="PROJ", limit=1
    )
    with patch.object(XeroFindItemsBlock, "list_items", AsyncMock(return_value=items)):
        outputs = [
            o
            async for o in XeroFindItemsBlock().run(data, credentials=TEST_CREDENTIALS)
        ]

    assert outputs == [("items", [items[0]]), ("has_more", True)]


@pytest.mark.parametrize("limit, has_more", [(1, True), (2, False), (3, False)])
async def test_a_list_of_items_says_when_the_limit_cut_it(limit: int, has_more: bool):
    items = [XeroItem(id=str(n), code=str(n), name="Paint") for n in range(2)]
    with patch.object(XeroFindItemsBlock, "list_items", AsyncMock(return_value=items)):
        outputs = await _outputs(XeroFindItemsBlock, limit=limit)

    assert outputs == {"items": items[:limit], "has_more": has_more}


@pytest.mark.parametrize("limit, has_more", [(1, True), (2, False)])
async def test_a_full_list_of_contacts_says_there_may_be_more(
    limit: int, has_more: bool
):
    contact = XeroContact(id=CONTACT_ID, name="City Agency")
    with patch.object(
        XeroFindContactsBlock, "find_contacts", AsyncMock(return_value=[contact])
    ):
        outputs = await _outputs(XeroFindContactsBlock, limit=limit)

    assert outputs == {"contacts": [contact], "has_more": has_more}


async def test_accounts_are_matched_by_name_or_code():
    sales = XeroAccount(id="1", code="200", name="Sales")
    other = XeroAccount(id="2", code="260", name="Other Revenue")
    find = AsyncMock(return_value=[sales, other])
    data = XeroFindAccountsBlock.Input(credentials=TEST_CREDENTIALS_INPUT, name="sal")
    with patch.object(XeroFindAccountsBlock, "find_accounts", find):
        outputs = [
            o
            async for o in XeroFindAccountsBlock().run(
                data, credentials=TEST_CREDENTIALS
            )
        ]

    assert outputs == [("accounts", [sales])]
    assert find.await_args.args[1] == account_params("revenue")


@pytest.mark.parametrize(
    "use, names",
    [
        ("sales", ["Tax on Sales"]),
        ("purchases", ["Tax on Purchases"]),
        ("any", ["Tax on Sales", "Tax on Purchases"]),
    ],
)
async def test_tax_rates_are_kept_to_where_they_apply(use: str, names: list[str]):
    rates = [
        XeroTaxRate(name="Tax on Sales", tax_type="OUTPUT", for_sales=True),
        XeroTaxRate(name="Tax on Purchases", tax_type="INPUT", for_purchases=True),
    ]
    data = XeroFindTaxRatesBlock.Input(credentials=TEST_CREDENTIALS_INPUT, use=use)
    with patch.object(
        XeroFindTaxRatesBlock, "list_tax_rates", AsyncMock(return_value=rates)
    ):
        [(_, found)] = [
            o
            async for o in XeroFindTaxRatesBlock().run(
                data, credentials=TEST_CREDENTIALS
            )
        ]

    assert [rate.name for rate in found] == names


@pytest.mark.parametrize(
    "block, field, body_type, wording",
    [
        (XeroGetInvoiceBlock, "invoice_id", "ACCPAY", "is a bill"),
        (XeroGetBillBlock, "bill_id", "ACCREC", "is a sales invoice"),
    ],
)
async def test_an_invoice_and_a_bill_are_not_mistaken_for_each_other(
    block, field: str, body_type: str, wording: str
):
    http = Mock()
    http.request = AsyncMock(
        return_value=_response(200, {"Invoices": [{**INVOICE, "Type": body_type}]})
    )
    with (
        patch.object(XeroClient, "raw_requests", return_value=http),
        pytest.raises(BlockExecutionError, match=wording),
    ):
        async for _ in block().execute(
            {"credentials": TEST_CREDENTIALS_INPUT, field: INVOICE_ID},
            credentials=TEST_CREDENTIALS,
            execution_context=ExecutionContext(),
        ):
            pass


@pytest.mark.parametrize(
    "read",
    [
        _response(400, {"Message": "Read failed"}),
        _response(200, {"Invoices": []}),
        _response(200, {"Invoices": [{**INVOICE, "Total": "unreadable"}]}),
        aiohttp.ServerDisconnectedError(),
        TimeoutError(),
    ],
    ids=["refused", "missing", "malformed", "dropped", "timeout"],
)
async def test_a_sent_invoice_succeeds_even_if_reading_it_back_fails(read):
    """A failed run would invite a second run, which emails the customer again."""
    http = Mock()
    http.request = AsyncMock(side_effect=[_response(204), read])
    with patch.object(XeroClient, "raw_requests", return_value=http):
        outputs = [
            output
            async for output in XeroSendInvoiceBlock().execute(
                {"credentials": TEST_CREDENTIALS_INPUT, "invoice_id": INVOICE_ID},
                credentials=TEST_CREDENTIALS,
                execution_context=ExecutionContext(),
            )
        ]

    assert outputs == [("sent", True)]


@pytest.mark.parametrize("status", [400, 500], ids=["refused", "xero-error"])
async def test_an_email_xero_turns_down_is_not_reported_as_sent(status: int):
    http = Mock()
    http.request = AsyncMock(return_value=_response(status, {"Message": "No"}))
    outputs = []
    with (
        patch.object(XeroClient, "raw_requests", return_value=http),
        pytest.raises(BlockError),
    ):
        async for output in XeroSendInvoiceBlock().execute(
            {"credentials": TEST_CREDENTIALS_INPUT, "invoice_id": INVOICE_ID},
            credentials=TEST_CREDENTIALS,
            execution_context=ExecutionContext(),
        ):
            outputs.append(output)

    assert outputs == []
    # Sent once: another try could email the customer again.
    assert http.request.await_count == 1


@pytest.mark.parametrize("limit, has_more", [(1, True), (2, False)])
async def test_a_full_list_says_its_total_may_be_partial(limit: int, has_more: bool):
    invoice = XeroInvoice.model_validate(INVOICE)
    with patch.object(
        XeroFindInvoicesBlock, "find_invoices", AsyncMock(return_value=[invoice])
    ):
        outputs = {
            name: value
            async for name, value in XeroFindInvoicesBlock().execute(
                {"credentials": TEST_CREDENTIALS_INPUT, "limit": limit},
                credentials=TEST_CREDENTIALS,
                execution_context=ExecutionContext(),
            )
        }

    assert outputs["has_more"] is has_more


async def test_a_sent_invoice_does_not_wait_long_to_be_read_back():
    """A run stopped at its deadline loses `sent`, and invites a second email."""
    never = asyncio.Event()

    async def answer(method: str, url: str, **kwargs):
        if method == "GET":
            await never.wait()
        return _response(204)

    with (
        patch.object(XeroClient, "raw_requests", return_value=Mock(request=answer)),
        patch("backend.blocks.xero.invoices.READ_BACK_SECONDS", 0),
    ):
        async with asyncio.timeout(10):
            outputs = [
                output
                async for output in XeroSendInvoiceBlock().execute(
                    {"credentials": TEST_CREDENTIALS_INPUT, "invoice_id": INVOICE_ID},
                    credentials=TEST_CREDENTIALS,
                    execution_context=ExecutionContext(),
                )
            ]

    assert outputs == [("sent", True)]


async def test_a_rejected_token_in_a_block_run_is_the_users_to_fix():
    """A ValueError becomes BlockExecutionError, which the platform shows as the
    user's to fix; the status still reaches the reconnect card through the cause."""
    http = Mock()
    http.request = AsyncMock(return_value=_response(401, {"Title": "Unauthorized"}))
    with (
        patch.object(XeroClient, "raw_requests", return_value=http),
        pytest.raises(BlockExecutionError) as caught,
    ):
        async for _ in XeroGetInvoiceBlock().execute(
            {"credentials": TEST_CREDENTIALS_INPUT, "invoice_id": INVOICE_ID},
            credentials=TEST_CREDENTIALS,
            execution_context=ExecutionContext(),
        ):
            pass

    assert credential_rejection_status(caught.value) == 401
