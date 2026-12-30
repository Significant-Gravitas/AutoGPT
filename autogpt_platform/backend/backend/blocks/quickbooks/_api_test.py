"""QuickBooks client, query filters and invoice body against a mocked HTTP layer."""

import logging
from datetime import date
from unittest.mock import AsyncMock, Mock, patch
from urllib.parse import urlsplit

import pytest
from pydantic import ValidationError

from backend.blocks.quickbooks._api import (
    QuickBooksBill,
    QuickBooksClient,
    QuickBooksCustomer,
    QuickBooksError,
    QuickBooksInvoice,
    QuickBooksPayment,
    QuickBooksVendor,
)
from backend.blocks.quickbooks._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.blocks.quickbooks._query import contains, literal
from backend.blocks.quickbooks.bills import QuickBooksFindBillsBlock, bill_filters
from backend.blocks.quickbooks.invoices import (
    QuickBooksCreateInvoiceBlock,
    QuickBooksFindInvoicesBlock,
    QuickBooksGetInvoiceBlock,
    invoice_filters,
    invoice_payload,
)
from backend.blocks.quickbooks.lookups import (
    MAX_CONTACTS,
    QuickBooksFindCustomersBlock,
    QuickBooksFindVendorsBlock,
    item_filters,
)
from backend.blocks.quickbooks.payments import QuickBooksFindPaymentsBlock
from backend.copilot.tools.utils import credential_rejection_status
from backend.data.execution import ExecutionContext
from backend.util import json
from backend.util.exceptions import BlockExecutionError
from backend.util.request import HTTPServerError

SANDBOX = "https://sandbox-quickbooks.api.intuit.com/v3/company/9341453050298464"
TODAY = date(2026, 11, 28)

# Shaped as QuickBooks answers a query; field names from Intuit's Finance.xsd.
INVOICE = {
    "Id": "130",
    "SyncToken": "0",
    "DocNumber": "1037",
    "TxnDate": "2026-11-02",
    "DueDate": "2026-12-02",
    "TotalAmt": 362.07,
    "Balance": 362.07,
    "CurrencyRef": {"value": "USD", "name": "United States Dollar"},
    "CustomerRef": {"value": "24", "name": "Sonnenschein Family Store"},
    "EmailStatus": "NeedToSend",
    "BillEmail": {"Address": "Familiystore@intuit.com"},
    "Line": [
        {
            "Id": "1",
            "LineNum": 1,
            "Description": "Rock Fountain",
            "Amount": 275.0,
            "DetailType": "SalesItemLineDetail",
            "SalesItemLineDetail": {
                "ItemRef": {"value": "5", "name": "Rock Fountain"},
                "UnitPrice": 275,
                "Qty": 1,
            },
        },
        {"Amount": 275.0, "DetailType": "SubTotalLineDetail", "SubTotalLineDetail": {}},
    ],
}


def _response(status: int, body: object) -> Mock:
    response = Mock(ok=200 <= status < 300, status=status)
    response.content = json.dumps(body).encode()
    response.json.return_value = body
    return response


def _client(
    *responses: Mock, credentials=TEST_CREDENTIALS
) -> tuple[QuickBooksClient, Mock]:
    http = Mock()
    http.request = AsyncMock(side_effect=list(responses))
    with patch.object(QuickBooksClient, "raw_requests", return_value=http):
        return QuickBooksClient(credentials), http


async def test_a_query_is_posted_to_the_companys_query_endpoint():
    client, http = _client(_response(200, {"QueryResponse": {"Invoice": [INVOICE]}}))

    invoices = await client.query(
        QuickBooksInvoice, "Invoice", ["Balance > '0'"], "DueDate", 100
    )

    assert [invoice.id for invoice in invoices] == ["130"]
    call = http.request.await_args
    assert call.args == ("POST", f"{SANDBOX}/query")
    assert call.kwargs["data"] == (
        "SELECT * FROM Invoice WHERE Balance > '0' ORDERBY DueDate MAXRESULTS 100"
    )
    assert call.kwargs["params"] == {"minorversion": "75"}
    assert call.kwargs["headers"]["Content-Type"] == "application/text"
    assert call.kwargs["headers"]["Authorization"] == (
        "Bearer mock-quickbooks-access-token"
    )


async def test_a_production_company_is_called_on_the_production_host():
    production = TEST_CREDENTIALS.model_copy(
        update={"metadata": {"realm_id": "123", "environment": "production"}}
    )
    client, http = _client(_response(200, {"Invoice": INVOICE}), credentials=production)

    await client.read(QuickBooksInvoice, "Invoice", "130")

    assert http.request.await_args.args == (
        "GET",
        "https://quickbooks.api.intuit.com/v3/company/123/invoice/130",
    )


async def test_an_invoice_reads_flat_with_its_lines_and_no_subtotal():
    client, _ = _client(_response(200, {"Invoice": INVOICE, "time": "2026-11-28"}))

    invoice = await client.read(QuickBooksInvoice, "Invoice", "130")

    assert (invoice.customer_id, invoice.customer_name) == (
        "24",
        "Sonnenschein Family Store",
    )
    assert (invoice.balance, invoice.currency, invoice.bill_email) == (
        362.07,
        "USD",
        "Familiystore@intuit.com",
    )
    [line] = invoice.lines
    assert (line.item_id, line.quantity, line.unit_price, line.amount) == (
        "5",
        1,
        275,
        275.0,
    )


async def test_a_bill_line_names_its_expense_account():
    bill = {
        "Id": "25",
        "VendorRef": {"value": "41", "name": "Hicks Hardware"},
        "Balance": 102.5,
        "TotalAmt": 102.5,
        "Line": [
            {
                "Amount": 102.5,
                "DetailType": "AccountBasedExpenseLineDetail",
                "AccountBasedExpenseLineDetail": {
                    "AccountRef": {"value": "75", "name": "Job Materials"}
                },
            }
        ],
    }
    client, _ = _client(_response(200, {"QueryResponse": {"Bill": [bill]}}))

    [parsed] = await client.query(QuickBooksBill, "Bill", [], "DueDate", 1)

    assert (parsed.vendor_name, parsed.lines[0].account_name) == (
        "Hicks Hardware",
        "Job Materials",
    )


async def test_a_payment_lists_the_invoices_it_paid():
    payment = {
        "Id": "178",
        "TotalAmt": 362.07,
        "CustomerRef": {"value": "24"},
        "Line": [
            {"Amount": 362.07, "LinkedTxn": [{"TxnId": "130", "TxnType": "Invoice"}]}
        ],
    }
    client, _ = _client(_response(200, {"QueryResponse": {"Payment": [payment]}}))

    [parsed] = await client.query(QuickBooksPayment, "Payment", [], "TxnDate", 1)

    [line] = parsed.applied
    assert (line.amount, line.linked[0].txn_id, line.linked[0].txn_type) == (
        362.07,
        "130",
        "Invoice",
    )


async def test_a_query_that_matches_nothing_is_an_empty_list():
    client, _ = _client(_response(200, {"QueryResponse": {}, "time": "x"}))

    assert await client.query(QuickBooksInvoice, "Invoice", [], "DueDate", 5) == []


@pytest.mark.parametrize(
    "call, body",
    [
        ("query", {"time": "2026-11-28"}),
        ("read", {"time": "2026-11-28"}),
        ("query", {"QueryResponse": {"Invoice": [{"DocNumber": "1"}]}}),
    ],
)
async def test_a_malformed_reply_is_a_validation_error(call: str, body: object):
    client, _ = _client(_response(200, body))

    with pytest.raises(ValidationError):
        if call == "query":
            await client.query(QuickBooksInvoice, "Invoice", [], "DueDate", 5)
        else:
            await client.read(QuickBooksInvoice, "Invoice", "130")


async def test_a_signed_out_company_reaches_the_reconnect_path():
    auth_fault = {
        "fault": {
            "error": [{"message": "AuthenticationFailed", "code": "3200"}],
            "type": "AUTHENTICATION",
        }
    }
    client, _ = _client(_response(401, auth_fault))

    with pytest.raises(QuickBooksError, match="Connect QuickBooks again") as caught:
        await client.read(QuickBooksInvoice, "Invoice", "130")

    assert credential_rejection_status(caught.value) == 401


async def test_a_validation_fault_says_what_quickbooks_said():
    fault = {
        "Fault": {
            "Error": [
                {
                    "Message": "Object Not Found",
                    "Detail": "Something you're trying to use has been made inactive.",
                    "code": "610",
                }
            ],
            "type": "ValidationFault",
        }
    }
    reply = _response(400, fault)
    client, _ = _client(reply)

    with pytest.raises(QuickBooksError) as caught:
        await client.create_invoice({"CustomerRef": {"value": "99"}, "Line": []})

    assert str(caught.value) == (
        "QuickBooks error 400: Object Not Found: Something you're trying to use "
        "has been made inactive."
    )
    assert (caught.value.status_code, caught.value.body) == (400, reply.content)


async def test_a_quickbooks_outage_is_a_server_error():
    reply = _response(503, {"error": "unavailable"})
    client, _ = _client(reply)

    with pytest.raises(HTTPServerError) as caught:
        await client.query(QuickBooksInvoice, "Invoice", [], "DueDate", 5)

    assert (caught.value.status_code, caught.value.body) == (503, reply.content)


async def test_reads_and_queries_are_retried_and_the_rest_go_out_once():
    replies = {
        "invoice": _response(200, {"Invoice": INVOICE}),
        "query": _response(200, {"QueryResponse": {}}),
    }
    retried, once = Mock(), Mock()
    retried.request = AsyncMock(side_effect=[replies["invoice"], replies["query"]])
    once.request = AsyncMock(
        side_effect=[
            _response(200, {"Invoice": INVOICE}),
            _response(200, {"Invoice": INVOICE}),
            _response(200, {"CompanyInfo": {"CompanyName": "Craig's Design"}}),
        ]
    )
    with patch.object(
        QuickBooksClient,
        "raw_requests",
        side_effect=lambda attempts=3: {3: retried, 1: once}[attempts],
    ):
        client = QuickBooksClient(TEST_CREDENTIALS)
        await client.read(QuickBooksInvoice, "Invoice", "130")
        await client.query(QuickBooksInvoice, "Invoice", [], "DueDate", 5)
        await client.create_invoice({"CustomerRef": {"value": "24"}})
        await client.send_invoice("130", "")
        # Only the sign-in reads it, for a label; retries would hold up its callback.
        assert await client.company_name() == "Craig's Design"

    assert [c.args[0] for c in retried.request.await_args_list] == ["GET", "POST"]
    assert [
        urlsplit(c.args[1]).path.removeprefix("/v3/company/9341453050298464/")
        for c in once.request.await_args_list
    ] == [
        "invoice",
        "invoice/130/send",
        "companyinfo/9341453050298464",
    ]
    assert QuickBooksClient.raw_requests().retry_max_attempts == 3
    assert QuickBooksClient.raw_requests(attempts=1).retry_max_attempts == 1


async def test_sending_names_the_address_only_when_given():
    client, http = _client(
        _response(200, {"Invoice": {**INVOICE, "EmailStatus": "EmailSent"}}),
        _response(200, {"Invoice": {**INVOICE, "EmailStatus": "EmailSent"}}),
    )

    sent = await client.send_invoice("130", "billing@example.com")
    await client.send_invoice("130", "")

    assert sent.email_status == "EmailSent"
    to_address, to_default = http.request.await_args_list
    assert to_address.args == ("POST", f"{SANDBOX}/invoice/130/send")
    assert to_address.kwargs["params"] == {
        "sendTo": "billing@example.com",
        "minorversion": "75",
    }
    assert to_address.kwargs["headers"]["Content-Type"] == "application/octet-stream"
    assert to_default.kwargs["params"] == {"minorversion": "75"}


async def test_a_connection_without_a_company_asks_to_reconnect():
    no_company = TEST_CREDENTIALS.model_copy(update={"metadata": {}})

    with pytest.raises(QuickBooksError, match="Connect QuickBooks again") as caught:
        QuickBooksClient(no_company)

    assert credential_rejection_status(caught.value) == 401


@pytest.mark.parametrize(
    "entity_id", ["130/send", "../companyinfo/1", "abc", "", "١٣٠", "１３０"]
)
async def test_an_id_that_is_not_a_number_is_refused_before_any_request(
    entity_id: str,
):
    client, http = _client()

    with pytest.raises(ValueError, match="is a number"):
        await client.read(QuickBooksInvoice, "Invoice", entity_id)

    http.request.assert_not_awaited()


@pytest.mark.parametrize(
    "value, quoted",
    [("Amy's Bird Sanctuary", "'Amy\\'s Bird Sanctuary'"), ("a\\b", "'a\\\\b'")],
)
def test_a_literal_escapes_quotes_and_backslashes(value: str, quoted: str):
    assert literal(value) == quoted


@pytest.mark.parametrize(
    "status, number, expected",
    [
        ("any", "", []),
        ("unpaid", "", ["Balance > '0'"]),
        ("overdue", "", ["Balance > '0'", "DueDate < '2026-11-28'"]),
        # Voiding zeroes the total too, so a voided document is not paid.
        ("paid", "", ["Balance = '0'", "TotalAmt > '0'"]),
        # A number names one document, so it is found whether paid or not.
        ("unpaid", "1037", ["DocNumber = '1037'"]),
    ],
)
def test_invoice_and_bill_status_filters(status: str, number: str, expected: list[str]):
    invoices = QuickBooksFindInvoicesBlock.Input(
        credentials=TEST_CREDENTIALS_INPUT, status=status, invoice_number=number
    )
    bills = QuickBooksFindBillsBlock.Input(
        credentials=TEST_CREDENTIALS_INPUT, status=status, bill_number=number
    )

    assert invoice_filters(invoices, TODAY) == expected
    assert bill_filters(bills, TODAY) == expected


def test_invoice_filters_combine_customer_number_and_due_range():
    data = QuickBooksFindInvoicesBlock.Input(
        credentials=TEST_CREDENTIALS_INPUT,
        status="any",
        customer_id=" 24 ",
        invoice_number="1037",
        due_from=date(2026, 11, 1),
        due_to=date(2026, 11, 30),
    )

    assert invoice_filters(data, TODAY) == [
        "CustomerRef = '24'",
        "DocNumber = '1037'",
        "DueDate >= '2026-11-01'",
        "DueDate <= '2026-11-30'",
    ]


def test_a_name_search_matches_part_of_a_name():
    assert contains("DisplayName", "Amy's") == ["DisplayName LIKE '%Amy\\'s%'"]
    assert contains("DisplayName", " ") == []
    with pytest.raises(ValueError, match="wildcard"):
        contains("DisplayName", "100% Design")


def test_an_item_search_keeps_to_what_an_invoice_line_can_sell():
    assert item_filters("Rock") == [
        "Name LIKE '%Rock%'",
        "Type IN ('Inventory', 'NonInventory', 'Service')",
    ]


@pytest.mark.parametrize(
    "block, fetch, model, output",
    [
        (QuickBooksFindVendorsBlock, "find_vendors", QuickBooksVendor, "vendors"),
        (
            QuickBooksFindCustomersBlock,
            "find_customers",
            QuickBooksCustomer,
            "customers",
        ),
    ],
    ids=["vendors", "customers"],
)
async def test_an_email_is_matched_among_the_contacts_found_by_name(
    block, fetch, model, output
):
    hicks = model(id="41", display_name="Hicks", email="AP@Hicks.example")
    other = model(id="42", display_name="Hicks Paint", email="x@y.example")
    find = AsyncMock(return_value=[other, hicks])
    data = block.Input(
        credentials=TEST_CREDENTIALS_INPUT, name="Hicks", email=" ap@hicks.example"
    )
    with patch.object(block, fetch, find):
        outputs = [
            output async for output in block().run(data, credentials=TEST_CREDENTIALS)
        ]

    assert outputs == [(output, [hicks])]
    assert find.await_args.args[1:] == (["DisplayName LIKE '%Hicks%'"], MAX_CONTACTS)


@pytest.mark.parametrize(
    "block, fetch, model, output",
    [
        (QuickBooksFindVendorsBlock, "find_vendors", QuickBooksVendor, "vendors"),
        (
            QuickBooksFindCustomersBlock,
            "find_customers",
            QuickBooksCustomer,
            "customers",
        ),
    ],
    ids=["vendors", "customers"],
)
@pytest.mark.parametrize(
    "searched, matched",
    [("b@example.com", True), ("A@EXAMPLE.COM", True), ("example.com", False)],
)
async def test_an_email_is_matched_among_several_addresses(
    block, fetch, model, output, searched: str, matched: bool
):
    """QuickBooks lets an email field hold several addresses, separated by commas."""
    two_inboxes = model(
        id="7", display_name="Hicks", email="a@example.com, B@example.com"
    )
    data = block.Input(credentials=TEST_CREDENTIALS_INPUT, email=searched)
    with patch.object(block, fetch, AsyncMock(return_value=[two_inboxes])):
        outputs = [
            output async for output in block().run(data, credentials=TEST_CREDENTIALS)
        ]

    assert outputs == [(output, [two_inboxes] if matched else [])]


async def test_a_vendor_email_search_cut_off_at_the_cap_says_so_and_reports_it(
    caplog: pytest.LogCaptureFixture,
):
    vendors = [QuickBooksVendor(id=str(n), display_name="Hicks") for n in range(1000)]
    data = QuickBooksFindVendorsBlock.Input(
        credentials=TEST_CREDENTIALS_INPUT, email="ap@hicks.example"
    )
    with (
        patch.object(
            QuickBooksFindVendorsBlock, "find_vendors", AsyncMock(return_value=vendors)
        ),
        caplog.at_level(logging.WARNING, logger="backend.blocks.quickbooks.lookups"),
        pytest.raises(ValueError, match="narrow the search"),
    ):
        async for _ in QuickBooksFindVendorsBlock().run(
            data, credentials=TEST_CREDENTIALS, user_id="user-1"
        ):
            pass

    [record] = [r for r in caplog.records if "contact cap" in r.getMessage()]
    assert (record.levelname, record.user_id, record.cap) == ("WARNING", "user-1", 1000)


@pytest.mark.parametrize(
    "block, fetch, model, amount, total",
    [
        (
            QuickBooksFindInvoicesBlock,
            "find_invoices",
            QuickBooksInvoice,
            "Balance",
            "total_balance",
        ),
        (
            QuickBooksFindBillsBlock,
            "find_bills",
            QuickBooksBill,
            "Balance",
            "total_balance",
        ),
        (
            QuickBooksFindPaymentsBlock,
            "find_payments",
            QuickBooksPayment,
            "TotalAmt",
            "total_received",
        ),
    ],
    ids=["invoices", "bills", "payments"],
)
async def test_a_total_across_currencies_is_in_the_home_currency(
    block, fetch, model, amount, total
):
    rows = [
        model.model_validate({"Id": "1", amount: 100, "CurrencyRef": {"value": "USD"}}),
        model.model_validate(
            {
                "Id": "2",
                amount: 100,
                "CurrencyRef": {"value": "EUR"},
                "ExchangeRate": 1.1,
            }
        ),
    ]
    with patch.object(block, fetch, AsyncMock(return_value=rows)):
        outputs = dict(
            [
                output
                async for output in block().run(
                    block.Input(credentials=TEST_CREDENTIALS_INPUT),
                    credentials=TEST_CREDENTIALS,
                )
            ]
        )

    assert outputs[total] == 210.0


def _create(**overrides) -> QuickBooksCreateInvoiceBlock.Input:
    fields = {
        "credentials": TEST_CREDENTIALS_INPUT,
        "customer_id": "24",
        "lines": [
            {"item_id": "5", "description": "Rock Fountain", "unit_price": 275},
            {"item_id": "11", "quantity": 3, "unit_price": 19.99},
        ],
        **overrides,
    }
    return QuickBooksCreateInvoiceBlock.Input(**fields)


def test_an_invoice_body_bills_each_line_at_quantity_times_price():
    assert invoice_payload(_create()) == {
        "CustomerRef": {"value": "24"},
        "Line": [
            {
                "DetailType": "SalesItemLineDetail",
                "Amount": 275.0,
                "Description": "Rock Fountain",
                "SalesItemLineDetail": {
                    "ItemRef": {"value": "5"},
                    "Qty": 1,
                    "UnitPrice": 275,
                },
            },
            {
                "DetailType": "SalesItemLineDetail",
                "Amount": 59.97,
                "SalesItemLineDetail": {
                    "ItemRef": {"value": "11"},
                    "Qty": 3,
                    "UnitPrice": 19.99,
                },
            },
        ],
    }


def test_an_invoice_body_carries_the_optional_fields_only_when_given():
    payload = invoice_payload(
        _create(
            due_date="2026-12-31",
            bill_email="billing@example.com",
            invoice_number="2001",
            message="Thanks for your business",
        )
    )

    assert {
        k: payload[k] for k in ("DueDate", "BillEmail", "DocNumber", "CustomerMemo")
    } == {
        "DueDate": "2026-12-31",
        "BillEmail": {"Address": "billing@example.com"},
        "DocNumber": "2001",
        "CustomerMemo": {"value": "Thanks for your business"},
    }


def test_an_invoice_with_no_lines_is_refused():
    with pytest.raises(ValueError, match="at least one line"):
        invoice_payload(_create(lines=[]))


async def test_an_error_body_that_is_no_fault_is_not_quoted():
    reply = _response(400, {"message": "echoed: Bearer secret-ish"})
    client, _ = _client(reply)

    with pytest.raises(QuickBooksError) as caught:
        await client.read(QuickBooksInvoice, "Invoice", "130")

    assert str(caught.value) == "QuickBooks error 400"
    # Kept for a caller that reads a structured code, which str() leaves out.
    assert caught.value.body == reply.content


async def test_a_rejected_token_in_a_block_run_is_the_users_to_fix():
    """A ValueError becomes BlockExecutionError, which the platform shows as the
    user's to fix; the status still reaches the reconnect card through the cause."""
    http = Mock()
    http.request = AsyncMock(return_value=_response(401, {"fault": {"error": []}}))
    block = QuickBooksGetInvoiceBlock()
    with (
        patch.object(QuickBooksClient, "raw_requests", return_value=http),
        pytest.raises(BlockExecutionError) as caught,
    ):
        async for _ in block.execute(
            {"credentials": TEST_CREDENTIALS_INPUT, "invoice_id": "130"},
            credentials=TEST_CREDENTIALS,
            execution_context=ExecutionContext(),
        ):
            pass

    assert credential_rejection_status(caught.value) == 401
