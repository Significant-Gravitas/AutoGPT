"""Drafting, sending and finding invoices against a fake Square."""

from datetime import datetime, timezone
from typing import Any
from unittest.mock import patch

import pytest

from backend.blocks._base import Block
from backend.blocks.square._api import CHECK_BEFORE_RETRY
from backend.blocks.square._fake_square_test import (
    LOCATION,
    fake_square,
    refusal,
    reply,
    run,
    usd,
)
from backend.blocks.square.create_invoice import SquareCreateInvoiceBlock
from backend.blocks.square.invoices import (
    SquareFindInvoicesBlock,
    SquareGetInvoiceBlock,
    SquarePublishInvoiceBlock,
)
from backend.util.exceptions import BlockUnknownError

CUSTOMER = "GET /v2/customers/CUST-SAM"
ORDER = "POST /v2/orders"
INVOICE = "POST /v2/invoices"
SEARCH = "POST /v2/invoices/search"
ONE = "GET /v2/invoices/inv:0-1"
PUBLISH = "POST /v2/invoices/inv:0-1/publish"
NOW = datetime(2026, 11, 20, 3, 0, tzinfo=timezone.utc)
SAM = {"id": "CUST-SAM", "given_name": "Sam", "email_address": "sam@example.com"}


def invoice(id: str = "inv:0-1", **fields: Any) -> dict[str, Any]:
    return {
        "id": id,
        "version": 3,
        "status": "DRAFT",
        "invoice_number": "0000042",
        "location_id": "LOC-MAIN",
        "order_id": "ORDER-1",
        "timezone": "America/Chicago",
        "delivery_method": "EMAIL",
        "primary_recipient": {
            "customer_id": "CUST-SAM",
            "given_name": "Sam",
            "family_name": "Patel",
        },
        "payment_requests": [request()],
        **fields,
    }


def request(due: str = "2026-12-01", total: int = 45000, paid: int = 0, **fields: Any):
    return {
        "request_type": "BALANCE",
        "due_date": due,
        "computed_amount_money": usd(total),
        "total_completed_amount_money": usd(paid),
        "automatic_payment_source": "NONE",
        **fields,
    }


@pytest.fixture
def square():
    with (
        fake_square() as fake,
        patch("backend.blocks.square.invoices.utc_now", return_value=NOW),
        patch("backend.blocks.square.create_invoice.utc_now", return_value=NOW),
    ):
        fake.on(CUSTOMER, {"customer": SAM})
        fake.on(ORDER, {"order": {"id": "ORDER-1"}})
        fake.on(INVOICE, {"invoice": invoice()})
        yield fake


async def draft(node_exec_id: str = "run-1", **inputs):
    details = {
        "customer_id": "CUST-SAM",
        "lines": [{"name": "Painting", "quantity": 6, "unit_price": 75}],
        "due_date": "2026-12-01",
    }
    return await run(SquareCreateInvoiceBlock(), node_exec_id, **{**details, **inputs})


async def test_a_draft_is_an_order_then_an_invoice_for_it(square):
    result = await draft(
        lines=[
            {"name": "Labor", "quantity": 1.5, "unit": "hour", "unit_price": 19.99},
            {"variation_id": "VAR-1", "quantity": 2, "note": "Blue"},
            {"variation_id": "VAR-2", "unit_price": 5},
        ],
        title="Kitchen repaint",
        message="Thank you!",
        tax_percent=8.25,
        payment_methods=["card", "bank_account"],
    )

    (order,) = square.sent(ORDER)
    assert order["json"]["order"] == {
        "location_id": "LOC-MAIN",
        "customer_id": "CUST-SAM",
        "line_items": [
            {
                "name": "Labor",
                "quantity": "1.5",
                "base_price_money": usd(1999),
                "quantity_unit": {
                    "measurement_unit": {
                        "custom_unit": {"name": "hour", "abbreviation": "hour"}
                    },
                    "precision": 1,
                },
            },
            {"catalog_object_id": "VAR-1", "quantity": "2", "note": "Blue"},
            {
                "catalog_object_id": "VAR-2",
                "quantity": "1",
                "base_price_money": usd(500),
            },
        ],
        "taxes": [
            {
                "uid": "tax",
                "name": "Tax",
                "type": "ADDITIVE",
                "percentage": "8.25",
                "scope": "ORDER",
            }
        ],
    }
    (made,) = square.sent(INVOICE)
    assert made["json"]["invoice"] == {
        "location_id": "LOC-MAIN",
        "order_id": "ORDER-1",
        "primary_recipient": {"customer_id": "CUST-SAM"},
        "payment_requests": [{"request_type": "BALANCE", "due_date": "2026-12-01"}],
        "delivery_method": "EMAIL",
        "accepted_payment_methods": {"card": True, "bank_account": True},
        "title": "Kitchen repaint",
        "description": "Thank you!",
    }
    assert (result["invoice_id"], result["total"]) == ("inv:0-1", "450.00")
    assert (result["invoice"]["status"], result["invoice"]["owed"]) == ("DRAFT", "0.00")


async def test_running_the_same_step_again_cannot_make_a_second_invoice(square):
    await draft("run-1")
    await draft("run-1")
    await draft("run-2")

    orders = [call["json"]["idempotency_key"] for call in square.sent(ORDER)]
    invoices = [call["json"]["idempotency_key"] for call in square.sent(INVOICE)]
    assert orders[0] == orders[1] != orders[2]
    assert invoices[0] == invoices[1] != invoices[2]
    assert orders[0] != invoices[0]


async def test_a_refused_invoice_says_which_order_was_left_behind(square):
    square.on(INVOICE, refusal("BAD_REQUEST", "Cash App is not supported here"))

    with pytest.raises(Exception) as raised:
        await draft(payment_methods=["cash_app_pay"])

    message = str(raised.value)
    assert "Cash App is not supported here" in message
    assert "made an order for the invoice, ORDER-1" in message
    assert "No invoice was made" in message
    assert CHECK_BEFORE_RETRY not in message


@pytest.mark.parametrize("answer", [TimeoutError(), reply({}, 503)])
async def test_an_unconfirmed_invoice_says_to_check_and_names_the_order(square, answer):
    square.on(INVOICE, answer)

    with pytest.raises(Exception) as raised:
        await draft()

    assert CHECK_BEFORE_RETRY in str(raised.value)
    assert "ORDER-1" in str(raised.value)
    assert "may have made the draft" in str(raised.value)


async def test_a_refused_retry_does_not_claim_that_no_invoice_was_made(square):
    square.on(INVOICE, TimeoutError(), refusal("BAD_REQUEST", "Not now"))

    with pytest.raises(Exception) as raised:
        await draft()

    message = str(raised.value)
    assert "Not now" in message and CHECK_BEFORE_RETRY in message
    assert "may have made the draft" in message
    assert "No invoice was made" not in message


async def test_a_square_outage_stays_a_server_error(square):
    square.on(INVOICE, reply({}, 503))

    # Not a BlockExecutionError, which would call it the user's to fix.
    with pytest.raises(BlockUnknownError, match="ORDER-1"):
        await draft()


@pytest.mark.parametrize(
    "inputs, problem",
    [
        ({"due_date": "2026-11-18"}, "already passed"),
        ({"lines": [{"name": "Tea", "unit_price": 1.005}]}, "2 decimal places"),
        ({"lines": [{"name": "Tea"}]}, "unit_price"),
        ({"lines": [{"name": "Tea", "unit_price": float("nan")}]}, "finite"),
        ({"lines": [{"name": "Tea", "unit_price": float("inf")}]}, "finite"),
        (
            {"lines": [{"name": "T", "unit_price": 5, "quantity": float("inf")}]},
            "finite",
        ),
        ({"lines": [{"unit_price": 5}]}, "either a name or a variation_id"),
        ({"lines": [{"variation_id": "V", "unit": "hour"}]}, "leave unit empty"),
        ({"lines": []}, "lines"),
        ({"payment_methods": []}, "payment_methods"),
    ],
)
async def test_what_square_would_refuse_leaves_nothing_behind(square, inputs, problem):
    with pytest.raises(Exception, match=problem):
        await draft(**inputs)

    assert square.sent(ORDER) == []


async def test_due_today_is_today_at_the_location(square):
    # It is still 19 November in Chicago.
    assert (await draft(due_date="2026-11-19"))["invoice_id"] == "inv:0-1"


async def test_a_closed_location_can_not_bill(square):
    square.on("GET /v2/locations", {"locations": [{**LOCATION, "status": "INACTIVE"}]})

    with pytest.raises(Exception, match="closed in Square"):
        await draft(location="Main Street")

    assert square.sent(ORDER) == []


async def test_a_customer_without_an_email_can_only_be_sent_a_link(square):
    square.on(CUSTOMER, {"customer": {**SAM, "email_address": None}})

    with pytest.raises(Exception, match="no email address"):
        await draft()
    assert square.sent(ORDER) == []

    await draft(delivery="share_link")
    (made,) = square.sent(INVOICE)
    assert made["json"]["invoice"]["delivery_method"] == "SHARE_MANUALLY"


async def test_an_unknown_customer_is_named_as_the_problem(square):
    square.on(CUSTOMER, refusal("NOT_FOUND", status=404))

    with pytest.raises(Exception, match="no customer with that ID"):
        await draft()


async def test_publishing_sends_the_draft_as_it_was_last_saved(square):
    link = "https://squareup.com/pay-invoice/1"
    square.on(ONE, {"invoice": invoice()})
    square.on(PUBLISH, {"invoice": invoice(status="UNPAID", public_url=link)})

    result = await run(SquarePublishInvoiceBlock(), invoice_id=" inv:0-1 ")

    (call,) = square.sent(PUBLISH)
    assert call["json"].pop("idempotency_key")
    assert call["json"] == {"version": 3}
    assert (result["status"], result["sent_by_square"]) == ("UNPAID", True)
    assert result["payment_url"] == link
    assert result["invoice"]["owed"] == "450.00"


async def test_a_draft_changed_after_it_was_looked_over_is_not_sent(square):
    square.on(ONE, {"invoice": invoice()}, {"invoice": invoice(version=4)})
    square.on("GET /v2/orders/ORDER-1", {"order": {}})
    square.on(PUBLISH, {"invoice": invoice(status="UNPAID")})
    seen = (await run(SquareGetInvoiceBlock(), invoice_id="inv:0-1"))["invoice"]

    publish = SquarePublishInvoiceBlock()
    with pytest.raises(Exception, match="changed since version 3 .* now version 4"):
        await run(publish, invoice_id="inv:0-1", reviewed_version=seen["version"])
    assert square.sent(PUBLISH) == []

    await run(publish, invoice_id="inv:0-1", reviewed_version=4)
    assert len(square.sent(PUBLISH)) == 1


async def test_a_lost_reply_does_not_send_the_invoice_twice(square):
    square.on(ONE, {"invoice": invoice()})
    square.on(PUBLISH, TimeoutError(), {"invoice": invoice(status="UNPAID")})

    await run(SquarePublishInvoiceBlock(), invoice_id="inv:0-1")

    first, second = square.sent(PUBLISH)
    assert first["json"] == second["json"]


async def test_an_invoice_to_share_by_hand_is_not_called_sent(square):
    square.on(ONE, {"invoice": invoice()})
    square.on(
        PUBLISH,
        {"invoice": invoice(status="UNPAID", delivery_method="SHARE_MANUALLY")},
    )

    result = await run(SquarePublishInvoiceBlock(), invoice_id="inv:0-1")

    assert result["sent_by_square"] is False


@pytest.mark.parametrize(
    "fields, problem",
    [
        ({"status": "UNPAID"}, "already UNPAID"),
        (
            {"payment_requests": [request(automatic_payment_source="CARD_ON_FILE")]},
            "saved card",
        ),
    ],
)
async def test_nothing_is_published_twice_or_charged(square, fields, problem):
    square.on(ONE, {"invoice": invoice(**fields)})

    with pytest.raises(Exception, match=problem):
        await run(SquarePublishInvoiceBlock(), invoice_id="inv:0-1")

    assert square.sent(PUBLISH) == []


async def test_one_invoice_comes_with_what_it_bills_for(square):
    square.on(ONE, {"invoice": invoice(status="PARTIALLY_PAID")})
    square.on(
        "GET /v2/orders/ORDER-1",
        {
            "order": {
                "line_items": [
                    {
                        "name": "Haircut",
                        "variation_name": "Long",
                        "quantity": "2",
                        "base_price_money": usd(6500),
                        "total_money": usd(14073),
                    }
                ]
            }
        },
    )

    result = await run(SquareGetInvoiceBlock(), invoice_id="inv:0-1")

    assert result["lines"] == [
        {
            "name": "Haircut",
            "variation": "Long",
            "note": "",
            "quantity": "2",
            "unit_price": "65.00",
            "total": "140.73",
        }
    ]


async def test_a_deposit_and_balance_add_up(square):
    parts = [request("2026-11-10", 10000, 10000), request("2026-12-01", 35000, 5000)]
    square.on(
        SEARCH, {"invoices": [invoice(status="PARTIALLY_PAID", payment_requests=parts)]}
    )

    (found,) = (await run(SquareFindInvoicesBlock()))["invoices"]

    assert (found["total"], found["paid"], found["owed"]) == (
        "450.00",
        "150.00",
        "300.00",
    )
    # The deposit is settled, so only the balance is still due.
    assert (found["due_date"], found["overdue"]) == ("2026-12-01", False)


async def test_invoices_are_searched_at_the_location_for_the_customer(square):
    square.on(SEARCH, {"invoices": [invoice()], "cursor": "page-2"})

    found = await run(SquareFindInvoicesBlock(), customer_id="CUST-SAM", page_size=1)

    (call,) = square.sent(SEARCH)
    assert call["json"] == {
        "query": {
            "filter": {"location_ids": ["LOC-MAIN"], "customer_ids": ["CUST-SAM"]},
            "sort": {"field": "INVOICE_SORT_DATE", "order": "DESC"},
        },
        "limit": 1,
    }
    assert (found["has_more"], found["next_cursor"]) == (True, "page-2")


@pytest.mark.parametrize(
    "status, expected",
    [
        ("any", ["draft", "late", "today", "paid", "void"]),
        ("draft", ["draft"]),
        ("unpaid", ["late", "today"]),
        # It is still the 19th in Chicago, so an invoice due then is not late.
        ("overdue", ["late"]),
        ("paid", ["paid"]),
        ("canceled", ["void"]),
    ],
)
async def test_invoices_are_picked_by_status(square, status, expected):
    due_18th, due_19th = [request("2026-11-18")], [request("2026-11-19")]
    square.on(
        SEARCH,
        {
            "invoices": [
                invoice("draft", payment_requests=due_18th),
                invoice("late", status="UNPAID", payment_requests=due_18th),
                invoice("today", status="UNPAID", payment_requests=due_19th),
                invoice("paid", status="PAID", payment_requests=due_18th),
                invoice("void", status="CANCELED", payment_requests=due_18th),
            ]
        },
    )

    found = await run(SquareFindInvoicesBlock(), status=status)

    assert [each["id"] for each in found["invoices"]] == expected


@pytest.mark.parametrize("block", [SquareGetInvoiceBlock, SquarePublishInvoiceBlock])
async def test_a_blank_invoice_id_is_refused(square, block: type[Block]):
    with pytest.raises(Exception, match="not a Square ID"):
        await run(block(), invoice_id="  ")
