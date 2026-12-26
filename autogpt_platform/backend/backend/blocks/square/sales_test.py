"""Payments and the sales summary against a fake Square."""

from datetime import datetime, timezone
from typing import Any
from unittest.mock import patch

import pytest

from backend.blocks.square import sales
from backend.blocks.square._fake_square_test import (
    LOCATION,
    SECOND_LOCATION,
    fake_square,
    reply,
    run,
    usd,
)
from backend.blocks.square._paging import MAX_SCAN_PAGES
from backend.blocks.square.payments import SquareFindPaymentsBlock
from backend.blocks.square.sales import SquareSalesSummaryBlock

PAYMENTS = "GET /v2/payments"
REFUNDS = "GET /v2/refunds"
NOW = datetime(2026, 11, 20, 18, 0, tzinfo=timezone.utc)


def payment(id: str = "PAY-1", **fields: Any) -> dict[str, Any]:
    return {
        "id": id,
        "status": "COMPLETED",
        "created_at": "2026-11-02T18:00:00.524Z",
        "amount_money": usd(5000),
        "tip_money": usd(1000),
        "total_money": usd(6000),
        "processing_fee": [{"amount_money": usd(186), "type": "INITIAL"}],
        "source_type": "CARD",
        "card_details": {"card": {"card_brand": "VISA", "last_4": "1111"}},
        "customer_id": "CUST-SAM",
        "location_id": "LOC-MAIN",
        **fields,
    }


def refund(**fields: Any) -> dict[str, Any]:
    return {
        "id": "REF-1",
        "status": "COMPLETED",
        "created_at": "2026-11-02T19:00:00Z",
        "amount_money": usd(2000),
        "payment_id": "PAY-1",
        **fields,
    }


@pytest.fixture
def square():
    with (
        fake_square() as fake,
        patch("backend.blocks.square._dates.utc_now", return_value=NOW),
    ):
        fake.on(REFUNDS, {})
        yield fake


async def summary(**inputs):
    return await run(
        SquareSalesSummaryBlock(), **{"start_date": "2026-11-02", **inputs}
    )


async def test_a_payment_shows_its_tip_fees_refunds_and_local_time(square):
    fees = [
        {"amount_money": usd(186), "type": "INITIAL"},
        {"amount_money": usd(-6), "type": "ADJUSTMENT"},
    ]
    square.on(
        PAYMENTS,
        {
            "payments": [
                payment(
                    processing_fee=fees,
                    refunded_money=usd(2000),
                    app_fee_money=usd(50),
                )
            ]
        },
    )

    found = await run(SquareFindPaymentsBlock(), start_date="2026-11-02")

    (paid,) = found["payments"]
    assert (paid["amount"], paid["tip"], paid["total"]) == ("50.00", "10.00", "60.00")
    assert (paid["fees"], paid["refunded"]) == ("2.30", "20.00")
    assert paid["created_at"] == "2026-11-02T12:00:00-06:00"
    assert (paid["card_brand"], paid["card_last_4"]) == ("VISA", "1111")


async def test_payments_are_asked_for_by_local_days_at_the_location(square):
    square.on(PAYMENTS, {"payments": [payment()], "cursor": "page-2"})

    # Clocks go back at this location on 1 November 2026: a 25-hour day.
    found = await run(
        SquareFindPaymentsBlock(),
        start_date="2026-11-01",
        end_date="2026-11-01",
        page_size=1,
    )

    (call,) = square.sent(PAYMENTS)
    assert call["params"] == {
        "location_id": "LOC-MAIN",
        "begin_time": "2026-11-01T05:00:00Z",
        # Square would include a payment made exactly at midnight.
        "end_time": "2026-11-02T05:59:59.999Z",
        "limit": "1",
    }
    assert (found["has_more"], found["next_cursor"]) == (True, "page-2")


async def test_an_old_end_date_alone_covers_the_year_up_to_it(square):
    square.on(PAYMENTS, {})

    await run(SquareFindPaymentsBlock(), end_date="2024-12-31")

    (call,) = square.sent(PAYMENTS)
    assert call["params"]["begin_time"] == "2024-01-01T06:00:00Z"
    assert call["params"]["end_time"] == "2025-01-01T05:59:59.999Z"


async def test_a_status_or_customer_is_looked_for_across_pages(square):
    square.on(
        PAYMENTS,
        {
            "payments": [
                payment("OTHER-PERSON", customer_id="CUST-KIM"),
                payment("FAILED", status="FAILED"),
            ],
            "cursor": "page-2",
        },
        {"payments": [payment("MATCH")]},
    )

    found = await run(
        SquareFindPaymentsBlock(), status="completed", customer_id="CUST-SAM"
    )

    assert [paid["id"] for paid in found["payments"]] == ["MATCH"]
    assert found["has_more"] is False


async def test_no_match_is_skipped_when_a_page_holds_more_than_asked_for(square):
    square.on(
        PAYMENTS,
        {"payments": [payment("A"), payment("B"), payment("C")], "cursor": "page-2"},
    )

    found = await run(SquareFindPaymentsBlock(), status="completed", page_size=1)

    assert [paid["id"] for paid in found["payments"]] == ["A", "B", "C"]
    assert found["next_cursor"] == "page-2"


async def test_a_long_search_stops_and_says_there_is_more(square):
    square.on(PAYMENTS, {"payments": [payment()], "cursor": "more"})

    found = await run(SquareFindPaymentsBlock(), customer_id="CUST-NOBODY")

    assert found["payments"] == []
    assert (found["has_more"], found["next_cursor"]) == (True, "more")
    assert len(square.sent(PAYMENTS)) == MAX_SCAN_PAGES


@pytest.mark.parametrize("wanted", ["mall kiosk", "LOC-MALL"])
async def test_a_location_can_be_named_or_given_by_id(square, wanted):
    square.on("GET /v2/locations", {"locations": [LOCATION, SECOND_LOCATION]})
    square.on(PAYMENTS, {})

    await run(SquareFindPaymentsBlock(), location=wanted)

    (call,) = square.sent(PAYMENTS)
    assert call["params"]["location_id"] == "LOC-MALL"


@pytest.mark.parametrize(
    "wanted, question",
    [
        ("", r"2 locations: Main Street \(LOC-MAIN\), Mall Kiosk .* Which one"),
        ("Airport", "no location 'Airport'"),
    ],
)
async def test_with_several_locations_it_asks_which(square, wanted, question):
    square.on("GET /v2/locations", {"locations": [LOCATION, SECOND_LOCATION]})

    with pytest.raises(Exception, match=question):
        await run(SquareFindPaymentsBlock(), location=wanted)

    assert square.sent(PAYMENTS) == []


async def test_the_summary_adds_up_a_day(square):
    square.on(
        PAYMENTS,
        {"payments": [payment("A")], "cursor": "page-2"},
        {
            "payments": [
                payment(
                    "CASH", source_type="CASH", processing_fee=None, tip_money=None
                ),
                payment("NO-FEE-YET", processing_fee=None),
                payment("HELD", status="APPROVED"),
                payment("FAILED", status="FAILED"),
            ]
        },
    )
    returned_fee = [{"amount_money": usd(-60), "type": "INITIAL"}]
    square.on(
        REFUNDS,
        {
            "refunds": [
                refund(processing_fee=returned_fee, app_fee_money=usd(10)),
                refund(status="PENDING", amount_money=usd(500)),
                refund(status="REJECTED"),
                refund(status="FAILED"),
            ]
        },
    )

    assert await summary() == {
        "gross": "150.00",
        "tips": "20.00",
        "refunds": "25.00",
        "fees": "1.16",
        "net": "143.84",
        "payment_count": 3,
        "refund_count": 2,
        "missing_fee_count": 1,
        "currency": "USD",
        "time_zone": "America/Chicago",
        "location_name": "Main Street",
    }


async def test_a_day_is_the_locations_own_and_its_edges_are_exact(square):
    edges = {
        "BEFORE": "2026-11-02T05:59:59.999Z",
        "FIRST": "2026-11-02T06:00:00.000Z",
        "LAST": "2026-11-03T05:59:59.999Z",
        "AFTER": "2026-11-03T06:00:00.000Z",
    }
    square.on(
        PAYMENTS,
        {"payments": [payment(id, created_at=at) for id, at in edges.items()]},
    )

    assert (await summary())["payment_count"] == 2

    (call,) = square.sent(PAYMENTS)
    assert call["params"]["begin_time"] == "2026-11-02T06:00:00Z"
    assert call["params"]["end_time"] == "2026-11-03T06:00:00Z"


async def test_a_day_still_under_way_is_added_up_to_one_moment(square):
    """A sale refunded while the lists are read must not count as a refund alone."""
    later = "2026-11-20T18:00:01Z"
    earlier = "2026-11-20T17:59:59Z"
    square.on(PAYMENTS, {"payments": [payment(created_at=earlier)]})
    square.on(REFUNDS, {"refunds": [refund(created_at=later)]})

    totals = await summary(start_date="2026-11-20")

    for route in (PAYMENTS, REFUNDS):
        (call,) = square.sent(route)
        assert call["params"]["end_time"] == "2026-11-20T18:00:00Z"
    assert (totals["gross"], totals["refunds"]) == ("50.00", "0.00")


async def test_yen_has_no_decimals(square):
    yen = {**LOCATION, "currency": "JPY", "timezone": "Asia/Tokyo"}
    square.on("GET /v2/locations", {"locations": [yen]})
    amounts = {
        "amount_money": {"amount": 1200, "currency": "JPY"},
        "tip_money": None,
        "processing_fee": [{"amount_money": {"amount": 39, "currency": "JPY"}}],
        "created_at": "2026-11-02T03:00:00Z",
    }
    square.on(PAYMENTS, {"payments": [payment(**amounts)]})

    totals = await summary()

    assert (totals["gross"], totals["fees"], totals["net"]) == ("1200", "39", "1161")


async def test_a_payment_in_another_currency_gives_no_total(square):
    cad = {"amount": 5000, "currency": "CAD"}
    square.on(PAYMENTS, {"payments": [payment(), payment("CAD", amount_money=cad)]})

    with pytest.raises(Exception, match="payments in CAD as well as USD"):
        await summary()


async def test_too_many_payments_gives_no_total_at_all(square):
    square.on(PAYMENTS, {"payments": [payment()], "cursor": "more"})

    with patch.object(sales, "MAX_SUMMARY_PAGES", 3):
        with pytest.raises(Exception, match="more payments or refunds .* fewer days"):
            await summary(end_date="2026-11-10")

    assert len(square.sent(PAYMENTS)) == 3


async def test_a_page_that_fails_gives_no_partial_total(square):
    square.on(PAYMENTS, {"payments": [payment()], "cursor": "page-2"}, reply({}, 500))

    with pytest.raises(Exception, match="Square's API failed"):
        await summary()


@pytest.mark.parametrize(
    "days, problem",
    [
        ({"start_date": "2026-11-05", "end_date": "2026-11-02"}, "before the start"),
        ({"start_date": "2026-11-21"}, "has not started yet"),
    ],
)
async def test_days_that_make_no_sense_are_refused(square, days, problem):
    with pytest.raises(Exception, match=problem):
        await summary(**days)

    assert square.sent(PAYMENTS) == []
