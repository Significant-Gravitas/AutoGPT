"""Orders, the sales summary and the business, against a fake Clover."""

from datetime import datetime, timezone
from typing import Any
from unittest.mock import patch

import pytest

from backend.blocks.clover import sales
from backend.blocks.clover._fake_clover_test import (
    PROPERTIES,
    elements,
    fake_clover,
    reply,
    run,
)
from backend.blocks.clover.business import CloverGetBusinessBlock
from backend.blocks.clover.orders import CloverFindOrdersBlock
from backend.blocks.clover.sales import CloverSalesSummaryBlock

ORDERS = "GET /orders"
PAYMENTS = "GET /payments"
REFUNDS = "GET /refunds"


def ms(text: str) -> int:
    return round(datetime.fromisoformat(text).timestamp() * 1000)


NOW = datetime(2026, 11, 20, 18, 0, tzinfo=timezone.utc)
NOON = ms("2026-11-02T12:00:00-06:00")
DAY = ["createdTime>=1793599200000", "createdTime<1793685600000"]


def payment(id: str = "PAY-1", **fields: Any) -> dict[str, Any]:
    return {
        "id": id,
        "result": "SUCCESS",
        "createdTime": NOON,
        "amount": 5000,
        "taxAmount": 400,
        "tipAmount": 1000,
        **fields,
    }


def refund(id: str = "REF-1", **fields: Any) -> dict[str, Any]:
    return {"id": id, "createdTime": NOON, "amount": 2000, **fields}


def order(id: str = "ORDER-1", **fields: Any) -> dict[str, Any]:
    return {
        "id": id,
        "currency": "USD",
        "createdTime": NOON,
        "state": "locked",
        "paymentState": "PAID",
        "total": 5000,
        **fields,
    }


@pytest.fixture
def clover():
    with (
        fake_clover() as fake,
        patch("backend.blocks.clover._dates.utc_now", return_value=NOW),
    ):
        for route in (ORDERS, PAYMENTS, REFUNDS):
            fake.on_list(route)
        yield fake


async def orders(**inputs: Any) -> dict[str, Any]:
    return await run(CloverFindOrdersBlock(), **{"start_date": "2026-11-02", **inputs})


async def summary(**inputs: Any) -> dict[str, Any]:
    return await run(
        CloverSalesSummaryBlock(), **{"start_date": "2026-11-02", **inputs}
    )


async def test_an_order_shows_what_was_sold_and_paid(clover):
    lines = elements(
        {"name": "Flat white", "price": 425, "item": {"id": "ITEM-1"}, "unitQty": 1},
        {"name": "Beans", "price": 1200, "unitQty": 2500, "unitName": "lb"},
        {"name": "Large party", "price": 0, "isOrderFee": True, "note": None},
    )
    payments = elements(
        payment(), payment("DECLINED", result="FAIL"), payment("HELD", result="AUTH")
    )
    refunds = elements(refund(), refund("UNDONE", voided=True))
    clover.on_list(
        ORDERS, order(lineItems=lines, payments=payments, refunds=refunds, note=None)
    )

    (found,) = (await orders())["orders"]

    assert found["created_at"] == "2026-11-02T12:00:00-06:00"
    assert [
        (line["name"], line["price"], line["quantity"], line["is_service_charge"])
        for line in found["lines"]
    ] == [
        ("Flat white", "4.25", 1, False),
        ("Beans", "12.00", 2.5, False),
        ("Large party", "0.00", 1, True),
    ]
    assert found["lines"][0]["item_id"] == "ITEM-1"
    # A declined or held payment was not taken, and an undone refund not given.
    assert (found["total"], found["paid"], found["tips"], found["refunded"]) == (
        "50.00",
        "50.00",
        "10.00",
        "20.00",
    )
    assert len(found["payments"]) == 3
    assert found["incomplete"] is False


async def test_an_order_with_nothing_filled_in_still_shows(clover):
    bare = {"id": "ORDER-1", "total": None, "lineItems": None, "payments": {}}
    clover.on_list(ORDERS, bare)

    (found,) = (await orders())["orders"]

    assert (found["total"], found["lines"], found["currency"]) == ("0.00", [], "USD")


async def test_an_order_clover_cuts_short_says_so(clover):
    lines = elements(*[{"name": "Coffee", "price": 100}] * 100)
    clover.on_list(ORDERS, order(lineItems=lines))

    assert (await orders())["orders"][0]["incomplete"] is True


async def test_orders_are_asked_for_by_whole_days_where_the_business_is(clover):
    # Clocks go back there on 1 November 2026: a 25-hour day.
    await orders(start_date="2026-11-01", end_date="2026-11-02")

    (call,) = clover.sent(ORDERS)
    assert call["params"] == [
        ("filter", f"createdTime>={ms('2026-11-01T00:00:00-05:00')}"),
        ("filter", f"createdTime<{ms('2026-11-03T00:00:00-06:00')}"),
        ("expand", "lineItems,payments,refunds"),
        ("offset", "0"),
        ("limit", "51"),
    ]


async def test_pages_follow_on_even_while_new_orders_come_in(clover):
    clover.on_list(ORDERS, order("A"), order("B"), order("C"))

    first = await orders(start_date="2026-11-20", page_size=2)
    with patch(
        "backend.blocks.clover._dates.utc_now",
        return_value=datetime(2026, 11, 20, 19, 0, tzinfo=timezone.utc),
    ):
        second = await orders(
            start_date="2026-11-20", page_size=2, cursor=first["next_cursor"]
        )

    assert [o["id"] for o in first["orders"] + second["orders"]] == ["A", "B", "C"]
    assert (first["has_more"], second["has_more"]) == (True, False)
    assert "next_cursor" not in second
    # The second page is of the same time, so nothing is pushed along.
    asked = clover.filters(ORDERS)
    assert asked[0] == asked[1]
    assert asked[0][1] == f"createdTime<{round(NOW.timestamp() * 1000)}"


async def test_a_payment_status_is_looked_for_across_pages(clover):
    paid = [order(f"PAID-{n}") for n in range(150)]
    clover.on_list(ORDERS, *paid, order("TAB", paymentState="OPEN"))

    found = await orders(payment_status="open")

    assert [o["id"] for o in found["orders"]] == ["TAB"]
    assert found["has_more"] is False


async def test_no_match_is_skipped_when_a_page_holds_more_than_asked_for(clover):
    clover.on_list(ORDERS, *[order(f"ORDER-{n}") for n in range(120)])

    first = await orders(payment_status="paid", page_size=1)
    second = await orders(
        payment_status="paid", page_size=1, cursor=first["next_cursor"]
    )

    ids = [o["id"] for o in first["orders"] + second["orders"]]
    assert ids == [f"ORDER-{n}" for n in range(120)]


@pytest.mark.parametrize(
    "inputs, problem",
    [
        ({"end_date": "2026-11-01"}, "before the start"),
        ({"start_date": "2026-11-21"}, "has not started yet"),
        ({"start_date": "2026-01-01", "end_date": "2026-04-01"}, "at most 89 days"),
        ({"cursor": "page-2"}, "Use next_cursor"),
    ],
)
async def test_inputs_that_make_no_sense_are_refused(clover, inputs, problem):
    with pytest.raises(Exception, match=problem):
        await orders(**inputs)

    assert clover.sent(ORDERS) == []


async def test_the_summary_adds_up_a_day(clover):
    clover.on_list(
        PAYMENTS,
        payment("A"),
        payment("CASH", tipAmount=None, taxAmount=None),
        payment("DECLINED", result="FAIL"),
        payment("CANCELLED", result="VOIDED"),
        payment("HELD", result="AUTH"),
        payment("WAITING", result="PENDING"),
    )
    clover.on_list(
        REFUNDS,
        refund(),
        refund("WAITING", amount=500, status="PENDING"),
        refund("DECLINED", status="FAIL"),
        refund("UNDONE", voided=True),
    )
    credits = elements(
        {"id": "CREDIT-1", "createdTime": NOON, "amount": 300, "result": "SUCCESS"},
        {"id": "CREDIT-2", "createdTime": NOON, "amount": 900, "voided": True},
        {"id": "CREDIT-3", "createdTime": NOON, "amount": 900, "result": "FAIL"},
    )
    clover.on_list(ORDERS, order(), order("GOODWILL", credits=credits))

    assert await summary() == {
        "gross": "100.00",
        "tax": "4.00",
        "tips": "10.00",
        "refunds": "25.00",
        "manual_refunds": "3.00",
        "net": "82.00",
        "payment_count": 2,
        "refund_count": 3,
        "unfinished_count": 2,
        "currency": "USD",
        "time_zone": "America/Chicago",
    }
    for route in (PAYMENTS, REFUNDS, ORDERS):
        assert clover.filters(route)[0] == DAY


async def test_a_day_has_exact_edges(clover):
    """Checked here too, in case Clover rounds or drops a filter."""
    edges = {
        "BEFORE": "2026-11-01T23:59:59.999-06:00",
        "FIRST": "2026-11-02T00:00:00-06:00",
        "LAST": "2026-11-02T23:59:59.999-06:00",
        "AFTER": "2026-11-03T00:00:00-06:00",
    }
    clover.on_list(
        PAYMENTS, *[payment(id, createdTime=ms(at)) for id, at in edges.items()]
    )
    clover.on_list(
        REFUNDS, *[refund(id, createdTime=ms(at)) for id, at in edges.items()]
    )

    totals = await summary()

    assert (totals["payment_count"], totals["refund_count"]) == (2, 2)


async def test_a_long_period_is_asked_for_in_pieces_clover_answers_in_full(clover):
    await summary(start_date="2025-11-20", end_date="2026-11-20")

    asked = [
        [int(value.lstrip("createdTime<>=")) for value in filters]
        for filters in clover.filters(PAYMENTS)
    ]
    assert asked[0][0] == ms("2025-11-20T00:00:00-06:00")
    assert asked[-1][1] == round(NOW.timestamp() * 1000)
    assert all(end - start < 90 * 24 * 3600 * 1000 for start, end in asked)
    assert [end for _, end in asked[:-1]] == [start for start, _ in asked[1:]]


async def test_every_page_of_a_busy_day_is_added_up(clover):
    clover.on_list(PAYMENTS, *[payment(f"PAY-{n}", amount=100) for n in range(2300)])

    assert (await summary())["gross"] == "2300.00"


async def test_a_short_page_is_not_taken_for_the_last(clover):
    with patch.object(sales, "_BATCH_SIZE", 2):
        clover._lists.pop(PAYMENTS)
        clover.on(
            PAYMENTS,
            elements(payment("A")),
            elements(payment("B")),
            elements(),
        )

        assert (await summary())["payment_count"] == 2


async def test_a_payment_listed_twice_counts_once(clover):
    clover.on_list(PAYMENTS, payment("A"), payment("A"))

    assert (await summary())["payment_count"] == 1


async def test_too_many_payments_gives_no_total_at_all(clover):
    clover.on_list(PAYMENTS, *[payment(f"PAY-{n}") for n in range(10)])

    with (
        patch.object(sales, "MAX_SUMMARY_PAGES", 3),
        patch.object(sales, "_BATCH_SIZE", 2),
        pytest.raises(Exception, match="no total. Use fewer days"),
    ):
        await summary()


async def test_all_lists_and_days_of_a_summary_share_one_limit(clover):
    """Each list alone stays within it."""
    clover.on_list(PAYMENTS, *[payment(f"PAY-{n}") for n in range(4)])
    clover.on_list(REFUNDS, *[refund(f"REF-{n}") for n in range(4)])

    with patch.object(sales, "_BATCH_SIZE", 2):
        with patch.object(sales, "MAX_SUMMARY_PAGES", 7):
            assert (await summary())["payment_count"] == 4
        clover.calls.clear()
        with (
            patch.object(sales, "MAX_SUMMARY_PAGES", 6),
            pytest.raises(Exception, match="no total. Use fewer days"),
        ):
            await summary()

    routes = (PAYMENTS, REFUNDS, ORDERS)
    assert sum(len(clover.sent(route)) for route in routes) == 6


async def test_manual_refunds_clover_cut_short_give_no_total(clover):
    credits = elements(
        *(
            {"id": f"C{n}", "createdTime": ms("2026-11-02T09:00:00-06:00"), "amount": 1}
            for n in range(100)
        )
    )
    clover.on_list(ORDERS, order("GOODWILL", credits=credits))

    with pytest.raises(Exception, match="more manual refunds"):
        await summary()


async def test_a_list_that_fails_gives_no_partial_total(clover):
    clover.on_list(PAYMENTS, payment())
    clover._lists.pop(REFUNDS)
    clover.on(REFUNDS, reply({}, 500))

    with pytest.raises(Exception, match="Clover's API failed"):
        await summary()


async def test_yen_has_no_decimals(clover):
    clover.on("GET /properties", {"timezone": "Asia/Tokyo", "defaultCurrency": "JPY"})
    at = ms("2026-11-02T12:00:00+09:00")
    clover.on_list(PAYMENTS, payment(amount=1200, tipAmount=None, createdTime=at))

    assert (await summary())["net"] == "1200"


async def test_the_business_says_its_name_and_time_zone(clover):
    clover.on("GET ", {"id": "MOCKMERCHANT1", "name": "Corner Coffee"})
    clover.on("GET /properties", {**PROPERTIES, "vat": True})

    assert await run(CloverGetBusinessBlock()) == {
        "business": {
            "merchant_id": "MOCKMERCHANT1",
            "name": "Corner Coffee",
            "time_zone": "America/Chicago",
            "currency": "USD",
            "prices_include_tax": True,
        },
        "name": "Corner Coffee",
        "time_zone": "America/Chicago",
    }


@pytest.mark.parametrize(
    "properties, problem",
    [
        ({**PROPERTIES, "timezone": None}, "time zone"),
        ({**PROPERTIES, "timezone": "Main Street"}, "time zone"),
        ({**PROPERTIES, "timezone": "../../etc/passwd"}, "time zone"),
        ({**PROPERTIES, "defaultCurrency": None}, "currency"),
    ],
)
async def test_an_unknown_time_zone_or_currency_is_never_guessed(
    clover, properties, problem
):
    clover.on("GET /properties", properties)

    with pytest.raises(Exception, match=problem):
        await summary()

    assert clover.sent(PAYMENTS) == []
