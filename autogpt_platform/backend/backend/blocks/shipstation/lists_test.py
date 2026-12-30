from copy import deepcopy

import pytest

from backend.blocks.shipstation._fake_shipstation_test import (
    SANDBOX_KEY,
    fake_shipstation,
    page,
    reply,
    run,
)
from backend.blocks.shipstation._labels import TEST_LABEL_REPLY
from backend.blocks.shipstation.fulfillments import ShipStationListFulfillmentsBlock
from backend.blocks.shipstation.inventory import ShipStationListInventoryBlock
from backend.blocks.shipstation.labels import ShipStationListLabelsBlock
from backend.blocks.shipstation.shipments import ShipStationListShipmentsBlock
from backend.util.exceptions import BlockExecutionError

LISTS = {
    "shipments": (ShipStationListShipmentsBlock, "created_at"),
    "labels": (ShipStationListLabelsBlock, "created_at"),
    "fulfillments": (ShipStationListFulfillmentsBlock, "create_date"),
}
STOCK = "GET /inventory"
WAREHOUSES = "GET /inventory_warehouses"
every_list = pytest.mark.parametrize("name", LISTS)


def label(label_id: str, **changes) -> dict:
    return {**deepcopy(TEST_LABEL_REPLY), "label_id": label_id, **changes}


@every_list
async def test_days_are_the_shops_and_the_last_one_counts_whole(name):
    block, field = LISTS[name]
    with fake_shipstation() as fake:
        fake.on(f"GET /{name}", page(name, []))
        await run(
            block(),
            start_date="2026-10-31",
            end_date="2026-11-01",
            time_zone="America/Chicago",
        )
    params = fake.calls[0][1]["params"]
    # Clocks go back on 1 November, so the days start at UTC-5 and end at UTC-6.
    assert params[f"{field}_start"] == "2026-10-31T05:00:00.000Z"
    assert params[f"{field}_end"] == "2026-11-02T05:59:59.999Z"
    assert (params["sort_by"], params["sort_dir"]) == ("created_at", "desc")


@every_list
@pytest.mark.parametrize(
    ("inputs", "says"),
    [
        ({"start_date": "2026-11-01"}, "time_zone"),
        ({"end_date": "2026-11-01"}, "time_zone"),
        ({"start_date": "2026-11-01", "time_zone": "Texas"}, "not a time zone"),
        (
            {
                "start_date": "2026-11-02",
                "end_date": "2026-11-01",
                "time_zone": "Europe/London",
            },
            "before the start",
        ),
        ({"end_date": "9999-12-31", "time_zone": "America/Chicago"}, "too far away"),
        ({"start_date": "0001-01-01", "time_zone": "Asia/Tokyo"}, "too far away"),
    ],
)
async def test_days_that_make_no_sense_ask_nothing(name, inputs, says):
    with fake_shipstation() as fake:
        with pytest.raises(BlockExecutionError, match=says):
            await run(LISTS[name][0](), **inputs)
    assert fake.calls == []


@every_list
async def test_a_list_says_when_there_are_more_pages(name):
    block = LISTS[name][0]
    with fake_shipstation() as fake:
        fake.on(f"GET /{name}", page(name, [], number=2, pages=3), page(name, [], 3, 3))
        middle = await run(block(), page=2, page_size=50)
        last = await run(block(), page=middle["next_page"], page_size=50)
    assert [call["params"]["page"] for _, call in fake.calls] == ["2", "3"]
    assert (middle["total"], middle["has_more"], middle["next_page"]) == (101, True, 3)
    assert last["has_more"] is False and "next_page" not in last


@every_list
async def test_a_list_without_its_records_is_an_error_not_an_empty_list(name):
    with fake_shipstation() as fake:
        fake.on(f"GET /{name}", {"total": 0, "page": 1, "pages": 0})
        with pytest.raises(Exception, match="could not be read"):
            await run(LISTS[name][0]())


async def test_labels_are_newest_first_even_if_the_page_is_not():
    with fake_shipstation() as fake:
        fake.on(
            "GET /labels",
            page(
                "labels",
                [
                    label("se-1", created_at="2026-11-01T10:00:00Z"),
                    label("se-3", created_at=None),
                    label("se-2", created_at="2026-11-02T10:00:00Z"),
                ],
            ),
        )
        out = await run(ShipStationListLabelsBlock())
    assert [one["label_id"] for one in out["labels"]] == ["se-2", "se-1", "se-3"]


async def test_label_filters_reach_shipstation():
    with fake_shipstation() as fake:
        fake.on("GET /labels", page("labels", []))
        await run(
            ShipStationListLabelsBlock(),
            status="voided",
            shipment_id=" se-9 ",
            tracking_number=" 1Z9 ",
        )
    params = fake.calls[0][1]["params"]
    assert params["label_status"] == "voided"
    assert (params["shipment_id"], params["tracking_number"]) == ("se-9", "1Z9")


async def test_a_labels_cost_includes_its_insurance():
    insured = label("se-1", insurance_cost={"currency": "usd", "amount": 0.1})
    insured["shipment_cost"]["amount"] = 0.2
    foreign = label("se-2", insurance_cost={"currency": "cad", "amount": 1})
    unknown = label("se-3", shipment_cost=None)
    with fake_shipstation() as fake:
        fake.on("GET /labels", page("labels", [insured, foreign, unknown]))
        out = await run(ShipStationListLabelsBlock())
    assert [(one["cost"], one["currency"]) for one in out["labels"]] == [
        ("0.30", "USD"),
        ("", ""),
        ("", ""),
    ]


async def test_a_label_whose_status_lags_still_shows_as_voided():
    with fake_shipstation() as fake:
        fake.on("GET /labels", page("labels", [label("se-1", voided=True)]))
        out = await run(ShipStationListLabelsBlock())
    assert out["labels"][0]["status"] == "voided"


async def test_a_sandbox_label_is_never_shown_as_real():
    with fake_shipstation() as fake:
        fake.on("GET /labels", page("labels", [label("se-1"), label("se-test-2")]))
        live = await run(ShipStationListLabelsBlock())
        sandbox = await run(ShipStationListLabelsBlock(), key=SANDBOX_KEY)
    assert [one["is_test"] for one in live["labels"]] == [False, True]
    assert [one["is_test"] for one in sandbox["labels"]] == [True, True]


async def test_a_shipment_with_nothing_filled_in_is_still_listed():
    empty = {
        "shipment_id": "se-1",
        "ship_to": None,
        "items": None,
        "shipment_number": None,
        "total_weight": {"value": None, "unit": None},
        "created_at": None,
    }
    with fake_shipstation() as fake:
        fake.on("GET /shipments", page("shipments", [empty]))
        out = await run(ShipStationListShipmentsBlock())
    assert out["shipments"][0]["shipment_id"] == "se-1"
    assert out["shipments"][0]["weight"] == ""


async def test_a_date_that_stands_for_none_does_not_stop_the_list():
    blank = {"shipment_id": "se-1", "created_at": "0001-01-01T00:00:00Z"}
    with fake_shipstation() as fake:
        fake.on("GET /shipments", page("shipments", [blank]))
        out = await run(ShipStationListShipmentsBlock(), time_zone="America/Chicago")
    assert out["shipments"][0]["created_at"] == ""


async def test_shipment_filters_reach_shipstation():
    with fake_shipstation() as fake:
        fake.on("GET /shipments", page("shipments", []))
        await run(
            ShipStationListShipmentsBlock(), status="pending", order_number=" 1042 "
        )
    params = fake.calls[0][1]["params"]
    assert params["shipment_status"] == "pending"
    assert params["shipment_number"] == "1042"


async def test_shipments_past_shipstations_reach_ask_for_fewer_days():
    with fake_shipstation() as fake:
        fake.on("GET /shipments", page("shipments", [], 20, 30))
        await run(ShipStationListShipmentsBlock(), page=20, page_size=500)
        with pytest.raises(BlockExecutionError, match="first 10,000.*fewer days"):
            await run(ShipStationListShipmentsBlock(), page=21, page_size=500)
    assert len(fake.calls) == 1


async def test_a_fulfillment_says_whether_it_arrived_or_was_voided():
    records = [
        {"fulfillment_id": "a", "voided": False, "delivered_at": None},
        {"fulfillment_id": "b", "delivered_at": "2026-11-04T02:00:00Z"},
        {"fulfillment_id": "none", "delivered_at": "0001-01-01T00:00:00Z"},
        {
            "fulfillment_id": "c",
            "voided": True,
            "delivered_at": "2026-11-04T02:00:00Z",
        },
    ]
    with fake_shipstation() as fake:
        fake.on("GET /fulfillments", page("fulfillments", records))
        out = await run(
            ShipStationListFulfillmentsBlock(),
            time_zone="America/Chicago",
            order_number="7",
        )
    shown = out["fulfillments"]
    assert [one["status"] for one in shown] == [
        "shipped",
        "delivered",
        "shipped",
        "voided",
    ]
    assert shown[1]["delivered_at"] == "2026-11-03T20:00:00-06:00"
    assert fake.calls[0][1]["params"]["shipment_number"] == "7"


async def test_only_dates_are_read_as_none():
    level = {"sku": "0001-01-01T-hat", "on_hand": 5, "allocated": 2, "available": 3}
    with fake_shipstation() as fake:
        fake.on(STOCK, page("inventory", [level]))
        fake.on(WAREHOUSES, {"inventory_warehouses": []})
        out = await run(ShipStationListInventoryBlock())
    assert out["inventory"][0]["sku"] == "0001-01-01T-hat"


async def test_stock_names_its_warehouse():
    level = {"sku": "hat", "on_hand": 5, "allocated": 2, "available": 3}
    with fake_shipstation() as fake:
        fake.on(
            STOCK,
            page(
                "inventory",
                [
                    {
                        **level,
                        "inventory_warehouse_id": "se-1",
                        "average_cost": {"amount": 4.1, "currency": "usd"},
                    },
                    {**level, "inventory_warehouse_id": "se-2", "average_cost": None},
                ],
            ),
        )
        fake.on(
            WAREHOUSES,
            {
                "inventory_warehouses": [
                    {"inventory_warehouse_id": "se-1", "name": "Garage"}
                ]
            },
        )
        out = await run(ShipStationListInventoryBlock(), sku=" hat ")
    assert [one["warehouse"] for one in out["inventory"]] == ["Garage", "se-2"]
    assert [one["average_cost"] for one in out["inventory"]] == ["4.10", ""]
    assert out["inventory"][0]["available"] == 3
    params = fake.sent(STOCK)[0]["params"]
    assert (params["sku"], params["group_by"]) == ("hat", "warehouse")


async def test_later_stock_pages_are_reached_by_the_cursor_in_the_reply():
    link = "https://api.shipstation.com/v2/inventory?cursor=abc%3D%3D"
    first = {
        **page("inventory", [{"sku": "hat"}], 1, 2),
        "links": {"next": {"href": link}},
    }
    last = {**page("inventory", [{"sku": "mug"}], 2, 2), "links": {"next": {}}}
    with fake_shipstation() as fake:
        fake.on(WAREHOUSES, {"inventory_warehouses": []})
        fake.on(STOCK, first, last)
        one = await run(ShipStationListInventoryBlock(), sku="x", page_size=1)
        two = await run(ShipStationListInventoryBlock(), cursor=one["next_cursor"])

    assert (one["has_more"], one["next_cursor"]) == (True, "abc==")
    assert fake.sent(STOCK)[1]["params"] == {"cursor": "abc=="}
    assert [level["sku"] for level in two["inventory"]] == ["mug"]
    assert two["has_more"] is False
    assert "next_cursor" not in two


async def test_a_reply_with_not_a_number_is_refused():
    raw = (
        b'{"labels":[{"label_id":"se-1","shipment_cost":{"currency":"usd",'
        b'"amount":NaN}}],"total":1,"page":1,"pages":1}'
    )
    with fake_shipstation() as fake:
        fake.on("GET /labels", reply(raw))
        with pytest.raises(Exception, match="could not be read"):
            await run(ShipStationListLabelsBlock())
