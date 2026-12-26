"""Finding items and their prices against a fake Square."""

from typing import Any

import pytest

from backend.blocks.square._fake_square_test import (
    LOCATION,
    SECOND_LOCATION,
    fake_square,
    run,
    usd,
)
from backend.blocks.square.items import SquareFindItemsBlock

SEARCH = "POST /v2/catalog/search-catalog-items"


def variation(id: str, price: int | None = 3000, **fields: Any) -> dict[str, Any]:
    data = {
        "name": id.title(),
        "pricing_type": "FIXED_PRICING",
        "price_money": None if price is None else usd(price),
        **fields.pop("data", {}),
    }
    return {"id": id, "type": "ITEM_VARIATION", "item_variation_data": data, **fields}


def item(*variations: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": "ITEM-1",
        "type": "ITEM",
        "item_data": {
            "name": "Haircut",
            "description_plaintext": "Wash included",
            "product_type": "APPOINTMENTS_SERVICE",
            "variations": list(variations),
        },
    }


@pytest.fixture
def square():
    with fake_square() as fake:
        yield fake


async def variations(square, *given: dict[str, Any], **inputs) -> list[dict[str, Any]]:
    square.on(SEARCH, {"items": [item(*given)]})
    (found,) = (await run(SquareFindItemsBlock(), **inputs))["items"]
    return found["variations"]


async def test_items_are_searched_at_the_only_location(square):
    square.on(SEARCH, {"items": [item(variation("short"))], "cursor": "page-2"})

    found = await run(SquareFindItemsBlock(), search=" haircut ", page_size=5)

    (call,) = square.sent(SEARCH)
    assert call["json"] == {
        "limit": 5,
        "archived_state": "ARCHIVED_STATE_NOT_ARCHIVED",
        "text_filter": "haircut",
        "enabled_location_ids": ["LOC-MAIN"],
    }
    (haircut,) = found["items"]
    assert (haircut["name"], haircut["description"]) == ("Haircut", "Wash included")
    assert (found["has_more"], found["next_cursor"]) == (True, "page-2")


async def test_each_variation_has_its_own_price(square):
    found = await variations(
        square,
        variation("short", 3000),
        variation("long", 6500, data={"measurement_unit_id": "UNIT-HOUR"}),
        variation("custom", None, data={"pricing_type": "VARIABLE_PRICING"}),
    )

    assert [(v["name"], v["price"], v["sold_by_measure"]) for v in found] == [
        ("Short", "30.00", False),
        ("Long", "65.00", True),
        ("Custom", "", False),
    ]


async def test_a_locations_own_price_wins_there(square):
    overrides = [
        {"location_id": "LOC-MAIN", "track_inventory": True},
        {
            "location_id": "LOC-MALL",
            "pricing_type": "FIXED_PRICING",
            "price_money": usd(3500),
        },
    ]
    short = variation("short", 3000, data={"location_overrides": overrides})
    square.on("GET /v2/locations", {"locations": [LOCATION, SECOND_LOCATION]})

    (main,) = await variations(square, short, location="Main Street")
    (mall,) = await variations(square, short, location="Mall Kiosk")
    (anywhere,) = await variations(square, short)

    assert (main["price"], mall["price"]) == ("30.00", "35.00")
    assert not (main["price_differs_by_location"] or mall["price_differs_by_location"])
    assert (anywhere["price"], anywhere["price_differs_by_location"]) == ("30.00", True)


async def test_a_variation_not_sold_at_the_location_is_left_out(square):
    found = await variations(
        square,
        variation("everywhere", present_at_all_locations=True),
        variation(
            "not-here",
            present_at_all_locations=True,
            absent_at_location_ids=["LOC-MAIN"],
        ),
        variation(
            "only-here",
            present_at_all_locations=False,
            present_at_location_ids=["LOC-MAIN"],
        ),
        variation("elsewhere", present_at_all_locations=False),
    )

    assert [v["id"] for v in found] == ["everywhere", "only-here"]
