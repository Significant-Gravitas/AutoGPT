"""Items, their prices and stock, against a fake Clover."""

from typing import Any

import pytest

from backend.blocks.clover._fake_clover_test import fake_clover, reply, run
from backend.blocks.clover.items import CloverFindItemsBlock, CloverSetItemStockBlock

ITEMS = "GET /items"
ITEM = "GET /items/ITEM1"
STOCK = "POST /item_stocks/ITEM1"


def item(id: str = "ITEM1", **fields: Any) -> dict[str, Any]:
    return {
        "id": id,
        "name": "Ground Coffee",
        "sku": "COF-12",
        "code": "024463061095",
        "price": 1450,
        "priceType": "FIXED",
        "unitName": "",
        "available": True,
        "autoManage": False,
        "hidden": False,
        "itemStock": {"quantity": 18.0, "stockCount": 18, "stockAlertThreshold": 5},
        **fields,
    }


@pytest.fixture
def clover():
    with fake_clover() as fake:
        yield fake


async def find(**inputs: Any) -> dict[str, Any]:
    return await run(CloverFindItemsBlock(), **inputs)


async def set_stock(stock: object, item_id: str = "ITEM1") -> dict[str, Any]:
    return await run(CloverSetItemStockBlock(), item_id=item_id, stock=stock)


async def test_an_item_shows_its_price_and_stock(clover):
    clover.on_list(ITEMS, item())

    found = await find()

    assert found["items"] == [
        {
            "id": "ITEM1",
            "name": "Ground Coffee",
            "sku": "COF-12",
            "product_code": "024463061095",
            "price": "14.50",
            "currency": "USD",
            "unit": "",
            "stock": 18.0,
            "low_stock_level": 5.0,
            "available": True,
            "stops_at_zero": False,
            "hidden": False,
        }
    ]
    assert (found["item_id"], found["has_more"]) == ("ITEM1", False)
    assert ("expand", "itemStock") in clover.sent(ITEMS)[0]["params"]


async def test_prices_by_the_pound_or_typed_in_are_told_apart(clover):
    clover.on_list(
        ITEMS,
        item(priceType="PER_UNIT", unitName="lb"),
        item("CUSTOM", priceType="VARIABLE", price=0),
        item("FREE", price=0),
    )

    found = (await find())["items"]

    assert [(i["price"], i["unit"]) for i in found] == [
        ("14.50", "lb"),
        ("", ""),
        ("0.00", ""),
    ]


async def test_an_uncounted_item_is_not_shown_as_sold_out(clover):
    clover.on_list(
        ITEMS,
        item("NONE", itemStock=None),
        item("EMPTY", itemStock={"quantity": None}),
        item("ZERO", itemStock={"quantity": 0}, available=None),
        item("OVERSOLD", itemStock={"quantity": -2.5}),
    )

    found = (await find())["items"]

    assert [i["stock"] for i in found] == [None, None, 0, -2.5]
    assert found[2]["available"] is True


@pytest.mark.parametrize("search", ["COFFEE ground", "cof-12", "02446306"])
async def test_items_are_searched_by_name_sku_or_code(clover, search):
    tea = item("TEA", name="Green tea", sku=None, code=None)
    clover.on_list(ITEMS, *[tea] * 250, item())

    found = await find(search=search)

    assert [i["id"] for i in found["items"]] == ["ITEM1"]
    assert found["item_id"] == "ITEM1"


async def test_only_what_runs_low_can_be_asked_for(clover):
    clover.on_list(ITEMS)

    await find(low_stock_only=True)
    await find()

    assert clover.filters(ITEMS) == [["lowStock=true"], []]


async def test_low_stock_is_judged_by_the_items_own_level(clover):
    """Clover's filter decides only when it leaves the level or count out."""

    def counted(id: str, quantity: float | None, level: float | None):
        stock = {"quantity": quantity, "stockAlertThreshold": level}
        return item(id, itemStock=stock)

    clover.on_list(
        ITEMS,
        counted("PLENTY", 18, 5),
        counted("AT-LEVEL", 5, 5),
        counted("BELOW", 2.5, 5),
        counted("OVERSOLD", -1, 0),
        counted("NO-LEVEL", 0, None),
        counted("NOT-COUNTED", None, 5),
        item("NO-STOCK", itemStock=None),
    )

    low = await find(low_stock_only=True)
    named = await find(low_stock_only=True, search="coffee")

    assert [i["id"] for i in low["items"]] == [
        "AT-LEVEL",
        "BELOW",
        "OVERSOLD",
        "NO-LEVEL",
        "NOT-COUNTED",
        "NO-STOCK",
    ]
    assert named["items"] == low["items"]


async def test_low_stock_comes_a_page_at_a_time(clover):
    clover.on_list(ITEMS, *[item(f"LOW-{n}", itemStock=None) for n in range(5)])

    first = await find(low_stock_only=True, page_size=2)

    assert [i["id"] for i in first["items"]] == ["LOW-0", "LOW-1"]
    assert (first["has_more"], first["next_cursor"]) == (True, "2")


@pytest.mark.parametrize("level", [5, 0])
async def test_setting_stock_replaces_the_count_and_keeps_the_warning_level(
    clover, level
):
    clover.on(ITEM, item(itemStock={"quantity": 18.0, "stockAlertThreshold": level}))
    clover.on(STOCK, {"quantity": 24.0, "stockAlertThreshold": level})

    result = await set_stock(24)

    (call,) = clover.sent(STOCK)
    assert call["json"] == {"quantity": 24, "stockAlertThreshold": level}
    assert result == {
        "item_id": "ITEM1",
        "item_name": "Ground Coffee",
        "stock": 24.0,
        "confirmed": True,
        "previous_stock": 18.0,
    }


async def test_an_item_counted_for_the_first_time_has_no_earlier_count(clover):
    clover.on(ITEM, item(itemStock=None))
    clover.on(STOCK, {"quantity": 2.5})

    result = await set_stock(2.5)

    (call,) = clover.sent(STOCK)
    assert call["json"] == {"quantity": 2.5}
    assert result["stock"] == 2.5
    assert "previous_stock" not in result


async def test_a_count_clover_does_not_give_back_is_not_made_up(clover):
    clover.on(ITEM, item())
    clover.on(STOCK, {})

    result = await set_stock(24)

    assert "stock" not in result
    assert result["confirmed"] is False
    assert result["previous_stock"] == 18.0


async def test_an_unknown_item_changes_nothing(clover):
    clover.on(ITEM, reply({}, 404))

    with pytest.raises(Exception, match="no record with that ID"):
        await set_stock(5)

    assert clover.sent(STOCK) == []


async def test_a_change_clover_never_confirms_is_not_repeated(clover):
    clover.on(ITEM, item())
    clover.on(STOCK, TimeoutError())

    with pytest.raises(Exception, match="Check Clover to see whether"):
        await set_stock(5)

    assert len(clover.sent(STOCK)) == 1


@pytest.mark.parametrize("stock", [-1, float("nan"), float("inf"), "nan"])
async def test_a_count_that_is_not_a_number_of_things_is_refused(clover, stock):
    with pytest.raises(Exception, match="stock|count"):
        await set_stock(stock)

    assert clover.calls == []


@pytest.mark.parametrize("quantity", [b"NaN", b"1e999"])
async def test_a_count_from_clover_that_is_no_number_is_refused(clover, quantity):
    clover._replies[ITEMS] = [
        reply(b'{"elements":[{"id":"X","itemStock":{"quantity":' + quantity + b"}}]}")
    ]

    with pytest.raises(Exception, match="could not be read"):
        await find()


async def test_an_id_that_would_change_the_path_never_leaves(clover):
    with pytest.raises(Exception, match="not a Clover ID"):
        await set_stock(5, item_id="../customers")

    assert clover.calls == []
