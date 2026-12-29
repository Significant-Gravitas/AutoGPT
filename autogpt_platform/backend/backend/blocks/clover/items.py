"""Find what a Clover business sells, and set how many are in stock."""

from pydantic import BaseModel

from backend.blocks._person import PersonUse
from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)

from ._api import CloverAPI, Elements, Params, path_id, unwrap
from ._business import get_settings
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    CloverCredentials,
    CloverCredentialsInput,
    clover_credentials_field,
)
from ._items import CloverItem, ItemRecord, StockRecord
from ._paging import OffsetPageInput, Page, PageOutput, paging_outputs, scan

BATCH_SIZE = 200


_TEST_ITEM = CloverItem(
    id="Z0EPYQ2R5TQ5Y",
    name="Ground coffee, 12 oz",
    sku="COF-12",
    price="14.50",
    currency="USD",
    stock=18,
)


class CloverFindItemsBlock(Block):
    """List items with their price and stock."""

    person_use = PersonUse.CANT_TELL

    class Input(OffsetPageInput):
        search: str = SchemaField(
            default="",
            description="Words in an item's name, SKU or product code; empty lists all",
        )
        low_stock_only: bool = SchemaField(
            default=False,
            description=(
                "Only items at or below the low-stock level set for them in "
                "Clover, which businesses in the US and Canada can set"
            ),
        )

    class Output(PageOutput):
        items: list[CloverItem] = SchemaField(
            description="Matching items with price and stock; each size or color "
            "is an item of its own"
        )
        item_id: str = SchemaField(
            description="The ID when exactly one item matches", default=""
        )

    def __init__(self):
        super().__init__(
            id="5a507776-c434-4212-892a-bc528c6c6d1a",
            description=(
                "Find the items a Clover business sells, with price and how many "
                "are in stock, or only those running low. An item added or changed "
                "a moment ago may not show up yet."
            ),
            categories={BlockCategory.DATA},
            input_schema=CloverFindItemsBlock.Input,
            output_schema=CloverFindItemsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "search": "coffee"},
            test_output=[
                ("items", [_TEST_ITEM]),
                ("item_id", _TEST_ITEM.id),
                ("has_more", False),
            ],
            test_mock={
                "find_items": lambda credentials, data: Page(records=[_TEST_ITEM])
            },
            effect=BlockEffect.READ,
            display_name="Find Clover Items",
        )

    @staticmethod
    async def find_items(
        credentials: CloverCredentials, data: Input
    ) -> Page[CloverItem]:
        api = CloverAPI(credentials)
        currency = (await get_settings(api)).currency
        filters: Params = [("filter", "lowStock=true")] if data.low_stock_only else []
        words = data.search.casefold().split()

        def wanted(item: ItemRecord) -> bool:
            # The level is checked here too, whatever Clover's filter lets through.
            return item.has(words) and (item.runs_low() or not data.low_stock_only)

        async def fetch(offset: int, limit: int) -> list[ItemRecord]:
            page = [("offset", str(offset)), ("limit", str(limit))]
            params = [*filters, ("expand", "itemStock"), *page]
            return unwrap(await api.get(Elements[ItemRecord], "/items", params))

        found = await scan(
            fetch,
            data.page_size,
            data.offset,
            wanted if words or data.low_stock_only else None,
            BATCH_SIZE,
        )
        return Page(
            records=[item.shown(currency) for item in found.records],
            next_offset=found.next_offset,
        )

    async def run(
        self, input_data: Input, *, credentials: CloverCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.find_items(credentials, input_data)
        yield "items", found.records
        only_page = not input_data.offset and found.next_offset is None
        if only_page and len(found.records) == 1:
            yield "item_id", found.records[0].id
        async for output in paging_outputs(found.next_offset):
            yield output


class StockChange(BaseModel):
    item_name: str
    stock: float | None
    previous_stock: float | None


class CloverSetItemStockBlock(Block):
    """Set how many of an item are in stock."""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: CloverCredentialsInput = clover_credentials_field()
        item_id: str = SchemaField(
            description="Item ID from Find Clover Items", min_length=1
        )
        stock: float = SchemaField(
            description=(
                "The new count, which replaces the old one; it is not added to "
                "it. E.g. 12, or 2.5 for something sold by the pound"
            ),
            ge=0,
            le=100_000_000,
        )

    class Output(BlockSchemaOutput):
        item_id: str = SchemaField(description="ID of the item")
        item_name: str = SchemaField(description="Name of the item")
        stock: float = SchemaField(
            description="The count Clover now has; left out if Clover took the "
            "change without saying what the count is"
        )
        confirmed: bool = SchemaField(
            description="True when Clover said what the count now is. If false, look "
            "the item up again instead of setting it twice"
        )
        previous_stock: float = SchemaField(
            description="The count read before the change; left out when there was "
            "none. A sale in between is not in it"
        )

    def __init__(self):
        super().__init__(
            id="8b5b6773-f740-45d9-a2dd-d96b35d705db",
            description=(
                "Set how many of a Clover item are in stock, replacing the count "
                "it had. The item's price, its low-stock level and whether it was "
                "switched off by hand stay as they are."
            ),
            categories={BlockCategory.DATA},
            input_schema=CloverSetItemStockBlock.Input,
            output_schema=CloverSetItemStockBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "item_id": _TEST_ITEM.id,
                "stock": 24,
            },
            test_output=[
                ("item_id", _TEST_ITEM.id),
                ("item_name", _TEST_ITEM.name),
                ("stock", 24.0),
                ("confirmed", True),
                ("previous_stock", 18.0),
            ],
            test_mock={
                "set_stock": lambda credentials, item_id, stock: StockChange(
                    item_name=_TEST_ITEM.name, stock=stock, previous_stock=18
                )
            },
            effect=BlockEffect.EXTERNAL_JUDGED,
            display_name="Set Clover Item Stock",
        )

    @staticmethod
    async def set_stock(
        credentials: CloverCredentials, item_id: str, stock: float
    ) -> StockChange:
        api = CloverAPI(credentials)
        item_id = path_id(item_id)
        item = await api.get(ItemRecord, f"/items/{item_id}", [("expand", "itemStock")])
        before = item.item_stock or StockRecord()
        body: dict[str, object] = {"quantity": _plain(stock)}
        if before.stock_alert_threshold is not None:
            # Clover does not say that leaving it out keeps it.
            body["stockAlertThreshold"] = _plain(before.stock_alert_threshold)
        after = await api.write(
            StockRecord,
            f"/item_stocks/{item_id}",
            body,
            advice="Check that the count is one this item can have.",
        )
        return StockChange(
            item_name=item.name or "",
            stock=after.quantity,
            previous_stock=before.quantity,
        )

    async def run(
        self, input_data: Input, *, credentials: CloverCredentials, **kwargs
    ) -> BlockOutput:
        change = await self.set_stock(credentials, input_data.item_id, input_data.stock)
        yield "item_id", input_data.item_id.strip()
        yield "item_name", change.item_name
        if change.stock is not None:
            yield "stock", change.stock
        yield "confirmed", change.stock is not None
        if change.previous_stock is not None:
            yield "previous_stock", change.previous_stock


def _plain(value: float) -> float:
    """12.0 as 12, since Clover wants whole numbers for most items."""
    return int(value) if value.is_integer() else value
