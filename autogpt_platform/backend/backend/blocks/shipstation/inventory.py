"""Stock levels in ShipStation's own inventory.

https://docs.shipstation.com/manage-inventory-levels
"""

from typing import Literal

from pydantic import BaseModel, Field

from backend.blocks._person import PersonUse
from backend.sdk import (
    APIKeyCredentials,
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    SchemaField,
)

from ._api import ShipStationAPI
from ._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from ._money import Money, show_money
from ._paging import PageInput, PageOutput, paging_outputs
from ._records import PageReply, Record


class ShipStationStock(BaseModel):
    sku: str
    on_hand: int
    allocated: int = Field(description="Already promised to orders")
    available: int = Field(description="On hand, less what is promised")
    average_cost: str = Field(description="What one costs the shop, if it is set")
    currency: str
    warehouse: str = Field(description="Warehouse name, or its ID if it has none")
    location_id: str = Field(description="Given when counting by location")


class StockRecord(Record):
    sku: str
    on_hand: int = 0
    allocated: int = 0
    available: int = 0
    average_cost: Money | None = None
    inventory_warehouse_id: str = ""
    inventory_location_id: str = ""

    def shown(self, warehouses: dict[str, str]) -> ShipStationStock:
        warehouse = self.inventory_warehouse_id
        return ShipStationStock(
            sku=self.sku,
            on_hand=self.on_hand,
            allocated=self.allocated,
            available=self.available,
            average_cost=show_money(self.average_cost),
            currency=self.average_cost.currency.upper() if self.average_cost else "",
            warehouse=warehouses.get(warehouse, "") or warehouse,
            location_id=self.inventory_location_id,
        )


class StockPage(PageReply):
    inventory: list[StockRecord]


class Stock(BaseModel):
    levels: list[ShipStationStock]
    paging: PageReply


class _Warehouse(Record):
    inventory_warehouse_id: str
    name: str = ""


class _WarehousesPage(Record):
    inventory_warehouses: list[_Warehouse]


TEST_STOCK = ShipStationStock(
    sku="coolbluehat",
    on_hand=250,
    allocated=12,
    available=238,
    average_cost="4.10",
    currency="USD",
    warehouse="Main Warehouse",
    location_id="",
)


class ShipStationListInventoryBlock(Block):
    """How many of each product are in stock."""

    person_use = PersonUse.CANT_TELL

    class Input(PageInput):
        sku: str = SchemaField(
            advanced=False, default="", description="Only the product with this SKU"
        )
        count_by: Literal["warehouse", "location"] = SchemaField(
            advanced=False,
            default="warehouse",
            description="One line per product and warehouse, or per shelf location",
        )

    class Output(PageOutput):
        inventory: list[ShipStationStock] = SchemaField(
            description="Stock levels, in ShipStation's order"
        )

    def __init__(self):
        super().__init__(
            id="3d04c0c4-9abe-4934-bb2f-79bf3890551b",
            description=(
                "List how many of each product are on hand, promised to orders and "
                "available, for products whose stock is kept in ShipStation."
            ),
            categories={BlockCategory.DATA},
            input_schema=ShipStationListInventoryBlock.Input,
            output_schema=ShipStationListInventoryBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "sku": "coolbluehat"},
            test_output=[
                ("inventory", [TEST_STOCK]),
                ("total", 1),
                ("has_more", False),
            ],
            test_mock={
                "list_stock": lambda credentials, data: Stock(
                    levels=[TEST_STOCK], paging=PageReply(total=1, page=1, pages=1)
                )
            },
            effect=BlockEffect.READ,
            display_name="List ShipStation Inventory",
        )

    @staticmethod
    async def list_stock(credentials: APIKeyCredentials, data: Input) -> Stock:
        api = ShipStationAPI(credentials)
        params = {**data.paging(), "group_by": data.count_by}
        if data.sku.strip():
            params["sku"] = data.sku.strip()
        reply = await api.get(StockPage, "/v2/inventory", params)
        # The reply has pages, but no document says how to ask for a later one.
        if data.page > 1 and reply.page != data.page:
            raise ValueError(
                f"ShipStation did not give page {data.page} of the stock list. Ask "
                "for more at once with page_size, or for one SKU at a time."
            )
        names = await _warehouse_names(api) if reply.inventory else {}
        return Stock(
            levels=[record.shown(names) for record in reply.inventory], paging=reply
        )

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        stock = await self.list_stock(credentials, input_data)
        yield "inventory", stock.levels
        async for output in paging_outputs(stock.paging):
            yield output


async def _warehouse_names(api: ShipStationAPI) -> dict[str, str]:
    reply = await api.get(
        _WarehousesPage, "/v2/inventory_warehouses", {"page_size": "100"}
    )
    return {one.inventory_warehouse_id: one.name for one in reply.inventory_warehouses}
