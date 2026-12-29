"""Find what a Square business sells, with prices."""

from typing import Literal

from pydantic import BaseModel, Field

from backend.sdk import Block, BlockCategory, BlockEffect, BlockOutput, SchemaField

from ._api import SquareAPI
from ._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT, SquareCredentials
from ._locations import list_locations, pick_location
from ._money import Money, show_money
from ._paging import Page, PageInput, PageOutput, paging_outputs


class SquareItemVariation(BaseModel):
    id: str = Field(description="Variation ID, which Create Square Invoice takes")
    name: str = Field(default="", description="E.g. Regular or Large")
    sku: str = ""
    price: str = Field(
        default="", description="Empty when the price is typed in at each sale"
    )
    currency: str = ""
    sold_by_measure: bool = Field(
        default=False, description="The price is per measure, e.g. per pound or hour"
    )
    price_differs_by_location: bool = Field(
        default=False,
        description="This is the usual price; some locations have their own",
    )


class SquareItem(BaseModel):
    id: str
    name: str
    description: str = ""
    type: str = Field(default="", description="E.g. REGULAR or APPOINTMENTS_SERVICE")
    variations: list[SquareItemVariation] = Field(default_factory=list)


_TEST_ITEM = SquareItem(
    id="GPOKJPTV2KDLVKCADJ7I77EZ",
    name="Haircut",
    type="APPOINTMENTS_SERVICE",
    variations=[
        SquareItemVariation(
            id="VBJNPHCOKDFECR6VU25WRJUD",
            name="Long hair",
            price="65.00",
            currency="USD",
        )
    ],
)


class SquareFindItemsBlock(Block):
    """Find products and services by name."""

    class Input(PageInput):
        search: str = SchemaField(
            default="",
            description="Words in an item's name, description or SKU; empty lists all",
        )
        location: str = SchemaField(
            default="",
            description=(
                "Location name or ID, for what that location sells and its own "
                "prices. A business with one location can leave it out"
            ),
        )

    class Output(PageOutput):
        items: list[SquareItem] = SchemaField(
            description="Matching items by name, with a price for each variation"
        )

    def __init__(self):
        super().__init__(
            id="5de29673-3907-4d92-95f9-dfefb1792c9a",
            description=(
                "Find the products and services in a Square catalog, with the price "
                "and ID of each variation, such as a size."
            ),
            categories={BlockCategory.DATA},
            input_schema=SquareFindItemsBlock.Input,
            output_schema=SquareFindItemsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "search": "haircut"},
            test_output=[("items", [_TEST_ITEM]), ("has_more", False)],
            test_mock={
                "find_items": lambda credentials, data: Page(records=[_TEST_ITEM])
            },
            effect=BlockEffect.READ,
            display_name="Find Square Items",
        )

    @staticmethod
    async def find_items(
        credentials: SquareCredentials, data: Input
    ) -> Page[SquareItem]:
        api = SquareAPI(credentials)
        # The catalog is shared by every location, so several without a choice
        # is no reason to stop: the usual prices are shown instead.
        location = pick_location(await list_locations(api), data.location)
        location_id = location.id if location else ""
        query: dict[str, object] = {
            "limit": data.page_size,
            "archived_state": "ARCHIVED_STATE_NOT_ARCHIVED",
        }
        if data.search.strip():
            query["text_filter"] = data.search.strip()
        if location_id:
            query["enabled_location_ids"] = [location_id]
        if data.cursor:
            query["cursor"] = data.cursor
        reply = await api.search(_ItemsReply, "/v2/catalog/search-catalog-items", query)
        return Page(
            records=[item.at(location_id) for item in reply.items],
            cursor=reply.cursor or "",
        )

    async def run(
        self, input_data: Input, *, credentials: SquareCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.find_items(credentials, input_data)
        yield "items", found.records
        async for output in paging_outputs(found):
            yield output


class _Priced(BaseModel):
    pricing_type: Literal["FIXED_PRICING", "VARIABLE_PRICING"] | None = None
    price_money: Money | None = None


class _LocationPrice(_Priced):
    location_id: str | None = None


class _VariationData(_Priced):
    name: str | None = None
    sku: str | None = None
    measurement_unit_id: str | None = None
    location_overrides: list[_LocationPrice] | None = None

    def own_prices(self) -> list[_LocationPrice]:
        """Overrides that set a price; the rest are about stock."""
        return [
            override
            for override in self.location_overrides or []
            if override.pricing_type or override.price_money
        ]


class _Variation(BaseModel):
    id: str
    item_variation_data: _VariationData
    present_at_all_locations: bool | None = None
    present_at_location_ids: list[str] | None = None
    absent_at_location_ids: list[str] | None = None

    def sold_at(self, location_id: str) -> bool:
        if self.present_at_all_locations is False:
            return location_id in (self.present_at_location_ids or [])
        return location_id not in (self.absent_at_location_ids or [])

    def at(self, location_id: str) -> SquareItemVariation:
        data = self.item_variation_data
        own = data.own_prices()
        priced = next((p for p in own if p.location_id == location_id), data)
        fixed = priced.pricing_type != "VARIABLE_PRICING"
        money = priced.price_money if fixed else None
        return SquareItemVariation(
            id=self.id,
            name=data.name or "",
            sku=data.sku or "",
            price=show_money(money),
            currency=(money and money.currency) or "",
            sold_by_measure=bool(data.measurement_unit_id),
            price_differs_by_location=not location_id and bool(own),
        )


class _ItemData(BaseModel):
    name: str | None = None
    description_plaintext: str | None = None
    description: str | None = None
    product_type: str | None = None
    variations: list[_Variation] | None = None


class _Item(BaseModel):
    id: str
    item_data: _ItemData

    def at(self, location_id: str) -> SquareItem:
        """The item as sold at a location, or everywhere when none is given."""
        data = self.item_data
        return SquareItem(
            id=self.id,
            name=data.name or "",
            description=data.description_plaintext or data.description or "",
            type=data.product_type or "",
            variations=[
                variation.at(location_id)
                for variation in data.variations or []
                if not location_id or variation.sold_at(location_id)
            ],
        )


class _ItemsReply(BaseModel):
    items: list[_Item] = Field(default_factory=list)
    cursor: str | None = None
