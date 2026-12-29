"""List a ShipStation account's shipments, which its app calls orders."""

from decimal import Decimal
from typing import Literal
from zoneinfo import ZoneInfo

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
from ._dates import local_time, plain_day
from ._paging import PageOutput, PeriodInput, paging_outputs
from ._records import (
    Address,
    DatedRecord,
    Moment,
    PageReply,
    Record,
    Weight,
    newest_first,
)

# ShipStation refuses pages of this list that reach further than this.
MAX_REACH = 10_000

ShipmentStatus = Literal["any", "pending", "processing", "label_purchased", "cancelled"]


class ShipStationShipment(BaseModel):
    shipment_id: str = Field(description="For Compare Rates and Buy Label")
    order_number: str
    status: str = Field(
        description="pending (no label yet), processing, label_purchased or cancelled"
    )
    recipient: str
    destination: str = Field(description="City, region and country it goes to")
    items: list[str] = Field(description="What is in it, e.g. '2 x Blue mug'")
    weight: str = Field(description="All packages together, e.g. '9.6 ounce'")
    requested_service: str = Field(description="The shipping the buyer chose")
    created_at: str = Field(description="In the time zone given, or else in UTC")
    ship_by: str = Field(description="Day it should ship by, if the order has one")
    on_hold_until: str


TEST_SHIPMENT = ShipStationShipment(
    shipment_id="se-2102034",
    order_number="1042",
    status="pending",
    recipient="Amanda Miller",
    destination="San Jose, CA 95128, US",
    items=["2 x Blue mug"],
    weight="9.6 ounce",
    requested_service="Standard",
    created_at="2026-11-02T10:24:46-06:00",
    ship_by="2026-11-04",
    on_hold_until="",
)


class ShipmentItem(Record):
    name: str = ""
    sku: str = ""
    quantity: Decimal = Decimal(0)

    def __str__(self) -> str:
        return f"{self.quantity.normalize():f} x {self.name or self.sku}"


class ShipmentRecord(DatedRecord):
    shipment_id: str
    shipment_number: str = ""
    shipment_status: str = ""
    requested_shipment_service: str = ""
    ship_by_date: Moment | None = None
    hold_until_date: Moment | None = None
    ship_to: Address = Field(default_factory=Address)
    items: list[ShipmentItem] = Field(default_factory=list)
    total_weight: Weight | None = None

    def shown(self, zone: ZoneInfo) -> ShipStationShipment:
        return ShipStationShipment(
            shipment_id=self.shipment_id,
            order_number=self.shipment_number,
            status=self.shipment_status,
            recipient=self.ship_to.recipient,
            destination=self.ship_to.place,
            items=[str(item) for item in self.items],
            weight=str(self.total_weight or ""),
            requested_service=self.requested_shipment_service,
            created_at=local_time(self.created_at, zone),
            ship_by=plain_day(self.ship_by_date),
            on_hold_until=plain_day(self.hold_until_date),
        )


class ShipmentsPage(PageReply):
    shipments: list[ShipmentRecord]


_TEST_RECORD = ShipmentRecord.model_validate(
    {
        "shipment_id": "se-2102034",
        "shipment_number": "1042",
        "shipment_status": "pending",
        "requested_shipment_service": "Standard",
        "created_at": "2026-11-02T16:24:46.657Z",
        "ship_by_date": "2026-11-04T00:00:00Z",
        "ship_to": {
            "name": "Amanda Miller",
            "city_locality": "San Jose",
            "state_province": "CA",
            "postal_code": "95128",
            "country_code": "US",
        },
        "items": [{"name": "Blue mug", "quantity": 2}],
        "total_weight": {"value": 9.6, "unit": "ounce"},
    }
)


class ShipStationListShipmentsBlock(Block):
    """What came in, and what still needs a label."""

    person_use = PersonUse.CANT_TELL

    class Input(PeriodInput):
        status: ShipmentStatus = SchemaField(
            advanced=False, default="any", description="pending: still needs a label"
        )
        order_number: str = SchemaField(
            advanced=False, default="", description="Only the shipments of this order"
        )

    class Output(PageOutput):
        shipments: list[ShipStationShipment] = SchemaField(
            description="Newest first, by when ShipStation got them"
        )

    def __init__(self):
        super().__init__(
            id="b0e37771-98d7-4124-a6dc-6a311031079d",
            description=(
                "List the shipments (orders) that came into ShipStation on some "
                "days, with their status, items and destination. Tracking numbers "
                "are on labels and fulfillments."
            ),
            categories={BlockCategory.DATA},
            input_schema=ShipStationListShipmentsBlock.Input,
            output_schema=ShipStationListShipmentsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "start_date": "2026-11-02",
                "end_date": "2026-11-02",
                "time_zone": "America/Chicago",
            },
            test_output=[
                ("shipments", [TEST_SHIPMENT]),
                ("total", 1),
                ("has_more", False),
            ],
            test_mock={
                "list_shipments": lambda credentials, data: ShipmentsPage(
                    total=1, page=1, pages=1, shipments=[_TEST_RECORD]
                )
            },
            effect=BlockEffect.READ,
            display_name="List ShipStation Shipments",
        )

    @staticmethod
    async def list_shipments(
        credentials: APIKeyCredentials, data: Input
    ) -> ShipmentsPage:
        if data.page * data.page_size > MAX_REACH:
            raise ValueError(
                f"ShipStation shows only the first {MAX_REACH:,} shipments of a "
                "list. Ask for fewer days at a time."
            )
        params = {
            **data.paging(),
            **data.period("created_at_start", "created_at_end"),
            "sort_by": "created_at",
            "sort_dir": "desc",
        }
        if data.status != "any":
            params["shipment_status"] = data.status
        if data.order_number.strip():
            params["shipment_number"] = data.order_number.strip()
        return await ShipStationAPI(credentials).get(
            ShipmentsPage, "/v2/shipments", params
        )

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        reply = await self.list_shipments(credentials, input_data)
        zone = input_data.zone()
        yield "shipments", [
            record.shown(zone) for record in newest_first(reply.shipments)
        ]
        async for output in paging_outputs(reply):
            yield output
