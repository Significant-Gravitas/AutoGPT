"""Shipments as ShipStation's API sends them, and as the blocks show them.

https://docs.shipstation.com/list-shipments
"""

from decimal import Decimal
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from ._dates import local_time, plain_day
from ._records import Address, DatedRecord, Moment, PageReply, Record, Weight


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


TEST_RECORD = ShipmentRecord.model_validate(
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
