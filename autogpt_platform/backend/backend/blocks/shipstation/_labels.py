"""Labels as ShipStation's API sends them, and as the blocks show them.

https://docs.shipstation.com/list-labels
"""

from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from ._dates import local_time, plain_day
from ._money import Money, add, show_money
from ._records import Address, DatedRecord, Moment, PageReply, Record

UTC = ZoneInfo("UTC")
# Sandbox labels have IDs such as se-test-2128728.
_TEST_LABEL_PREFIX = "se-test-"


def is_test_label(label_id: str, test_key: bool) -> bool:
    return test_key or label_id.startswith(_TEST_LABEL_PREFIX)


class ShipStationLabel(BaseModel):
    label_id: str = Field(description="For Track Package and Void Label")
    status: str = Field(description="processing, completed, error or voided")
    is_test: bool = Field(
        description="True for a sandbox label, which can't be used to ship anything"
    )
    shipment_id: str
    recipient: str
    destination: str = Field(description="City, region and country it goes to")
    carrier_code: str
    service_code: str
    tracking_number: str
    tracking_status: str = Field(
        description="unknown, in_transit, delivered, error, or similar"
    )
    tracking_url: str
    cost: str = Field(
        description="Shipping and insurance together; empty if ShipStation gave none"
    )
    currency: str
    created_at: str = Field(description="In the time zone given, or else in UTC")
    ship_date: str
    is_return: bool
    label_url: str = Field(
        description="PDF, for 90 days. Anyone with the link can open it"
    )


class _Download(Record):
    pdf: str = ""
    href: str = ""


class LabelRecord(DatedRecord):
    label_id: str
    status: str = ""
    shipment_id: str = ""
    carrier_code: str = ""
    service_code: str = ""
    tracking_number: str = ""
    tracking_status: str = ""
    tracking_url: str = ""
    shipment_cost: Money | None = None
    insurance_cost: Money | None = None
    ship_date: Moment | None = None
    is_return_label: bool = False
    voided: bool = False
    label_download: _Download = Field(default_factory=_Download)
    ship_to: Address = Field(default_factory=Address)

    @property
    def is_void(self) -> bool:
        return self.voided or self.status == "voided"

    @property
    def is_live(self) -> bool:
        """Whether it is, or is about to be, a label to ship the parcel with."""
        usable = self.status in ("completed", "processing")
        return usable and not self.is_void and not self.is_return_label

    @property
    def cost(self) -> Money | None:
        """Shipping and insurance together, if ShipStation said."""
        if not self.shipment_cost:
            return None
        return add(self.shipment_cost, self.insurance_cost)

    def shown(self, test_key: bool, zone: ZoneInfo = UTC) -> ShipStationLabel:
        cost = self.cost
        return ShipStationLabel(
            label_id=self.label_id,
            status="voided" if self.is_void else self.status,
            is_test=is_test_label(self.label_id, test_key),
            shipment_id=self.shipment_id,
            recipient=self.ship_to.recipient,
            destination=self.ship_to.place,
            carrier_code=self.carrier_code,
            service_code=self.service_code,
            tracking_number=self.tracking_number,
            tracking_status=self.tracking_status,
            tracking_url=self.tracking_url,
            cost=show_money(cost),
            currency=cost.currency if cost else "",
            created_at=local_time(self.created_at, zone),
            ship_date=plain_day(self.ship_date),
            is_return=self.is_return_label,
            label_url=self.label_download.pdf or self.label_download.href,
        )


class LabelsPage(PageReply):
    labels: list[LabelRecord]


TEST_LABEL_REPLY = {
    "label_id": "se-396884371",
    "status": "completed",
    "shipment_id": "se-2102034",
    "carrier_code": "ups",
    "service_code": "ups_ground",
    "tracking_number": "1ZYF85760394283643",
    "tracking_status": "in_transit",
    "shipment_cost": {"currency": "usd", "amount": 17.58},
    "insurance_cost": {"currency": "usd", "amount": 0.0},
    "created_at": "2026-11-02T17:37:21.6482315Z",
    "ship_date": "2026-11-02T00:00:00Z",
    "is_return_label": False,
    "voided": False,
    "voided_at": None,
    "tracking_url": None,
    "label_download": {
        "pdf": "https://api.shipstation.com/v2/downloads/10/N7a1/label-396884371.pdf"
    },
    "ship_to": {
        "name": "Amanda Miller",
        "city_locality": "San Jose",
        "state_province": "CA",
        "postal_code": "95128",
        "country_code": "US",
    },
}
TEST_LABEL = ShipStationLabel(
    label_id="se-396884371",
    status="completed",
    is_test=False,
    shipment_id="se-2102034",
    recipient="Amanda Miller",
    destination="San Jose, CA 95128, US",
    carrier_code="ups",
    service_code="ups_ground",
    tracking_number="1ZYF85760394283643",
    tracking_status="in_transit",
    tracking_url="",
    cost="17.58",
    currency="USD",
    created_at="2026-11-02T17:37:21+00:00",
    ship_date="2026-11-02",
    is_return=False,
    label_url="https://api.shipstation.com/v2/downloads/10/N7a1/label-396884371.pdf",
)
