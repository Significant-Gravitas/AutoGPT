"""List what a ShipStation account marked as shipped."""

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
from ._records import Address, DatedRecord, Moment, PageReply, newest_first


class ShipStationFulfillment(BaseModel):
    fulfillment_id: str
    shipment_id: str
    order_number: str
    status: str = Field(description="shipped, delivered or voided")
    tracking_number: str
    carrier: str
    recipient: str
    destination: str = Field(description="City, region and country it goes to")
    ship_date: str
    delivered_at: str
    created_at: str = Field(
        description="When it was marked as shipped, in the time zone given, or in UTC"
    )


class FulfillmentRecord(DatedRecord):
    fulfillment_id: str
    shipment_id: str = ""
    shipment_number: str = ""
    tracking_number: str = ""
    fulfillment_carrier_friendly_name: str = ""
    ship_date: Moment | None = None
    delivered_at: Moment | None = None
    voided: bool = False
    voided_at: Moment | None = None
    ship_to: Address = Field(default_factory=Address)

    @property
    def status(self) -> str:
        if self.voided or self.voided_at:
            return "voided"
        return "delivered" if self.delivered_at else "shipped"

    def shown(self, zone: ZoneInfo) -> ShipStationFulfillment:
        return ShipStationFulfillment(
            fulfillment_id=self.fulfillment_id,
            shipment_id=self.shipment_id,
            order_number=self.shipment_number,
            status=self.status,
            tracking_number=self.tracking_number,
            carrier=self.fulfillment_carrier_friendly_name,
            recipient=self.ship_to.recipient,
            destination=self.ship_to.place,
            ship_date=plain_day(self.ship_date),
            delivered_at=local_time(self.delivered_at, zone),
            created_at=local_time(self.created_at, zone),
        )


class FulfillmentsPage(PageReply):
    fulfillments: list[FulfillmentRecord]


_TEST_RECORD = FulfillmentRecord.model_validate(
    {
        "fulfillment_id": "se-771",
        "shipment_id": "se-2102034",
        "shipment_number": "1042",
        "tracking_number": "1Z932R800390810600",
        "fulfillment_carrier_friendly_name": "UPS",
        "created_at": "2026-11-02T16:24:46Z",
        "ship_date": "2026-11-02T00:00:00Z",
        "ship_to": {
            "name": "Amanda Miller",
            "city_locality": "San Jose",
            "state_province": "CA",
            "postal_code": "95128",
            "country_code": "US",
        },
    }
)
TEST_FULFILLMENT = ShipStationFulfillment(
    fulfillment_id="se-771",
    shipment_id="se-2102034",
    order_number="1042",
    status="shipped",
    tracking_number="1Z932R800390810600",
    carrier="UPS",
    recipient="Amanda Miller",
    destination="San Jose, CA 95128, US",
    ship_date="2026-11-02",
    delivered_at="",
    created_at="2026-11-02T10:24:46-06:00",
)


class ShipStationListFulfillmentsBlock(Block):
    """What was marked as shipped, with its tracking number."""

    person_use = PersonUse.CANT_TELL

    class Input(PeriodInput):
        order_number: str = SchemaField(
            advanced=False,
            default="",
            description="Only the fulfillments of this order",
        )

    class Output(PageOutput):
        fulfillments: list[ShipStationFulfillment] = SchemaField(
            description="Newest first, by when they were marked as shipped"
        )

    def __init__(self):
        super().__init__(
            id="2d2a6d6a-2647-45cd-a238-39139eb92ac0",
            description=(
                "List the orders marked as shipped in ShipStation on some days, "
                "with status and tracking number. Labels bought in ShipStation "
                "are in List ShipStation Labels."
            ),
            categories={BlockCategory.DATA},
            input_schema=ShipStationListFulfillmentsBlock.Input,
            output_schema=ShipStationListFulfillmentsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "start_date": "2026-11-02",
                "time_zone": "America/Chicago",
            },
            test_output=[
                ("fulfillments", [TEST_FULFILLMENT]),
                ("total", 1),
                ("has_more", False),
            ],
            test_mock={
                "list_fulfillments": lambda credentials, data: FulfillmentsPage(
                    total=1, page=1, pages=1, fulfillments=[_TEST_RECORD]
                )
            },
            effect=BlockEffect.READ,
            display_name="List ShipStation Fulfillments",
        )

    @staticmethod
    async def list_fulfillments(
        credentials: APIKeyCredentials, data: Input
    ) -> FulfillmentsPage:
        params = {
            **data.paging(),
            **data.period("create_date_start", "create_date_end"),
            "sort_by": "created_at",
            "sort_dir": "desc",
        }
        if data.order_number.strip():
            params["shipment_number"] = data.order_number.strip()
        return await ShipStationAPI(credentials).get(
            FulfillmentsPage, "/v2/fulfillments", params
        )

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        reply = await self.list_fulfillments(credentials, input_data)
        zone = input_data.zone()
        yield "fulfillments", [
            record.shown(zone) for record in newest_first(reply.fulfillments)
        ]
        async for output in paging_outputs(reply):
            yield output
