"""Where a package is, for a label bought in ShipStation."""

from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from backend.blocks._person import PersonUse
from backend.sdk import (
    APIKeyCredentials,
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    CredentialsMetaInput,
    SchemaField,
)

from ._api import ShipStationAPI, path_id
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    shipstation_credentials_field,
)
from ._dates import local_time, parse_zone, plain_day
from ._labels import LabelsPage, is_test_label
from ._records import Address, Moment, Record, newest_first

UTC = ZoneInfo("UTC")
# https://docs.shipstation.com/tracking#tracking-status-codes
_STATUS = {
    "AC": "accepted",
    "IT": "in_transit",
    "DE": "delivered",
    "EX": "exception",
    "AT": "delivery_attempted",
    "NY": "not_yet_with_carrier",
    "SP": "at_collection_point",
}


class TrackingEvent(BaseModel):
    time: str = Field(description="In the time zone given, or else in UTC")
    description: str
    place: str


class ShipStationTracking(BaseModel):
    label_id: str
    status: str
    description: str
    tracking_number: str
    tracking_url: str
    shipped_on: str
    expected_on: str
    delivered_at: str
    problem: str
    events: list[TrackingEvent]


class _Event(Address):
    occurred_at: Moment | None = None
    description: str = ""
    status_description: str = ""

    def shown(self, zone: ZoneInfo) -> TrackingEvent:
        return TrackingEvent(
            time=local_time(self.occurred_at, zone),
            description=self.description or self.status_description,
            place=self.place,
        )


class TrackingReply(Record):
    tracking_number: str = ""
    tracking_url: str = ""
    status_code: str = ""
    status_description: str = ""
    carrier_status_description: str = ""
    ship_date: Moment | None = None
    estimated_delivery_date: Moment | None = None
    actual_delivery_date: Moment | None = None
    exception_description: str = ""
    events: list[_Event] = Field(default_factory=list)

    def shown(self, label_id: str, zone: ZoneInfo) -> ShipStationTracking:
        return ShipStationTracking(
            label_id=label_id,
            status=_STATUS.get(self.status_code, "unknown"),
            description=self.carrier_status_description or self.status_description,
            tracking_number=self.tracking_number,
            tracking_url=self.tracking_url,
            shipped_on=plain_day(self.ship_date),
            expected_on=plain_day(self.estimated_delivery_date),
            delivered_at=local_time(self.actual_delivery_date, zone),
            problem=self.exception_description,
            events=[event.shown(zone) for event in self.events],
        )


TEST_TRACKING = ShipStationTracking(
    label_id="se-324658",
    status="delivered",
    description="DELIVERED",
    tracking_number="1Z932R800390810600",
    tracking_url="",
    shipped_on="2026-10-25",
    expected_on="2026-10-27",
    delivered_at="2026-10-27T11:59:03+00:00",
    problem="",
    events=[
        TrackingEvent(
            time="2026-10-25T12:32:00+00:00",
            description="Arrived at UPS Facility",
            place="OCEANSIDE, CA 92056",
        )
    ],
)


class ShipStationTrackPackageBlock(Block):
    """Follows a package by its label or its tracking number."""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = shipstation_credentials_field()
        tracking_number: str = SchemaField(
            advanced=False, default="", description="Give this or the label ID"
        )
        label_id: str = SchemaField(
            advanced=False,
            default="",
            description="From List ShipStation Labels, e.g. se-324658",
        )
        time_zone: str = SchemaField(
            default="",
            description="What to show times in, e.g. America/Chicago. Empty means UTC",
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        status: str = SchemaField(
            description=(
                "accepted, in_transit, delivered, exception, delivery_attempted, "
                "not_yet_with_carrier, at_collection_point or unknown"
            )
        )
        description: str = SchemaField(description="The status in the carrier's words")
        problem: str = SchemaField(description="What went wrong, if anything did")
        expected_on: str = SchemaField(description="Expected delivery day, if known")
        delivered_at: str = SchemaField(
            description="When it was delivered, in the time zone given, or else in UTC"
        )
        shipped_on: str = SchemaField(description="Day it was shipped, if known")
        tracking_number: str = SchemaField(description="The carrier's number")
        tracking_url: str = SchemaField(description="The carrier's page, if any")
        events: list[TrackingEvent] = SchemaField(
            description="Where it has been, as ShipStation orders them"
        )
        label_id: str = SchemaField(description="The package's label")
        is_test: bool = SchemaField(
            description="True for a sandbox label, which follows no real package"
        )

    def __init__(self):
        super().__init__(
            id="3af9c54b-68e9-4577-b28e-4adbf0ffa0bc",
            description=(
                "See where a package is and when it should arrive, by tracking "
                "number or label. Only for labels bought in this ShipStation "
                "account."
            ),
            categories={BlockCategory.DATA},
            input_schema=ShipStationTrackPackageBlock.Input,
            output_schema=ShipStationTrackPackageBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "label_id": TEST_TRACKING.label_id,
            },
            test_output=[
                ("status", "delivered"),
                ("description", "DELIVERED"),
                ("problem", ""),
                ("expected_on", "2026-10-27"),
                ("delivered_at", "2026-10-27T11:59:03+00:00"),
                ("shipped_on", "2026-10-25"),
                ("tracking_number", TEST_TRACKING.tracking_number),
                ("tracking_url", ""),
                ("events", TEST_TRACKING.events),
                ("label_id", TEST_TRACKING.label_id),
                ("is_test", False),
            ],
            test_mock={"track": lambda credentials, data: TEST_TRACKING},
            effect=BlockEffect.READ,
            display_name="Track ShipStation Package",
        )

    @staticmethod
    async def track(credentials: APIKeyCredentials, data: Input) -> ShipStationTracking:
        number = data.tracking_number.strip()
        if bool(number) == bool(data.label_id.strip()):
            raise ValueError("Give either a tracking number or a label ID.")
        zone = parse_zone(data.time_zone) if data.time_zone.strip() else UTC
        api = ShipStationAPI(credentials)
        label_id = (
            await _label_with(api, number)
            if number
            else path_id(data.label_id, "label")
        )
        reply = await api.get(TrackingReply, f"/v2/labels/{label_id}/track")
        return reply.shown(label_id, zone)

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.track(credentials, input_data)
        yield "status", found.status
        yield "description", found.description
        yield "problem", found.problem
        yield "expected_on", found.expected_on
        yield "delivered_at", found.delivered_at
        yield "shipped_on", found.shipped_on
        yield "tracking_number", found.tracking_number
        yield "tracking_url", found.tracking_url
        yield "events", found.events
        yield "label_id", found.label_id
        yield "is_test", is_test_label(
            found.label_id, ShipStationAPI(credentials).is_test
        )


async def _label_with(api: ShipStationAPI, tracking_number: str) -> str:
    """ShipStation's Standard plan can only track by label."""
    found = await api.get(
        LabelsPage,
        "/v2/labels",
        {"tracking_number": tracking_number, "page_size": "100"},
    )
    labels = newest_first(found.labels)
    label = next((one for one in labels if not one.is_void), None) or next(
        iter(labels), None
    )
    if not label:
        raise ValueError(
            "No label in this ShipStation account has that tracking number. Only "
            "packages whose label was bought in ShipStation can be tracked here."
        )
    return path_id(label.label_id, "label")
