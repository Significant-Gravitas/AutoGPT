"""List a ShipStation account's shipments, which its app calls orders."""

from typing import Literal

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
from ._paging import PageOutput, PeriodInput, paging_outputs
from ._records import newest_first
from ._shipments import (
    TEST_RECORD,
    TEST_SHIPMENT,
    ShipmentsPage,
    ShipStationShipment,
)

# ShipStation refuses pages of this list that reach further than this.
MAX_REACH = 10_000

ShipmentStatus = Literal["any", "pending", "processing", "label_purchased", "cancelled"]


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
                    total=1, page=1, pages=1, shipments=[TEST_RECORD]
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
