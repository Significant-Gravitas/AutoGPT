"""List a ShipStation account's labels."""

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

from ._api import ShipStationAPI, path_id
from ._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from ._labels import (
    TEST_LABEL,
    TEST_LABEL_REPLY,
    LabelRecord,
    LabelsPage,
    ShipStationLabel,
)
from ._paging import PageOutput, PeriodInput, paging_outputs
from ._records import newest_first

LabelStatus = Literal["any", "processing", "completed", "error", "voided"]


class ShipStationListLabelsBlock(Block):
    """What was bought, what it cost, and where it is."""

    person_use = PersonUse.CANT_TELL

    class Input(PeriodInput):
        status: LabelStatus = SchemaField(
            advanced=False,
            default="any",
            description="completed: bought and not voided",
        )
        shipment_id: str = SchemaField(
            advanced=False, default="", description="Only the labels of this shipment"
        )
        tracking_number: str = SchemaField(
            advanced=False,
            default="",
            description="Only the label with this tracking number",
        )

    class Output(PageOutput):
        labels: list[ShipStationLabel] = SchemaField(
            description="Newest first, by when they were made"
        )

    def __init__(self):
        super().__init__(
            id="68171e83-0cde-49cf-a00a-ced0d6cb13d8",
            description=(
                "List the shipping labels bought in ShipStation on some days, with "
                "cost, tracking number and where the package is. Also finds the "
                "label of a shipment or a tracking number."
            ),
            categories={BlockCategory.DATA},
            input_schema=ShipStationListLabelsBlock.Input,
            output_schema=ShipStationListLabelsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "shipment_id": TEST_LABEL.shipment_id,
            },
            test_output=[
                ("labels", [TEST_LABEL]),
                ("total", 1),
                ("has_more", False),
            ],
            test_mock={
                "list_labels": lambda credentials, data: LabelsPage(
                    total=1,
                    page=1,
                    pages=1,
                    labels=[LabelRecord.model_validate(TEST_LABEL_REPLY)],
                )
            },
            effect=BlockEffect.READ,
            display_name="List ShipStation Labels",
        )

    @staticmethod
    async def list_labels(credentials: APIKeyCredentials, data: Input) -> LabelsPage:
        params = {
            **data.paging(),
            **data.period("created_at_start", "created_at_end"),
            "sort_by": "created_at",
            "sort_dir": "desc",
        }
        if data.status != "any":
            params["label_status"] = data.status
        if data.shipment_id.strip():
            params["shipment_id"] = path_id(data.shipment_id, "shipment")
        if data.tracking_number.strip():
            params["tracking_number"] = data.tracking_number.strip()
        return await ShipStationAPI(credentials).get(LabelsPage, "/v2/labels", params)

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        reply = await self.list_labels(credentials, input_data)
        zone = input_data.zone()
        test_key = ShipStationAPI(credentials).is_test
        yield "labels", [
            record.shown(test_key, zone) for record in newest_first(reply.labels)
        ]
        async for output in paging_outputs(reply):
            yield output
