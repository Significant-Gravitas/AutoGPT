"""Void a shipping label."""

from pydantic import BaseModel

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
from ._records import Record, one_line

_ALREADY_VOID = "label_already_voided"
_REASONS = {
    "label_not_found_within_void_period": "It is too old to void.",
    "label_already_used": "The carrier has already scanned it.",
    _ALREADY_VOID: "It was voided before.",
    "contact_carrier": "The carrier has to be contacted about it.",
}


class VoidResult(BaseModel):
    voided: bool
    message: str


class VoidReply(Record):
    """https://docs.shipstation.com/void-labels"""

    approved: bool
    message: str = ""
    reason_code: str = ""

    @property
    def result(self) -> VoidResult:
        why = "" if self.approved else _REASONS.get(self.reason_code, "")
        return VoidResult(
            voided=self.approved or self.reason_code == _ALREADY_VOID,
            message=f"{why} {one_line(self.message)}".strip(),
        )


class ShipStationVoidLabelBlock(Block):
    """Asks the carrier to cancel a label that won't be used."""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = shipstation_credentials_field()
        label_id: str = SchemaField(
            description="From List ShipStation Labels, e.g. se-396884371"
        )

    class Output(BlockSchemaOutput):
        voided: bool = SchemaField(
            description="False if the carrier refused: the label is still good"
        )
        message: str = SchemaField(
            description="What the carrier said, often about the refund"
        )
        label_id: str = SchemaField(description="The label it was about")

    def __init__(self):
        super().__init__(
            id="caf7af4f-75f4-4ba5-a778-a4fb57cfd2eb",
            description=(
                "Void a ShipStation label that won't be used. This can't be undone. "
                "For a label already paid for, it also asks the carrier for a "
                "refund, which the carrier can refuse."
            ),
            categories={BlockCategory.DATA},
            input_schema=ShipStationVoidLabelBlock.Input,
            output_schema=ShipStationVoidLabelBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "label_id": "se-396884371",
            },
            test_output=[
                ("voided", True),
                ("message", "This label has been voided."),
                ("label_id", "se-396884371"),
            ],
            test_mock={
                "void": lambda credentials, label_id: VoidResult(
                    voided=True, message="This label has been voided."
                )
            },
            effect=BlockEffect.EXTERNAL,
            display_name="Void ShipStation Label",
        )

    @staticmethod
    async def void(credentials: APIKeyCredentials, label_id: str) -> VoidResult:
        reply = await ShipStationAPI(credentials).write(
            VoidReply,
            "PUT",
            f"/v2/labels/{label_id}/void",
            if_unknown=(
                "The label may have been voided. Look at its status with List "
                "ShipStation Labels before trying again."
            ),
        )
        return reply.result

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        label_id = path_id(input_data.label_id, "label")
        result = await self.void(credentials, label_id)
        yield "voided", result.voided
        yield "message", result.message
        yield "label_id", label_id
