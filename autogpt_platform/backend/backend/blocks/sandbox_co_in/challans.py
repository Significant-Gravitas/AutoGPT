"""Check whether an Indian income tax challan was paid, through Sandbox."""

from datetime import datetime
from typing import Annotated, Any

from pydantic import BaseModel, Field

from backend.blocks._person import PersonUse
from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    CredentialsMetaInput,
    SchemaField,
)

from . import _inputs
from ._api import SandboxAPI
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    SandboxCredentials,
    sandbox_credentials_field,
)
from ._records import Text, parsed


class ChallanStatus(BaseModel):
    status: str
    paid_on: str = ""


# Sandbox's documented example of a paid challan; its data is made up.
_TEST_INPUT = {
    "crn": "26091000054321",
    "pan_or_tan": "ABCPS1234K",
    "taxpayer_consented": True,
    "reason": "Confirm advance tax payment for TY 2026-27",
}
_TEST_STATUS = ChallanStatus(status="paid", paid_on="2026-09-12")


class GetIndiaTaxChallanStatusBlock(Block):
    """https://developer.sandbox.co.in/api-reference/it/compliance/tax-payment/endpoints/get-payment-status"""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = sandbox_credentials_field()
        crn: str = SchemaField(
            title="CRN", description="The challan reference number (CRN): 14 digits"
        )
        pan_or_tan: str = SchemaField(
            title="PAN or TAN", description="The PAN or TAN the challan was made for"
        )
        taxpayer_consented: bool = SchemaField(
            default=False,
            description="Whether the taxpayer agreed to this check: yourself for "
            "your own challan, or your client. Sandbox refuses it without consent",
        )
        reason: str = SchemaField(
            description="Why you are checking, in at least 20 characters, such as "
            "confirming an advance tax payment"
        )

    class Output(BlockSchemaOutput):
        status: str = SchemaField(
            description="paid, payment_not_initiated, payment_initiated, "
            "payment_failed, no_response_from_bank (check again later) or expired "
            "(make a new challan)"
        )
        paid: bool = SchemaField(description="Whether the tax was paid")
        paid_on: str = SchemaField(
            description="The day it was paid, YYYY-MM-DD in India; empty unless paid"
        )

    def __init__(self):
        super().__init__(
            id="9b3d23ad-e516-4de2-83a9-d0b31b470dc6",
            description=(
                "Check whether an Indian income tax challan was paid, by its "
                "challan reference number (CRN) and the PAN or TAN it was made for."
            ),
            categories={BlockCategory.DATA},
            input_schema=GetIndiaTaxChallanStatusBlock.Input,
            output_schema=GetIndiaTaxChallanStatusBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, **_TEST_INPUT},
            test_output=[
                ("status", "paid"),
                ("paid", True),
                ("paid_on", "2026-09-12"),
            ],
            test_mock={"check": lambda credentials, body: _TEST_STATUS},
            effect=BlockEffect.READ,
            display_name="Get India Tax Challan Status",
        )

    @staticmethod
    async def check(
        credentials: SandboxCredentials, body: dict[str, Any]
    ) -> ChallanStatus:
        data = await SandboxAPI(credentials).post(
            "/it/compliance/portal/public/tax-payment/challan/payment-status", body
        )
        return parsed(_RawStatus, data).plain()

    async def run(
        self, input_data: Input, *, credentials: SandboxCredentials, **kwargs
    ) -> BlockOutput:
        body = {
            "@entity": "in.co.sandbox.it.compliance.tax_payment.challan."
            "payment_status.request",
            "crn": _inputs.crn(input_data.crn),
            **_inputs.pan_or_tan(input_data.pan_or_tan),
            "consent": "Y",
            "reason": _inputs.reason_with_consent(
                input_data.taxpayer_consented,
                input_data.reason,
                whose="the taxpayer's",
                field="Taxpayer Consented",
            ),
        }
        found = await self.check(credentials, body)
        yield "status", found.status
        yield "paid", found.status.lower() == "paid"
        yield "paid_on", found.paid_on


class _RawStatus(BaseModel):
    # Without a status there is no answer, so the reply can't be read.
    status: Annotated[Text, Field(min_length=1)]
    paid_date_epoch: int | None = None

    def plain(self) -> ChallanStatus:
        paid_on = ""
        if self.paid_date_epoch is not None:
            moment = datetime.fromtimestamp(self.paid_date_epoch / 1000, _inputs.INDIA)
            paid_on = moment.date().isoformat()
        return ChallanStatus(status=self.status, paid_on=paid_on)
