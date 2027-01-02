"""Verify an Indian PAN against the Income Tax Department's records, through Sandbox."""

from typing import Annotated, Any, Literal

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
    accept_cached_field,
    sandbox_credentials_field,
)
from ._records import Text, parsed

AadhaarLink = Literal["yes", "no", "not_applicable", "unknown"]


class PANVerification(BaseModel):
    valid: bool
    event_marked: bool
    status: str
    category: str
    name_matches: bool | None
    date_of_birth_matches: bool | None
    aadhaar_linked: AadhaarLink
    remarks: str


# Sandbox's first documented test PAN, with its answer.
_TEST_INPUT = {
    "pan": "XXXPX1234A",
    "name": "John Ronald Doe",
    "date_of_birth": "2001-11-11",
    "holder_consented": True,
    "reason": "Checking a new supplier before paying them",
}
_TEST_RESULT = PANVerification(
    valid=True,
    event_marked=False,
    status="Existing and Valid",
    category="individual",
    name_matches=True,
    date_of_birth_matches=True,
    aadhaar_linked="yes",
    remarks="",
)


class VerifyIndiaPANBlock(Block):
    """https://developer.sandbox.co.in/api-reference/kyc/pan/endpoints/verify_pan_details"""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = sandbox_credentials_field()
        pan: str = SchemaField(
            title="PAN", description="The PAN to verify: ten letters and digits"
        )
        name: str = SchemaField(description="The name exactly as on the PAN card")
        date_of_birth: str = SchemaField(
            description="Date of birth, or of incorporation for a business: "
            "YYYY-MM-DD, or DD/MM/YYYY as on the card"
        )
        holder_consented: bool = SchemaField(
            default=False,
            description="Whether the PAN holder agreed to this check. Sandbox "
            "refuses it without their consent",
        )
        reason: str = SchemaField(
            description="Why you are checking, in at least 20 characters, such as "
            "verifying a supplier before paying them"
        )
        accept_cached: bool = accept_cached_field()

    class Output(BlockSchemaOutput):
        valid: bool = SchemaField(
            description="Whether the PAN exists and is valid. A valid PAN can still "
            "be marked with the holder's death, a liquidation or a merger: check "
            "event_marked before paying"
        )
        event_marked: bool = SchemaField(
            description="Whether the department marks an event on this valid PAN, "
            "such as the holder's death, a liquidation or a merger; remarks says "
            "which"
        )
        status: str = SchemaField(
            description="The department's words for it, such as Existing and Valid"
        )
        category: str = SchemaField(
            description="individual, company, trust, firm and so on"
        )
        name_matches: bool | None = SchemaField(
            description="Whether the name matches the department's record"
        )
        date_of_birth_matches: bool | None = SchemaField(
            description="Whether the date matches the department's record"
        )
        aadhaar_linked: AadhaarLink = SchemaField(
            description="Whether the PAN is linked to Aadhaar; not_applicable for "
            "businesses. An individual's unlinked PAN may be inoperative, which "
            "raises the TDS on payments to them"
        )
        remarks: str = SchemaField(
            description="Anything the department notes, such as a holder who has "
            "died or a company that has merged"
        )

    def __init__(self):
        super().__init__(
            id="a6b7d327-0ce1-4375-b894-7014dbe556e3",
            description=(
                "Verify an Indian PAN (Permanent Account Number) with the Income "
                "Tax Department: whether it is valid, whether the name and date of "
                "birth match, and whether it is linked to Aadhaar. Needs the "
                "holder's consent."
            ),
            categories={BlockCategory.DATA},
            input_schema=VerifyIndiaPANBlock.Input,
            output_schema=VerifyIndiaPANBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, **_TEST_INPUT},
            test_output=[
                (name, value) for name, value in _TEST_RESULT.model_dump().items()
            ],
            test_mock={"verify": lambda credentials, body, cached: _TEST_RESULT},
            effect=BlockEffect.READ,
            display_name="Verify India PAN",
        )

    @staticmethod
    async def verify(
        credentials: SandboxCredentials, body: dict[str, Any], cached: bool
    ) -> PANVerification:
        data = await SandboxAPI(credentials).post(
            "/kyc/pan/verify", body, cached=cached
        )
        return parsed(_RawVerification, data).plain()

    async def run(
        self, input_data: Input, *, credentials: SandboxCredentials, **kwargs
    ) -> BlockOutput:
        body = _request(input_data)
        result = await self.verify(credentials, body, input_data.accept_cached)
        for name, value in result.model_dump().items():
            yield name, value


def _request(input_data: VerifyIndiaPANBlock.Input) -> dict[str, Any]:
    name = " ".join(input_data.name.split())
    if len(name) < 2:
        raise ValueError("Give the name as it is on the PAN card.")
    return {
        "@entity": "in.co.sandbox.kyc.pan_verification.request",
        "pan": _inputs.pan(input_data.pan),
        "name_as_per_pan": name,
        "date_of_birth": _inputs.date_of_birth(input_data.date_of_birth),
        "consent": "Y",
        "reason": _inputs.reason_with_consent(
            input_data.holder_consented,
            input_data.reason,
            whose="the PAN holder's",
            field="Holder Consented",
        ),
    }


class _RawVerification(BaseModel):
    # Without a status there is no answer, so the reply can't be read.
    status: Annotated[Text, Field(min_length=1)]
    status_code: Text = ""
    status_description: Text = ""
    category: Text = ""
    remarks: Text = ""
    name_as_per_pan_match: bool | None = None
    date_of_birth_match: bool | None = None
    aadhaar_seeding_status: Text = ""

    def plain(self) -> PANVerification:
        valid = self.status.lower() == "valid"
        return PANVerification(
            valid=valid,
            event_marked=valid and self._event_marked(),
            status=self.status_description or self.status,
            category=self.category,
            name_matches=self.name_as_per_pan_match,
            date_of_birth_matches=self.date_of_birth_match,
            aadhaar_linked=_AADHAAR.get(self.aadhaar_seeding_status.lower(), "unknown"),
            remarks=self.remarks,
        )

    def _event_marked(self) -> bool:
        """The department's code for a valid PAN is E alone; E and another letter
        marks an event (ED death, EL liquidation, EM merger and more). Remarks
        name the event when no code comes back."""
        return self.status_code.upper() not in ("", "E") or bool(self.remarks)


_AADHAAR: dict[str, AadhaarLink] = {"y": "yes", "n": "no", "na": "not_applicable"}
