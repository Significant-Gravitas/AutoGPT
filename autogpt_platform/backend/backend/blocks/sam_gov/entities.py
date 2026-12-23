from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

from backend.sdk import (
    APIKeyCredentials,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaOutput,
    SchemaField,
)

from ._api import TEST_CREDENTIALS, TEST_INPUT, SamGovBlockBase, SamGovInput, parse

Uei = Annotated[str, StringConstraints(to_upper=True, pattern=r"^[a-zA-Z0-9]{12}$")]


class SamGovGetRegistrationBlock(SamGovBlockBase):
    """https://open.gsa.gov/api/entity-api/"""

    class Input(SamGovInput):
        uei: Uei = SchemaField(
            description="The business's 12-character Unique Entity ID (UEI)",
        )

    class Output(BlockSchemaOutput):
        found: bool = SchemaField(
            description=(
                "Whether SAM.gov returned a public registration for this UEI. "
                "False is not proof the business is unregistered or ineligible: "
                "a business that opted out of public display looks the same as "
                "one that never registered."
            )
        )
        legal_name: str = SchemaField(description="Registered legal business name")
        registration_status: str = SchemaField(
            description="SAM.gov registration status, such as Active or Expired"
        )
        expiration_date: str = SchemaField(
            description="Registration expiration date (YYYY-MM-DD), when published"
        )

    def __init__(self):
        super().__init__(
            id="315ddfb6-49a1-4c85-80f2-a43596550b03",
            description=(
                "Check a public SAM.gov registration by UEI: whether it is active "
                "or expired and when it expires. A business that opted out of "
                "public display is reported as not found, so not found does not "
                "mean the business is unregistered or ineligible."
            ),
            categories={BlockCategory.SEARCH},
            input_schema=self.Input,
            output_schema=self.Output,
            effect=BlockEffect.READ,
            test_input={**TEST_INPUT, "uei": "ABCD1234EF56"},
            test_credentials=TEST_CREDENTIALS,
            test_mock={"request": lambda *_: {"entityData": []}},
            test_output=[("found", False)],
        )

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        data = await self.request(
            credentials,
            "entity-information/v4/entities",
            {"ueiSAM": input_data.uei, "includeSections": "entityRegistration"},
        )
        records = parse(_Entities, data).entityData if data is not None else []
        for record in records:
            registration = record.entityRegistration
            if (
                registration.ueiSAM != input_data.uei
                or registration.publicDisplayFlag != "Y"
            ):
                continue
            if (
                not registration.legalBusinessName
                or not registration.registrationStatus
            ):
                raise ValueError("SAM.gov returned an incomplete registration.")
            yield "found", True
            yield "legal_name", registration.legalBusinessName
            yield "registration_status", registration.registrationStatus
            if registration.registrationExpirationDate:
                yield "expiration_date", registration.registrationExpirationDate
            return
        yield "found", False


class _Registration(BaseModel):
    ueiSAM: str | None = None
    publicDisplayFlag: str | None = None
    legalBusinessName: str | None = None
    registrationStatus: str | None = None
    registrationExpirationDate: str | None = None


class _Entity(BaseModel):
    entityRegistration: _Registration


class _Entities(BaseModel):
    entityData: list[_Entity] = Field(default_factory=list)
