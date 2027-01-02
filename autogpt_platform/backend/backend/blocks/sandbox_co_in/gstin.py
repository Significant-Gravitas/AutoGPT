"""Look up GST registrations on India's GST Network, through Sandbox."""

from typing import Any

from pydantic import BaseModel, RootModel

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
from ._errors import unreadable
from ._records import GSTPlace, GSTTaxpayer, Text, gstn_data, parsed, taxpayer

# Sandbox's test GSTIN for a registered business, with its documented answer.
_TEST_GSTIN = "29AFSPB9500E1ZY"
_TEST_TAXPAYER = GSTTaxpayer(
    gstin=_TEST_GSTIN,
    legal_name="Vicky Pvt Ltd",
    trade_name="Vicky Pvt Ltd",
    status="Active",
    taxpayer_type="Regular",
    constitution="Proprietorship",
    registered_on="2019-10-18",
    last_updated="2019-10-18",
    nature_of_business=["Supplier of Services"],
    e_invoicing=False,
    principal_place=GSTPlace(
        address="26666, Block 77, Wellington New Place, Prestige Shantiniketan, "
        "Level 05, Whitefield Main Road, Near ITPL, Bangalore, Bengaluru Urban, "
        "Karnataka, 560048",
        activity="Supplier of Services",
    ),
    state_jurisdiction="LGSTO 036 - Bengaluru",
    centre_jurisdiction="RANGE-DED8",
)


class LookUpIndiaGSTINBlock(Block):
    """https://developer.sandbox.co.in/api-reference/gst/compliance/endpoints/public/search_gstin"""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = sandbox_credentials_field()
        gstin: str = SchemaField(
            title="GSTIN", description="The GSTIN to check: 15 letters and digits"
        )
        accept_cached: bool = accept_cached_field()

    class Output(BlockSchemaOutput):
        found: bool = SchemaField(
            description="Whether the GST Network has a registration with this GSTIN; "
            "if not, active is false, the names and status are empty and taxpayer "
            "is left out"
        )
        active: bool = SchemaField(description="Whether the registration is active")
        status: str = SchemaField(
            description="Active, Cancelled, Suspended, Inactive or Provisional"
        )
        legal_name: str = SchemaField(description="The name registered for GST")
        trade_name: str = SchemaField(description="The name it trades under")
        taxpayer: GSTTaxpayer = SchemaField(
            description="Everything the registration says: type, constitution, "
            "dates, addresses and what the business does"
        )

    def __init__(self):
        super().__init__(
            id="424e27fd-aafe-40d6-b2a3-2a434e4bc5e0",
            description=(
                "Check an Indian GSTIN (GST number) with the GST Network: whether "
                "it is registered and active, and the business's legal and trade "
                "names, address, taxpayer type and registration date. Use it to "
                "verify a supplier before paying them."
            ),
            categories={BlockCategory.DATA},
            input_schema=LookUpIndiaGSTINBlock.Input,
            output_schema=LookUpIndiaGSTINBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "gstin": _TEST_GSTIN},
            test_output=[
                ("found", True),
                ("active", True),
                ("status", "Active"),
                ("legal_name", "Vicky Pvt Ltd"),
                ("trade_name", "Vicky Pvt Ltd"),
                ("taxpayer", _TEST_TAXPAYER),
            ],
            test_mock={"look_up": lambda credentials, gstin, cached: _TEST_TAXPAYER},
            effect=BlockEffect.READ,
            display_name="Look Up India GSTIN",
        )

    @staticmethod
    async def look_up(
        credentials: SandboxCredentials, gstin: str, cached: bool
    ) -> GSTTaxpayer | None:
        api = SandboxAPI(credentials)
        data = await api.post(
            "/gst/compliance/public/gstin/search", {"gstin": gstin}, cached=cached
        )
        found = gstn_data(data, not_found="FO8000", secrets=api.secrets)
        if found is None:
            return None
        record = taxpayer(found)
        # Only FO8000 means "not found". A success that names no registration,
        # or no status for it, can't be read as one that exists.
        if not (record.gstin and record.status):
            raise unreadable()
        return record

    async def run(
        self, input_data: Input, *, credentials: SandboxCredentials, **kwargs
    ) -> BlockOutput:
        gstin = _inputs.gstin(input_data.gstin)
        found = await self.look_up(credentials, gstin, input_data.accept_cached)
        yield "found", found is not None
        # With no registration, the plain outputs go out empty, so the steps
        # wired to them still run.
        record = found or GSTTaxpayer(gstin=gstin)
        yield "active", record.status.lower() == "active"
        yield "status", record.status
        yield "legal_name", record.legal_name
        yield "trade_name", record.trade_name
        if found is not None:
            yield "taxpayer", found


class FindIndiaGSTINsByPANBlock(Block):
    """https://developer.sandbox.co.in/api-reference/gst/compliance/endpoints/public/search_pan_state_code"""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = sandbox_credentials_field()
        pan: str = SchemaField(
            title="PAN", description="The business's PAN: ten letters and digits"
        )
        state_code: str = SchemaField(
            description="The state's two-digit GST code, the first two digits of "
            "its GSTINs: 27 is Maharashtra, 29 Karnataka, 07 Delhi"
        )
        accept_cached: bool = accept_cached_field()

    class Output(BlockSchemaOutput):
        registrations: list[GSTTaxpayer] = SchemaField(
            description="The GSTINs under this PAN in the state, active or not, "
            "with each one's names and status; empty when there are none"
        )

    def __init__(self):
        super().__init__(
            id="459eefbb-eea7-495c-8eb0-6fdcc5904217",
            description=(
                "Find the GSTINs (GST registrations) an Indian business holds "
                "under its PAN in one state, with each one's names and status."
            ),
            categories={BlockCategory.DATA},
            input_schema=FindIndiaGSTINsByPANBlock.Input,
            output_schema=FindIndiaGSTINsByPANBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "pan": "AFSPB9500E",
                "state_code": "29",
            },
            test_output=[("registrations", [_TEST_TAXPAYER])],
            test_mock={
                "find": lambda credentials, pan, state_code, cached: [_TEST_TAXPAYER]
            },
            effect=BlockEffect.READ,
            display_name="Find India GSTINs by PAN",
        )

    @staticmethod
    async def find(
        credentials: SandboxCredentials, pan: str, state_code: str, cached: bool
    ) -> list[GSTTaxpayer]:
        api = SandboxAPI(credentials)
        data = await api.post(
            "/gst/compliance/public/pan/search",
            {"pan": pan},
            params={"state_code": state_code},
            cached=cached,
        )
        found = gstn_data(data, not_found="NOGSTIN", secrets=api.secrets)
        if found is None:
            return []
        registrations = parsed(_Registrations, found).root
        return [one.plain() for one in registrations]

    async def run(
        self, input_data: Input, *, credentials: SandboxCredentials, **kwargs
    ) -> BlockOutput:
        pan = _inputs.pan(input_data.pan)
        state_code = _inputs.state_code(input_data.state_code)
        yield "registrations", await self.find(
            credentials, pan, state_code, input_data.accept_cached
        )


class _Registration(BaseModel):
    gstin: Text = ""
    data: dict[str, Any] | None = None

    def plain(self) -> GSTTaxpayer:
        """The registration, named by its GSTIN from inside or outside. One with
        neither can't be told from any other, so the reply can't be read."""
        record = taxpayer(self.data or {})
        gstin = record.gstin or self.gstin
        if not gstin:
            raise unreadable()
        return record.model_copy(update={"gstin": gstin})


_Registrations = RootModel[list[_Registration]]
