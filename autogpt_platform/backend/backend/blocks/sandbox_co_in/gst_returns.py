"""See which GST returns an Indian business has filed, through Sandbox."""

import re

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
from ._records import GSTReturnFiling, filings, gstn_data, return_type_key

# Sandbox's test GSTIN with filed returns, and two of its documented filings.
_TEST_GSTIN = "33ABKCS2033B1ZW"
_TEST_FILINGS = [
    GSTReturnFiling(
        return_type="GSTR-1",
        period="2022-03",
        filed_on="2023-01-30",
        status="Filed",
        arn="AA3303220002437",
        filed_through="GSP",
        valid=True,
    ),
    GSTReturnFiling(
        return_type="GSTR-1",
        period="2022-02",
        filed_on="2023-01-30",
        status="Filed",
        arn="AA3302220002629",
        filed_through="GSP",
        valid=True,
    ),
]


class TrackIndiaGSTReturnsBlock(Block):
    """https://developer.sandbox.co.in/api-reference/gst/compliance/endpoints/public/track_gstrs"""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = sandbox_credentials_field()
        gstin: str = SchemaField(
            title="GSTIN", description="The business's GSTIN: 15 letters and digits"
        )
        financial_year: str = SchemaField(
            default="",
            description="The April-to-March year to list, like 2025-26. Empty for "
            "the current one",
        )
        return_type: str = SchemaField(
            default="",
            description="Only this return, like GSTR-1 or GSTR-3B. Empty for all",
        )
        accept_cached: bool = accept_cached_field()

    class Output(BlockSchemaOutput):
        returns: list[GSTReturnFiling] = SchemaField(
            description="Returns filed for the year, latest period first; empty "
            "when none were"
        )
        latest: dict[str, str] = SchemaField(
            description="The latest period filed for each return, like "
            '{"GSTR-1": "2025-09"}'
        )
        financial_year: str = SchemaField(description="The year listed, FY 2025-26")

    def __init__(self):
        super().__init__(
            id="fe783da0-3b14-4259-8eb4-a0712e2f3756",
            description=(
                "See which GST returns (GSTR-1, GSTR-3B and others) an Indian "
                "business has filed in a financial year, with the periods and "
                "filing dates. Use it to check that a supplier files on time."
            ),
            categories={BlockCategory.DATA},
            input_schema=TrackIndiaGSTReturnsBlock.Input,
            output_schema=TrackIndiaGSTReturnsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "gstin": _TEST_GSTIN,
                "financial_year": "2021-22",
            },
            test_output=[
                ("returns", _TEST_FILINGS),
                ("latest", {"GSTR-1": "2022-03"}),
                ("financial_year", "FY 2021-22"),
            ],
            test_mock={"track": lambda credentials, gstin, year, cached: _TEST_FILINGS},
            effect=BlockEffect.READ,
            display_name="Track India GST Returns",
        )

    @staticmethod
    async def track(
        credentials: SandboxCredentials, gstin: str, year: str, cached: bool
    ) -> list[GSTReturnFiling]:
        api = SandboxAPI(credentials)
        data = await api.post(
            "/gst/compliance/public/gstrs/track",
            {"gstin": gstin},
            params={"financial_year": year},
            cached=cached,
        )
        found = gstn_data(data, not_found="RET13510", secrets=api.secrets)
        return [] if found is None else filings(found)

    async def run(
        self, input_data: Input, *, credentials: SandboxCredentials, **kwargs
    ) -> BlockOutput:
        gstin = _inputs.gstin(input_data.gstin)
        year = _inputs.financial_year(input_data.financial_year)
        found = await self.track(credentials, gstin, year, input_data.accept_cached)
        wanted = return_type_key(input_data.return_type)
        if wanted:
            found = [one for one in found if return_type_key(one.return_type) == wanted]
        yield "returns", found
        yield "latest", _latest(found)
        yield "financial_year", year


def _latest(found: list[GSTReturnFiling]) -> dict[str, str]:
    """The latest period of each return. A period GSTN didn't send as MMYYYY
    stays as it came, so it is listed but never compared here."""
    latest: dict[str, str] = {}
    for filing in found:
        if not _READ_PERIOD.fullmatch(filing.period):
            continue
        if filing.period > latest.get(filing.return_type, ""):
            latest[filing.return_type] = filing.period
    return latest


_READ_PERIOD = re.compile(r"\d{4}-\d{2}")
