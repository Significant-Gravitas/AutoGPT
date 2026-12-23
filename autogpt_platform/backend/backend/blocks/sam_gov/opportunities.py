from datetime import date
from typing import Annotated, Literal

from pydantic import AliasChoices, BaseModel, Field, StringConstraints, model_validator

from backend.sdk import (
    APIKeyCredentials,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaOutput,
    SchemaField,
)

from ._api import TEST_CREDENTIALS, TEST_INPUT, SamGovBlockBase, SamGovInput, parse

# The set-aside codes the Get Opportunities API accepts, one per search.
SetAside = Literal[
    "",
    "SBA",
    "SBP",
    "8A",
    "8AN",
    "HZC",
    "HZS",
    "SDVOSBC",
    "SDVOSBS",
    "WOSB",
    "WOSBSS",
    "EDWOSB",
    "EDWOSBSS",
    "LAS",
    "IEE",
    "ISBEE",
    "BICiv",
    "VSA",
    "VSS",
]


class Opportunity(BaseModel):
    notice_id: str = Field(
        validation_alias=AliasChoices("notice_id", "noticeId"),
        pattern=r"^[A-Za-z0-9-]+$",
    )
    title: str
    solicitation_number: str | None = Field(
        None, validation_alias=AliasChoices("solicitation_number", "solicitationNumber")
    )
    agency: str | None = Field(
        None, validation_alias=AliasChoices("agency", "fullParentPathName")
    )
    notice_type: str | None = Field(
        None, validation_alias=AliasChoices("notice_type", "type")
    )
    posted: str | None = Field(
        None, validation_alias=AliasChoices("posted", "postedDate")
    )
    deadline: str | None = Field(
        None,
        validation_alias=AliasChoices(
            "deadline", "responseDeadLine", "reponseDeadLine"
        ),
    )
    naics: str | None = Field(None, validation_alias=AliasChoices("naics", "naicsCode"))
    set_aside: str | None = Field(
        None,
        validation_alias=AliasChoices("set_aside", "typeOfSetAside", "setAsideCode"),
    )
    set_aside_description: str | None = Field(
        None,
        validation_alias=AliasChoices(
            "set_aside_description", "typeOfSetAsideDescription", "setAside"
        ),
    )
    active: str | None = None
    url: str = ""

    @model_validator(mode="after")
    def link_to_notice(self):
        self.url = f"https://sam.gov/opp/{self.notice_id}/view"
        return self


class SamGovSearchOpportunitiesBlock(SamGovBlockBase):
    """https://open.gsa.gov/api/get-opportunities-public-api/"""

    class Input(SamGovInput):
        posted_from: date = SchemaField(
            description="First posting date in YYYY-MM-DD format"
        )
        posted_to: date = SchemaField(
            description="Last posting date in YYYY-MM-DD format, within one year of the start"
        )
        naics: Annotated[str, StringConstraints(pattern=r"^([0-9]{1,6})?$")] = (
            SchemaField(
                default="",
                description="NAICS industry code for your trade, for example 238220 for plumbing and HVAC",
            )
        )
        state: Annotated[str, StringConstraints(pattern=r"^([A-Za-z]{2})?$")] = (
            SchemaField(
                default="",
                description="Two-letter state code for the place of performance, for example TX",
            )
        )
        set_aside: SetAside = SchemaField(
            default="",
            description=(
                "Only notices set aside for this group. SBA is a total small "
                "business set-aside, 8A the 8(a) program, HZC HUBZone, SDVOSBC "
                "service-disabled veteran-owned and WOSB women-owned small business."
            ),
        )
        title: str = SchemaField(default="", description="Words in the notice title")
        notice_type: Literal["", "o", "k", "p", "r", "a", "s", "u", "g", "i"] = (
            SchemaField(
                default="",
                advanced=True,
                description=(
                    "Procurement type code. Use o for solicitations, k for combined "
                    "synopsis/solicitations, p for presolicitations or r for sources sought."
                ),
            )
        )
        solicitation_number: str = SchemaField(
            default="", description="Solicitation number to look up", advanced=True
        )
        page_size: int = SchemaField(
            default=25,
            ge=1,
            le=1000,
            description="Notices per page. Each page is one request against the key's daily limit.",
            advanced=True,
        )
        page: int = SchemaField(
            default=0,
            ge=0,
            description="Zero-based page number from the previous search's next_page",
            advanced=True,
        )

        @model_validator(mode="after")
        def check_range(self):
            start, end = self.posted_from, self.posted_to
            one_year_later = (start.year + 1, start.month, start.day)
            if end < start or (end.year, end.month, end.day) > one_year_later:
                raise ValueError(
                    "Choose a posting date range of at most one year, in chronological order."
                )
            return self

        def filters(self) -> dict[str, str | int]:
            optional = {
                "title": self.title.strip(),
                "state": self.state.upper(),
                "ncode": self.naics,
                "typeOfSetAside": self.set_aside,
                "ptype": self.notice_type,
                "solnum": self.solicitation_number.strip(),
            }
            # The API reads offset as a page index, not a record count.
            return {
                "postedFrom": self.posted_from.strftime("%m/%d/%Y"),
                "postedTo": self.posted_to.strftime("%m/%d/%Y"),
                "limit": self.page_size,
                "offset": self.page,
                **{key: value for key, value in optional.items() if value},
            }

    class Output(BlockSchemaOutput):
        notices: list[Opportunity] = SchemaField(
            description="Matching notices, with response deadlines and links to SAM.gov"
        )
        total_records: int = SchemaField(description="Matches across all pages")
        next_page: int = SchemaField(
            description="Next page when more notices are available. Keep the same filters and page size."
        )

    def __init__(self):
        super().__init__(
            id="ddfe96aa-26e2-49db-8b10-6cb17298c08b",
            description=(
                "Find federal contract opportunities on SAM.gov by posting date, "
                "NAICS industry code, state or small-business set-aside."
            ),
            categories={BlockCategory.SEARCH},
            input_schema=self.Input,
            output_schema=self.Output,
            effect=BlockEffect.READ,
            test_input={
                **TEST_INPUT,
                "posted_from": "2026-01-01",
                "posted_to": "2026-01-31",
            },
            test_credentials=TEST_CREDENTIALS,
            test_mock={
                "request": lambda *_, **__: {
                    "totalRecords": 0,
                    "opportunitiesData": [],
                }
            },
            test_output=[("notices", []), ("total_records", 0)],
        )

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        data = await self.request(
            credentials,
            "opportunities/v2/search",
            input_data.filters(),
            empty_on_404=True,
        )
        page = (
            parse(_Results, data)
            if data is not None
            else _Results(totalRecords=0, opportunitiesData=[])
        )
        yield "notices", page.opportunitiesData
        yield "total_records", page.totalRecords
        seen = (input_data.page + 1) * input_data.page_size
        if page.opportunitiesData and seen < page.totalRecords:
            yield "next_page", input_data.page + 1


class _Results(BaseModel):
    totalRecords: int = Field(ge=0)
    opportunitiesData: list[Opportunity] = Field(default_factory=list)
