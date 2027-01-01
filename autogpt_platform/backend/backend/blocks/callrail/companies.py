"""Find the companies and tracking numbers that other CallRail blocks filter by."""

from typing import Literal

from pydantic import AliasChoices, AliasPath, Field

from backend.blocks._person import PersonUse
from backend.sdk import Block, BlockCategory, BlockEffect, BlockOutput, SchemaField

from ._accounts import AccountInput, account_path
from ._api import CallRailAPI, Params
from ._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT, CallRailCredentials
from ._filters import company_field, company_param
from ._paging import CountedPageOutput, CountedReply, Page, PageInput, paging_outputs
from ._records import Record


class CallRailCompany(Record):
    id: str
    name: str = ""
    status: str = ""
    time_zone: str = ""
    has_premium_conversation_intelligence: bool = Field(
        default=False,
        validation_alias=AliasChoices(
            "has_premium_conversation_intelligence", "premium_ci_enabled"
        ),
        description="Whether call summaries and transcripts are available",
    )


class CallRailTracker(Record):
    id: str
    name: str = ""
    type: str = Field(
        default="",
        description="source: one number for one kind of marketing; session: a pool "
        "of numbers that follows each website visitor",
    )
    status: str = ""
    tracking_numbers: list[str] = Field(default_factory=list)
    destination_number: str = Field(default="", description="The phone that rings")
    campaign_name: str = ""
    company_id: str = Field(
        default="",
        validation_alias=AliasChoices("company_id", AliasPath("company", "id")),
    )
    company_name: str = Field(
        default="",
        validation_alias=AliasChoices("company_name", AliasPath("company", "name")),
    )


_TEST_COMPANY = CallRailCompany(
    id="COM8154748ae6bd4e278a7cddd38a662f4f",
    name="Patel Plumbing",
    status="active",
    time_zone="America/Chicago",
)
_TEST_TRACKER = CallRailTracker(
    id="TRK8154748ae6bd4e278a7cddd38a662f4f",
    name="Billboard",
    type="source",
    status="active",
    tracking_numbers=["+13035550191"],
    destination_number="+13035550100",
    company_id=_TEST_COMPANY.id,
    company_name=_TEST_COMPANY.name,
)


class ListInput(AccountInput, PageInput):
    name: str = SchemaField(
        default="", description="Words in the name; empty finds all of them"
    )
    status: Literal["active", "disabled", "any"] = SchemaField(
        default="active", description="Whether it is in use"
    )

    def list_params(self) -> Params:
        name = self.name.strip()
        return [
            *([("search", name)] if name else []),
            *([("status", self.status)] if self.status != "any" else []),
            ("sort", "name"),
            ("order", "asc"),
            *self.paging(),
        ]


class CallRailFindCompaniesBlock(Block):
    """https://apidocs.callrail.com/#listing-all-companies"""

    person_use = PersonUse.CANT_TELL

    class Input(ListInput):
        pass

    class Output(CountedPageOutput):
        companies: list[CallRailCompany] = SchemaField(description="Companies, by name")

    def __init__(self):
        super().__init__(
            id="ff9444d9-069e-4b72-bb87-309b68373d11",
            description=(
                "Find the companies in a CallRail account. A company is one "
                "business, location or client; its ID narrows calls and forms to it."
            ),
            categories={BlockCategory.MARKETING, BlockCategory.DATA},
            input_schema=CallRailFindCompaniesBlock.Input,
            output_schema=CallRailFindCompaniesBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "name": "Patel"},
            test_output=[
                ("companies", [_TEST_COMPANY]),
                ("total", 1),
                ("has_more", False),
            ],
            test_mock={
                "find_companies": lambda credentials, data: Page(
                    records=[_TEST_COMPANY], total=1
                )
            },
            effect=BlockEffect.READ,
            display_name="Find CallRail Companies",
        )

    @staticmethod
    async def find_companies(
        credentials: CallRailCredentials, data: Input
    ) -> Page[CallRailCompany]:
        api = CallRailAPI(credentials)
        path = f"{await account_path(api, data.account)}/companies.json"
        reply = await api.get(_CompaniesReply, path, data.list_params())
        return reply.with_records(reply.companies)

    async def run(
        self, input_data: Input, *, credentials: CallRailCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.find_companies(credentials, input_data)
        yield "companies", found.records
        async for output in paging_outputs(found):
            yield output


class CallRailFindTrackersBlock(Block):
    """https://apidocs.callrail.com/#listing-all-trackers"""

    person_use = PersonUse.CANT_TELL

    class Input(ListInput):
        company_id: str = company_field("trackers")

    class Output(CountedPageOutput):
        trackers: list[CallRailTracker] = SchemaField(description="Trackers, by name")

    def __init__(self):
        super().__init__(
            id="f0dd0638-ab6a-4713-bd3f-3ac3de8aa9f6",
            description=(
                "Find a CallRail account's trackers: the phone numbers shown in "
                "each ad, listing or website, and the phone they ring. A tracker's "
                "ID narrows calls to it."
            ),
            categories={BlockCategory.MARKETING, BlockCategory.DATA},
            input_schema=CallRailFindTrackersBlock.Input,
            output_schema=CallRailFindTrackersBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "name": "Billboard"},
            test_output=[
                ("trackers", [_TEST_TRACKER]),
                ("total", 1),
                ("has_more", False),
            ],
            test_mock={
                "find_trackers": lambda credentials, data: Page(
                    records=[_TEST_TRACKER], total=1
                )
            },
            effect=BlockEffect.READ,
            display_name="Find CallRail Trackers",
        )

    @staticmethod
    async def find_trackers(
        credentials: CallRailCredentials, data: Input
    ) -> Page[CallRailTracker]:
        params = [
            *data.list_params(),
            *company_param(data.company_id),
            ("fields", "campaign_name"),
        ]
        api = CallRailAPI(credentials)
        path = f"{await account_path(api, data.account)}/trackers.json"
        reply = await api.get(_TrackersReply, path, params)
        return reply.with_records(reply.trackers)

    async def run(
        self, input_data: Input, *, credentials: CallRailCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.find_trackers(credentials, input_data)
        yield "trackers", found.records
        async for output in paging_outputs(found):
            yield output


class _CompaniesReply(CountedReply):
    companies: list[CallRailCompany]


class _TrackersReply(CountedReply):
    trackers: list[CallRailTracker]
