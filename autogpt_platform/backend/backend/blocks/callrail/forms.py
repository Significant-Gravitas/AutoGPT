"""Find what people sent through a website's forms."""

from typing import Any, Literal

from pydantic import AliasChoices, Field

from backend.blocks._person import PersonUse
from backend.sdk import Block, BlockCategory, BlockEffect, BlockOutput, SchemaField

from ._accounts import account_path
from ._api import CallRailAPI, Params
from ._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT, CallRailCredentials
from ._filters import company_field, company_param
from ._paging import CountedPageOutput, CountedReply, Page, PageInput, paging_outputs
from ._periods import PeriodInput
from ._records import LEAD_FIELDS, Lead

_FIELDS = [*LEAD_FIELDS, "form_name"]


class CallRailForm(Lead):
    submitted_at: str = Field(default="", description="When it was sent, in UTC")
    form_name: str = ""
    form_url: str = ""
    answers: dict[str, Any] = Field(
        default_factory=dict, validation_alias=AliasChoices("answers", "form_data")
    )
    customer_email: str = ""
    first_form: bool | None = Field(
        default=None, description="Whether it is this person's first form"
    )


_TEST_FORM = CallRailForm.model_validate(
    {
        "id": "FOR8154748ae6bd4e278a7cddd38a662f4f",
        "submitted_at": "2026-11-02T17:46:28.000Z",
        "form_url": "https://example.com/quote",
        "form_data": {"name": "Sam Patel", "message": "Water heater quote"},
        "customer_name": "Sam Patel",
        "customer_email": "sam@example.com",
        "source": "Google Ads",
        "first_form": True,
    }
)


class CallRailFindFormSubmissionsBlock(Block):
    """https://apidocs.callrail.com/#listing-all-form-submissions"""

    person_use = PersonUse.CANT_TELL

    class Input(PeriodInput, PageInput):
        company_id: str = company_field("forms")
        lead_status: Literal["any", "good_lead", "not_a_lead", "not_scored"] = (
            SchemaField(default="any", description="How the lead was scored")
        )
        tags: list[str] = SchemaField(
            default_factory=list, description="Only forms with any of these tags"
        )

        def params(self) -> Params:
            scored = self.lead_status != "any"
            return [
                *self.period_params(),
                *company_param(self.company_id),
                *([("lead_status", self.lead_status)] if scored else []),
                *(("tags[]", tag.strip()) for tag in self.tags if tag.strip()),
                ("fields", ",".join(_FIELDS)),
                ("sort", "submitted_at"),
                ("order", "desc"),
                *self.paging(),
            ]

    class Output(CountedPageOutput):
        forms: list[CallRailForm] = SchemaField(
            description="Forms, newest first, with the answers and what brought the "
            "person to the website"
        )

    def __init__(self):
        super().__init__(
            id="6d85cb22-070b-42ad-ac8f-0776ef593c04",
            description=(
                "Find the website forms people sent in a period, with their "
                "answers, marketing source, lead status and value. Needs form "
                "tracking in CallRail."
            ),
            categories={BlockCategory.MARKETING, BlockCategory.DATA},
            input_schema=CallRailFindFormSubmissionsBlock.Input,
            output_schema=CallRailFindFormSubmissionsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "period": "yesterday"},
            test_output=[("forms", [_TEST_FORM]), ("total", 1), ("has_more", False)],
            test_mock={
                "find_forms": lambda credentials, data: Page(
                    records=[_TEST_FORM], total=1
                )
            },
            effect=BlockEffect.READ,
            display_name="Find CallRail Form Submissions",
        )

    @staticmethod
    async def find_forms(
        credentials: CallRailCredentials, data: Input
    ) -> Page[CallRailForm]:
        params = data.params()
        api = CallRailAPI(credentials)
        account = await account_path(api, data.account)
        reply = await api.get(_FormsReply, f"{account}/form_submissions.json", params)
        return reply.with_records(reply.form_submissions)

    async def run(
        self, input_data: Input, *, credentials: CallRailCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.find_forms(credentials, input_data)
        yield "forms", found.records
        async for output in paging_outputs(found):
            yield output


class _FormsReply(CountedReply):
    form_submissions: list[CallRailForm]
