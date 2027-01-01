"""Get the leads from a Page's Facebook lead ads.

https://developers.facebook.com/documentation/ads-commerce/marketing-api/guides/lead-ads/retrieving
"""

from datetime import datetime
from typing import Literal

from pydantic import Field

from backend.blocks._person import PersonUse
from backend.sdk import Block, BlockCategory, BlockEffect, BlockOutput, SchemaField
from backend.util import json

from ._api import PAGE_SIZE, ApiModel, PageClient, open_page
from ._checkpoint import Batch, Checkpoint, NewItem, next_batch, read_checkpoint
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    FacebookCredentials,
    FacebookCredentialsInput,
    NewItemsInput,
    NewItemsOutput,
    facebook_credentials_field,
    handled_ids_field,
)
from ._oauth import FacebookScope

# Reading a form takes a request of its own.
MAX_FORMS = 100
_NOT_IN_USE = ("ARCHIVED", "DELETED")

_LEAD_FIELDS = (
    "id,created_time,ad_id,campaign_id,field_data,custom_disclaimer_responses"
)
# What Meta names the answers to its own questions, unless the form names them.
_EMAIL = ("email", "work_email")
_PHONE = ("phone_number", "work_phone_number")


class FacebookLead(ApiModel):
    id: str
    created_at: datetime
    name: str = ""
    email: str = ""
    phone: str = ""
    answers: dict[str, str] = Field(
        default={}, description="Every answer, by the name of its question"
    )
    consents: dict[str, bool] = Field(
        default={},
        description="The form's optional checkboxes, such as permission to text, and "
        "whether each was ticked",
    )
    form_id: str = ""
    form_name: str = ""
    ad_id: str = Field(
        default="",
        description="Empty when the lead didn't come from an ad, or the connection "
        "can't see the ad account",
    )
    campaign_id: str = ""


class _Form(ApiModel):
    id: str
    name: str = ""
    status: str = ""


class _Answer(ApiModel):
    name: str
    values: list[str] | None = None

    @property
    def text(self) -> str:
        return ", ".join(self.values or [])


class _Checkbox(ApiModel):
    checkbox_key: str
    # Meta sends "1", or an empty text.
    is_checked: bool | Literal[""] = False


class _LeadRow(ApiModel):
    id: str
    created_time: datetime
    ad_id: str | None = None
    campaign_id: str | None = None
    field_data: list[_Answer] | None = None
    custom_disclaimer_responses: list[_Checkbox] | None = None

    def lead(self, form: _Form) -> FacebookLead:
        answers = {answer.name: answer.text for answer in self.field_data or []}
        first_and_last = (answers.get(part, "") for part in ("first_name", "last_name"))
        return FacebookLead(
            id=self.id,
            created_at=self.created_time,
            name=answers.get("full_name") or " ".join(filter(None, first_and_last)),
            email=_first(answers, _EMAIL),
            phone=_first(answers, _PHONE),
            answers=answers,
            consents={
                box.checkbox_key: bool(box.is_checked)
                for box in self.custom_disclaimer_responses or []
            },
            form_id=form.id,
            form_name=form.name,
            ad_id=self.ad_id or "",
            campaign_id=self.campaign_id or "",
        )


def _first(answers: dict[str, str], names: tuple[str, ...]) -> str:
    return next((answers[name] for name in names if answers.get(name)), "")


_TEST_LEAD = _LeadRow.model_validate(
    {
        "id": "4400000000000001",
        "created_time": "2026-12-20T10:05:00+0000",
        "ad_id": "120200000000000001",
        "campaign_id": "120100000000000001",
        "field_data": [
            {"name": "full_name", "values": ["Jordan Example"]},
            {"name": "phone_number", "values": ["+15550100"]},
            {"name": "what_do_you_need?", "values": ["A wedding bouquet"]},
        ],
    }
).lead(_Form(id="501000000000001", name="Free quote"))


class FacebookGetNewLeadsBlock(Block):
    """The leads that came in since the last check."""

    person_use = PersonUse.CANT_TELL

    class Input(NewItemsInput):
        credentials: FacebookCredentialsInput = facebook_credentials_field(
            FacebookScope.LEADS,
            FacebookScope.MANAGE_ADS,
            FacebookScope.MANAGE_PAGE_ADS,
        )
        form: str = SchemaField(
            description="Name or ID of one lead form. Empty covers all of the Page's",
            default="",
            advanced=False,
        )
        handled_ids: list[str] = handled_ids_field("lead_id")

    class Output(NewItemsOutput):
        leads: list[FacebookLead] = SchemaField(description="New leads, oldest first")
        lead: FacebookLead = SchemaField(description="Each new lead in turn")
        lead_id: str = SchemaField(description="The ID of each one in turn")

    def __init__(self):
        super().__init__(
            id="2f2c54e4-6da0-4eff-88b6-dfb516dbeb3e",
            description=(
                "Get the people who filled in a form on your Facebook lead ads since "
                "the last check: name, phone, email, every answer, and which form "
                "and ad they came from. Run it every few minutes to call, text or "
                "email new leads quickly. Only contact them about what they asked "
                "for."
            ),
            categories={BlockCategory.MARKETING, BlockCategory.CRM},
            input_schema=FacebookGetNewLeadsBlock.Input,
            output_schema=FacebookGetNewLeadsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "form": "Free quote"},
            test_output=[
                ("leads", [_TEST_LEAD]),
                ("lead", _TEST_LEAD),
                ("lead_id", _TEST_LEAD.id),
                ("checkpoint", "checkpoint-1"),
                ("has_more", False),
            ],
            test_mock={
                "get_leads": lambda credentials, data: Batch(
                    records=[_TEST_LEAD], checkpoint="checkpoint-1", has_more=False
                )
            },
            effect=BlockEffect.READ,
            display_name="Get New Facebook Leads",
        )

    @staticmethod
    async def get_leads(
        credentials: FacebookCredentials, data: Input
    ) -> Batch[FacebookLead]:
        page = await open_page(credentials, data.page)
        forms = await _forms(page, data.form)
        only = forms[0].id if data.form.strip() else "all"
        checkpoint = read_checkpoint(
            data.checkpoint, f"leads:{page.id}:{only}", data.first_check_hours
        )
        found = [
            item for form in forms for item in await _new_leads(page, form, checkpoint)
        ]
        return next_batch(checkpoint, found, data.handled_ids, data.limit)

    async def run(
        self, input_data: Input, *, credentials: FacebookCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.get_leads(credentials, input_data)
        yield "leads", found.records
        for lead in found.records:
            yield "lead", lead
            yield "lead_id", lead.id
        yield "checkpoint", found.checkpoint
        yield "has_more", found.has_more


async def _forms(page: PageClient, wanted: str) -> list[_Form]:
    params = {"fields": "id,name,status", "limit": str(PAGE_SIZE)}
    forms = [
        form
        async for listing in page.pages(_Form, f"{page.id}/leadgen_forms", params)
        for form in listing.data
    ]
    name = wanted.strip().casefold()
    if name:
        matches = [form for form in forms if name in (form.id, form.name.casefold())]
        if len(matches) == 1:
            return matches
        many = "more than one lead form" if matches else "no lead form"
        raise ValueError(
            f"{page.name} has {many} called {wanted.strip()}. Use the form's ID, "
            "which is in Meta's forms library."
        )
    # A form can get a lead just before somebody archives it, so archived ones are only
    # left out when there is no room for them.
    forms.sort(key=lambda form: form.status in _NOT_IN_USE)
    if len(forms) > MAX_FORMS and forms[MAX_FORMS].status not in _NOT_IN_USE:
        raise ValueError(
            f"{page.name} has more than {MAX_FORMS} lead forms in use, which is more "
            "than one check can read. Put the name or ID of one in `form`, or archive "
            "the ones you no longer need."
        )
    return forms[:MAX_FORMS]


async def _new_leads(
    page: PageClient, form: _Form, checkpoint: Checkpoint
) -> list[NewItem[FacebookLead]]:
    since = {
        "field": "time_created",
        "operator": "GREATER_THAN_OR_EQUAL",
        "value": checkpoint.since,
    }
    params = {
        "fields": _LEAD_FIELDS,
        "filtering": json.dumps([since]),
        "limit": str(PAGE_SIZE),
    }
    items: dict[str, NewItem[FacebookLead]] = {}
    async for listing in page.pages(_LeadRow, f"{form.id}/leads", params):
        for row in listing.data:
            at = int(row.created_time.timestamp())
            if checkpoint.is_new(row.id, at):
                items[row.id] = NewItem(
                    id=row.id, at=at, record=row.lead(form), covers={row.id: at}
                )
    return [*items.values()]
