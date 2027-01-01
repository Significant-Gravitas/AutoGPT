"""Find CallRail calls, and get one with its recording and transcript."""

from typing import Literal, NamedTuple

from pydantic import Field

from backend.blocks._person import PersonUse
from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaOutput,
    SchemaField,
)

from ._accounts import AccountInput, account_path
from ._api import CallRailAPI, Params, record_id
from ._calls import (
    DETAIL_FIELDS,
    TEST_CALL,
    CallRailCall,
    CallRailCallDetails,
)
from ._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT, CallRailCredentials
from ._filters import CallFilterInput
from ._paging import Page, PageInput, PageOutput, paging_outputs
from ._records import Record, Text
from ._scan import call_page, calls_from

_TEST_CALL = CallRailCall.model_validate(TEST_CALL)
_TEST_DETAILS = CallRailCallDetails.model_validate(TEST_CALL)
_TEST_RECORDING = "https://app.callrail.com/calls/CAL1/recording/redirect"


class CallRailFindCallsBlock(Block):
    """https://apidocs.callrail.com/#listing-all-calls"""

    person_use = PersonUse.CANT_TELL

    class Input(CallFilterInput, PageInput):
        answer_status: Literal["any", "answered", "missed", "voicemail"] = SchemaField(
            default="any",
            description="missed is every call nobody picked up, with the ones that "
            "left a voicemail; voicemail is only those",
            advanced=False,
        )
        source: str = SchemaField(
            default="",
            description="Only calls whose marketing source has these words in it, "
            "e.g. Google Ads. A run can then return up to twice page_size",
        )
        search: str = SchemaField(
            default="",
            description="Words CallRail looks for in the caller's name and number, "
            "the note, the source and the phone numbers",
        )
        lead_status: Literal["any", "good_lead", "not_a_lead", "not_scored"] = (
            SchemaField(
                default="any",
                description="How the caller was scored; good_lead also finds later "
                "calls from a caller already marked as one",
            )
        )
        tags: list[str] = SchemaField(
            default_factory=list, description="Only calls with any of these tags"
        )

        def params(self) -> Params:
            choices = {
                "answer_status": self.answer_status,
                "direction": self.direction,
                "lead_status": self.lead_status,
            }
            texts = {"search": self.search.strip(), "tracker_id": self.tracker()}
            return [
                *self.shared_params(),
                *(choice for choice in choices.items() if choice[1] != "any"),
                *(text for text in texts.items() if text[1]),
                *(("tags[]", tag.strip()) for tag in self.tags if tag.strip()),
            ]

    class Output(PageOutput):
        calls: list[CallRailCall] = SchemaField(
            description="Calls, newest first, with caller, source, lead status and "
            "value"
        )

    def __init__(self):
        super().__init__(
            id="dce3e82b-0999-476e-a206-2bf360f10e0d",
            description=(
                "Find the calls a business got or made in a period, by company, "
                "tracker, marketing source or whether anyone answered. Newest "
                "first, so a call that comes in between two pages can show up "
                "twice."
            ),
            categories={BlockCategory.MARKETING, BlockCategory.DATA},
            input_schema=CallRailFindCallsBlock.Input,
            output_schema=CallRailFindCallsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "period": "yesterday",
                "source": "Google",
            },
            test_output=[("calls", [_TEST_CALL]), ("has_more", False)],
            test_mock={
                "find_calls": lambda credentials, data: Page(records=[_TEST_CALL])
            },
            effect=BlockEffect.READ,
            display_name="Find CallRail Calls",
        )

    @staticmethod
    async def find_calls(
        credentials: CallRailCredentials, data: Input
    ) -> Page[CallRailCall]:
        params = data.params()
        api = CallRailAPI(credentials)
        path = f"{await account_path(api, data.account)}/calls.json"
        if source := data.source.strip().casefold():
            return await calls_from(
                source, api, path, params, data.page, data.page_size
            )
        return await call_page(api, path, params, data.page, data.page_size)

    async def run(
        self, input_data: Input, *, credentials: CallRailCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.find_calls(credentials, input_data)
        yield "calls", found.records
        async for output in paging_outputs(found):
            yield output


class CallDetails(NamedTuple):
    call: CallRailCallDetails
    transcript: str
    recording_url: str


class CallRailGetCallBlock(Block):
    """https://apidocs.callrail.com/#retrieving-a-single-call"""

    person_use = PersonUse.CANT_TELL

    class Input(AccountInput):
        call_id: str = SchemaField(
            description="The call's ID, from Find CallRail Calls"
        )
        include_transcript: bool = SchemaField(
            default=False,
            description="Also get what was said. Needs CallRail's Premium "
            "Conversation Intelligence plan",
        )
        include_recording: bool = SchemaField(
            default=False,
            description="Also get a link to the recording. Anyone with the link can "
            "listen, without signing in",
        )

    class Output(BlockSchemaOutput):
        call: CallRailCallDetails = SchemaField(
            description="The call. Its summary and sentiment need Premium "
            "Conversation Intelligence"
        )
        transcript: str = SchemaField(
            description="When asked for: what was said, or empty if the call has no "
            "transcript or the plan doesn't share it"
        )
        recording_url: str = SchemaField(
            description="When asked for: an MP3 link, or empty if the call was not "
            "recorded. Save the file if you need it later: the link can stop "
            "working, for healthcare accounts within a day"
        )

    def __init__(self):
        super().__init__(
            id="0f7076f6-f060-42f9-8dcc-19ca901c316c",
            description=(
                "Get one CallRail call: who called, what marketing brought them, "
                "how it was scored, and optionally its transcript and a link to "
                "the recording."
            ),
            categories={BlockCategory.MARKETING, BlockCategory.DATA},
            input_schema=CallRailGetCallBlock.Input,
            output_schema=CallRailGetCallBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "call_id": _TEST_DETAILS.id,
                "include_transcript": True,
                "include_recording": True,
            },
            test_output=[
                ("call", _TEST_DETAILS),
                ("transcript", "Hi, my sink is leaking."),
                ("recording_url", _TEST_RECORDING),
            ],
            test_mock={
                "get_call": lambda credentials, data: CallDetails(
                    _TEST_DETAILS, "Hi, my sink is leaking.", _TEST_RECORDING
                )
            },
            effect=BlockEffect.READ,
            display_name="Get CallRail Call",
        )

    @staticmethod
    async def get_call(credentials: CallRailCredentials, data: Input) -> CallDetails:
        call_id = record_id(data.call_id, "CAL", "call")
        api = CallRailAPI(credentials)
        path = f"{await account_path(api, data.account)}/calls/{call_id}"
        fields = [*DETAIL_FIELDS]
        if data.include_transcript:
            fields.append("transcription")
        reply = await api.get(
            _DetailsReply, f"{path}.json", [("fields", ",".join(fields))]
        )
        call = CallRailCallDetails.model_validate(reply.model_dump())
        if not (data.include_recording and call.has_recording):
            return CallDetails(call, reply.transcription, "")
        recording = await api.get(_Recording, f"{path}/recording.json")
        return CallDetails(call, reply.transcription, recording.url)

    async def run(
        self, input_data: Input, *, credentials: CallRailCredentials, **kwargs
    ) -> BlockOutput:
        details = await self.get_call(credentials, input_data)
        yield "call", details.call
        if input_data.include_transcript:
            yield "transcript", details.transcript
        if input_data.include_recording:
            yield "recording_url", details.recording_url


class _DetailsReply(CallRailCallDetails):
    transcription: Text = ""


class _Recording(Record):
    url: str = Field(min_length=1)
