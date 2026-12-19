"""Blocks that start and read Famulor phone calls."""

from typing import Any, Optional

from backend.blocks._platform_credentials import refuse_platform_credentials
from backend.sdk import (
    APIKeyCredentials,
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    CredentialsMetaInput,
    SchemaField,
)

from ._api import FamulorClient
from ._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT, famulor
from ._testdata import (
    TEST_ASSISTANT_ID,
    TEST_CALL,
    TEST_CALL_ID,
    TEST_CALL_STARTED,
    TEST_TRANSCRIPT,
)
from ._types import CallDirection, CallStatus, FamulorCall, FamulorCallStarted


def _credentials_field():
    return famulor.credentials_field(description="Famulor workspace API key (fam_...).")


class FamulorMakeCallBlock(Block):
    """Have a Famulor assistant phone someone."""

    # The call is placed and billed in the Famulor workspace behind the key,
    # so it must be the user's own key, never a shared platform key.
    refuses_platform_credentials = True

    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = _credentials_field()
        assistant_id: str = SchemaField(
            description=(
                "ID of the assistant that makes the call. The assistant must be "
                "active. Get it from List Assistants."
            ),
            placeholder=TEST_ASSISTANT_ID,
        )
        to_number: str = SchemaField(
            description="Number to call, in E.164 format, e.g. +4930123456.",
            placeholder="+4930123456",
        )
        variables: dict[str, Any] = SchemaField(
            description=(
                "Values the assistant can use in this call, e.g. "
                '{"customer_name": "Anna", "appointment": "Friday 10:00"}. '
                "Strings, numbers and booleans only. "
                "Strings can be up to 2,000 characters long."
            ),
            default_factory=dict,
        )
        phone_number_id: str = SchemaField(
            description=(
                "ID of one of your Famulor phone numbers to call from. Leave "
                "empty to use the assistant's default number."
            ),
            default="",
            advanced=True,
        )
        wait_for_capacity: bool = SchemaField(
            description=(
                "Queue the call for up to 15 minutes if all lines are busy, "
                "instead of failing. Uses the assistant's assigned number, so "
                "leave Phone number ID empty."
            ),
            default=False,
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        call_id: str = SchemaField(
            description="ID of the new call; empty when the call was queued"
        )
        status: str = SchemaField(description="Initial call status")
        queued: bool = SchemaField(
            description="True when the call waits for free capacity"
        )
        scheduled_callback_id: str = SchemaField(
            description="ID of the scheduled callback, when the call waits for free capacity"
        )
        error: str = SchemaField(description="Error message if the call failed")

    def __init__(self):
        super().__init__(
            id="ac0cd9d6-d433-41cb-913d-cdf4a71dcda6",
            description=(
                "Starts an outbound phone call in which a Famulor AI voice "
                "assistant talks to the person at the given number"
            ),
            categories={BlockCategory.COMMUNICATION},
            input_schema=FamulorMakeCallBlock.Input,
            output_schema=FamulorMakeCallBlock.Output,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "assistant_id": TEST_ASSISTANT_ID,
                "to_number": "+4930654321",
                "variables": {"customer_name": "Anna"},
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("call_id", TEST_CALL_ID),
                ("status", "queued"),
                ("queued", False),
                ("scheduled_callback_id", ""),
            ],
            test_mock={"create_call": lambda *args, **kwargs: TEST_CALL_STARTED},
            is_irreversible_action=True,
            effect=BlockEffect.EXTERNAL,
        )

    @staticmethod
    async def create_call(
        credentials: APIKeyCredentials, input_data: Input
    ) -> FamulorCallStarted:
        return await FamulorClient(credentials).create_call(
            assistant_id=input_data.assistant_id,
            to_number=input_data.to_number,
            phone_number_id=input_data.phone_number_id,
            variables=input_data.variables,
            wait_for_capacity=input_data.wait_for_capacity,
        )

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        refuse_platform_credentials(self, credentials)
        started = await self.create_call(credentials, input_data)
        yield "call_id", started.call_id
        yield "status", started.status
        yield "queued", started.queued
        yield "scheduled_callback_id", started.scheduled_callback_id


class FamulorGetCallBlock(Block):
    """Read one call: status, summary, analysis and transcript."""

    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = _credentials_field()
        call_id: str = SchemaField(
            description="ID of the call, e.g. from Make Call or List Calls.",
            placeholder=TEST_CALL_ID,
        )

    class Output(BlockSchemaOutput):
        call: FamulorCall = SchemaField(description="The call")
        status: str = SchemaField(
            description="Call status, e.g. in_progress, completed, failed"
        )
        summary: str = SchemaField(
            description="AI summary written after the call; empty until it ends"
        )
        transcript: str = SchemaField(
            description="Transcript as 'speaker: text' lines; empty until available"
        )
        duration_sec: int = SchemaField(description="Call length in seconds")
        error: str = SchemaField(description="Error message if the request failed")

    def __init__(self):
        super().__init__(
            id="e30663a9-211f-4494-8be9-e34c275ca370",
            description=(
                "Gets a Famulor call with its status, AI summary and transcript"
            ),
            categories={BlockCategory.COMMUNICATION},
            input_schema=FamulorGetCallBlock.Input,
            output_schema=FamulorGetCallBlock.Output,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "call_id": TEST_CALL_ID},
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("call", TEST_CALL),
                ("status", "completed"),
                ("summary", TEST_CALL.summary),
                ("transcript", TEST_TRANSCRIPT),
                ("duration_sec", 125),
            ],
            test_mock={
                "get_call": lambda *args, **kwargs: (TEST_CALL, TEST_TRANSCRIPT)
            },
            effect=BlockEffect.READ,
        )

    @staticmethod
    async def get_call(
        credentials: APIKeyCredentials, call_id: str
    ) -> tuple[FamulorCall, str]:
        return await FamulorClient(credentials).get_call(call_id)

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        call, transcript = await self.get_call(credentials, input_data.call_id)
        yield "call", call
        yield "status", call.status or ""
        yield "summary", call.summary or ""
        yield "transcript", transcript
        yield "duration_sec", call.duration_sec or 0


class FamulorListCallsBlock(Block):
    """List calls in the workspace, newest first, with optional filters."""

    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = _credentials_field()
        assistant_id: str = SchemaField(
            description="Only calls handled by this assistant. Empty for all.",
            default="",
        )
        status: Optional[CallStatus] = SchemaField(
            description="Only calls with this status.",
            default=None,
        )
        direction: Optional[CallDirection] = SchemaField(
            description="Only inbound, outbound or web calls.",
            default=None,
            advanced=True,
        )
        created_from: str = SchemaField(
            description="Only calls created at or after this ISO 8601 time.",
            default="",
            advanced=True,
        )
        created_to: str = SchemaField(
            description="Only calls created at or before this ISO 8601 time.",
            default="",
            advanced=True,
        )
        query: str = SchemaField(
            description="Free-text search over the call transcript and summary.",
            default="",
            advanced=True,
        )
        limit: int = SchemaField(
            description="Maximum number of calls to return (1-200).",
            default=50,
            ge=1,
            le=200,
            advanced=True,
        )
        offset: int = SchemaField(
            description="Number of calls to skip, for paging.",
            default=0,
            ge=0,
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        calls: list[FamulorCall] = SchemaField(description="Calls on this page")
        call: FamulorCall = SchemaField(description="Each call, one at a time")
        total: int = SchemaField(description="Total number of matching calls")
        error: str = SchemaField(description="Error message if the request failed")

    def __init__(self):
        super().__init__(
            id="23ec8038-e488-46a5-b47b-f941b9b402b8",
            description=(
                "Lists Famulor calls, newest first, filtered by assistant, "
                "status, direction or time"
            ),
            categories={BlockCategory.COMMUNICATION},
            input_schema=FamulorListCallsBlock.Input,
            output_schema=FamulorListCallsBlock.Output,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "status": CallStatus.COMPLETED.value,
            },
            test_credentials=TEST_CREDENTIALS,
            test_output=[
                ("calls", [TEST_CALL]),
                ("call", TEST_CALL),
                ("total", 1),
            ],
            test_mock={"list_calls": lambda *args, **kwargs: ([TEST_CALL], 1)},
            effect=BlockEffect.READ,
        )

    @staticmethod
    async def list_calls(
        credentials: APIKeyCredentials, input_data: Input
    ) -> tuple[list[FamulorCall], int]:
        return await FamulorClient(credentials).list_calls(
            assistant_id=input_data.assistant_id,
            status=input_data.status,
            direction=input_data.direction,
            created_from=input_data.created_from,
            created_to=input_data.created_to,
            query=input_data.query,
            limit=input_data.limit,
            offset=input_data.offset,
        )

    async def run(
        self, input_data: Input, *, credentials: APIKeyCredentials, **kwargs
    ) -> BlockOutput:
        calls, total = await self.list_calls(credentials, input_data)
        yield "calls", calls
        for call in calls:
            yield "call", call
        yield "total", total
