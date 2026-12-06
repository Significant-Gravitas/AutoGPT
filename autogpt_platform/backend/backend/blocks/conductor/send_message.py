import time
from typing import Any

from backend.data.execution import ExecutionContext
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
from backend.util.exceptions import BlockExecutionError, BlockInputError

from ._api import (
    DEFAULT_WAIT_SECONDS,
    MAX_WAIT_SECONDS,
    NEXT_AFTER_CONTINUATION,
    POLL_INTERVAL_DESCRIPTION,
    TIMEOUT_DESCRIPTION,
    WAIT_GUIDANCE,
    ConductorClient,
    poll_interval_for,
    wait_seconds_for,
)
from ._config import conductor
from ._mocks import WAIT_MOCK_REPLY
from ._transcript import find_prompt_row, prompt_cursor, wait_for_reply

CREDENTIALS_DESCRIPTION = "Conductor API key from app.conductor.build/users/api-keys"


class ConductorSendMessageBlock(Block):
    execution_timeout_seconds: int | None = MAX_WAIT_SECONDS + 300
    direct_run_timeout_seconds = MAX_WAIT_SECONDS + 300

    class Input(BlockSchemaInput):
        credentials: CredentialsMetaInput = conductor.credentials_field(
            description=CREDENTIALS_DESCRIPTION
        )
        session_id: str = SchemaField(description="Session to send the prompt to")
        message: str = SchemaField(description="Prompt for the agent")
        wait_for_reply: bool = SchemaField(
            description="Wait until the agent is idle and return its reply. "
            + WAIT_GUIDANCE,
            default=True,
            advanced=False,
        )
        timeout_seconds: int = SchemaField(
            description=TIMEOUT_DESCRIPTION,
            default=DEFAULT_WAIT_SECONDS,
            ge=1,
            le=MAX_WAIT_SECONDS,
        )
        poll_interval_seconds: int = SchemaField(
            description=POLL_INTERVAL_DESCRIPTION,
            default=0,
            ge=0,
            le=300,
        )
        include_messages: bool = SchemaField(
            description="Also return the raw transcript rows of the turn in "
            "messages. Off by default: a long turn is hundreds of kilobytes, "
            "while reply, session_status and next_after cover the usual needs",
            default=False,
        )

    class Output(BlockSchemaOutput):
        message_id: str = SchemaField(description="ID of the sent prompt")
        state: str = SchemaField(description="queued or sent")
        deep_link: str = SchemaField(description="Link that opens the message")
        next_after: str = SchemaField(
            description="Transcript row ID of the prompt's row; pass it as "
            "`after` to Get Session to read the agent's turn. Falls back to "
            "message_id while the prompt has no row yet, which Get Session "
            "also accepts." + NEXT_AFTER_CONTINUATION
        )
        session_status: str = SchemaField(
            description="idle, working or error once waiting finished"
        )
        reply: str = SchemaField(description="Text the agent produced in response")
        message_count: int = SchemaField(
            description="Number of transcript rows of the turn that were kept"
        )
        messages: list[dict] = SchemaField(
            description="Raw transcript rows of the turn, oldest first; only "
            "emitted when include_messages is on"
        )
        timed_out: bool = SchemaField(
            description="True when the wait ended before the agent went idle"
        )
        truncated: bool = SchemaField(
            description="True when the turn produced more rows than are kept; "
            "the newest ones were kept and reply may be incomplete"
        )
        error_message: str = SchemaField(description="Session error, if any")

    def __init__(self):
        super().__init__(
            id="4f22dbe5-2855-498a-ab82-6857441ea4b1",
            description="Send a prompt to a Conductor agent session and, by "
            "default, wait for the agent to finish and return its reply. "
            + WAIT_GUIDANCE,
            categories={BlockCategory.DEVELOPER_TOOLS},
            effect=BlockEffect.EXTERNAL,
            input_schema=self.Input,
            output_schema=self.Output,
            test_input=[
                {
                    "credentials": conductor.get_test_credentials().model_dump(),
                    "session_id": "sess_1",
                    "message": "Run the tests",
                },
                {
                    "credentials": conductor.get_test_credentials().model_dump(),
                    "session_id": "sess_1",
                    "message": "Run the tests",
                    "include_messages": True,
                },
            ],
            test_credentials=conductor.get_test_credentials(),
            test_output=[
                ("message_id", "msg_1"),
                ("state", "queued"),
                ("deep_link", "conductor://m/1"),
                ("next_after", "row_1"),
                ("session_status", "idle"),
                ("reply", "All tests pass now."),
                ("message_count", 1),
                ("timed_out", False),
                ("truncated", False),
                ("error_message", ""),
                ("message_id", "msg_1"),
                ("state", "queued"),
                ("deep_link", "conductor://m/1"),
                ("next_after", "row_1"),
                ("session_status", "idle"),
                ("reply", "All tests pass now."),
                ("message_count", 1),
                ("messages", lambda m: len(m) == 1),
                ("timed_out", False),
                ("truncated", False),
                ("error_message", ""),
            ],
            test_mock={
                "_send": lambda *args, **kwargs: {
                    "messageId": "msg_1",
                    "state": "queued",
                    "deepLink": "conductor://m/1",
                },
                "_wait": lambda *args, **kwargs: WAIT_MOCK_REPLY,
                "_prompt_row": lambda *args, **kwargs: "row_1",
            },
        )

    async def _send(
        self, credentials: APIKeyCredentials, session_id: str, message: str
    ) -> dict[str, Any]:
        return await ConductorClient(credentials).send_message(session_id, message)

    async def _prompt_row(
        self, credentials: APIKeyCredentials, session_id: str, message_id: str
    ) -> str:
        return await find_prompt_row(
            ConductorClient(credentials), session_id, message_id, search_history=False
        )

    async def _wait(
        self,
        credentials: APIKeyCredentials,
        session_id: str,
        after_message_id: str,
        timeout_seconds: int,
        poll_interval_seconds: int,
    ) -> dict[str, Any]:
        return await wait_for_reply(
            ConductorClient(credentials),
            session_id,
            after_message_id,
            timeout_seconds,
            poll_interval_seconds,
        )

    async def run(
        self,
        input_data: Input,
        *,
        credentials: APIKeyCredentials,
        execution_context: ExecutionContext | None = None,
        **kwargs,
    ) -> BlockOutput:
        started = time.monotonic()
        if not input_data.message.strip():
            raise BlockInputError(
                message="message must not be empty",
                block_name=self.name,
                block_id=self.id,
            )

        try:
            sent = await self._send(
                credentials, input_data.session_id, input_data.message
            )
        except Exception as e:
            raise BlockExecutionError(
                message=f"Send message failed: {e}",
                block_name=self.name,
                block_id=self.id,
            ) from e

        message_id = str(sent.get("messageId") or "")
        if not message_id:
            raise BlockExecutionError(
                message="Conductor returned no messageId for the sent prompt",
                block_name=self.name,
                block_id=self.id,
            )
        yield "message_id", message_id
        yield "state", str(sent.get("state") or "")
        yield "deep_link", str(sent.get("deepLink") or "")

        if not input_data.wait_for_reply:
            yield "next_after", await prompt_cursor(
                self._prompt_row(credentials, input_data.session_id, message_id),
                message_id,
            )
            return
        timeout_seconds = wait_seconds_for(
            input_data.timeout_seconds, execution_context, started
        )
        try:
            waited = await self._wait(
                credentials,
                input_data.session_id,
                message_id,
                timeout_seconds,
                poll_interval_for(timeout_seconds, input_data.poll_interval_seconds),
            )
        except Exception as e:
            raise BlockExecutionError(
                message=f"Waiting for the agent failed: {e}",
                block_name=self.name,
                block_id=self.id,
            ) from e
        yield "next_after", str(waited.get("prompt_row_id") or message_id)
        messages = list(waited.get("messages") or [])
        yield "session_status", waited["session_status"]
        yield "reply", waited["reply"]
        yield "message_count", len(messages)
        if input_data.include_messages:
            yield "messages", messages
        yield "timed_out", waited["timed_out"]
        yield "truncated", bool(waited.get("truncated", False))
        yield "error_message", waited["error_message"]
