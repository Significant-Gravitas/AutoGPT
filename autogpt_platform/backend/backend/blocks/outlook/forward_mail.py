"""Forward an Outlook message."""

from typing import Any
from zoneinfo import ZoneInfo

from pydantic import field_validator

from backend.blocks._base import Block, BlockCategory, BlockEffect, BlockOutput
from backend.data.execution import ExecutionContext
from backend.data.model import SchemaField

from ._api import GraphAPI, item_path
from ._auth import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT, MicrosoftCredentials
from ._compose import (
    MAX_SUBJECT_LENGTH,
    LoadedFile,
    attach_files,
    body_field,
    change_draft,
    check_addresses,
    discarded_on_failure,
    load_files,
    recipients,
    remove_file,
    send_draft,
    start_draft,
)
from ._errors import OutlookError
from ._fields import (
    DELIVERY_NOTE,
    TEST_DRAFT,
    SavedDraft,
    SentOutput,
    WrittenMessageInput,
    not_blank,
)
from ._messages import GraphMessage, above_original, list_files, written_body
from ._times import chosen_zone, quoted_times


class OutlookForwardBlock(Block):
    """Forward an email."""

    class Input(WrittenMessageInput):
        message_id: str = SchemaField(
            description="ID of the message to forward, from Find Outlook Emails",
            min_length=1,
        )
        to: list[str] = SchemaField(
            description="Email addresses to forward it to", min_length=1
        )
        body: str = SchemaField(
            default="",
            description="A note to put above the forwarded message, as plain text or HTML",
            advanced=False,
        )
        subject: str = SchemaField(
            default="",
            description="Replaces the usual 'Fw:' subject",
            max_length=MAX_SUBJECT_LENGTH,
            advanced=True,
        )
        include_original_files: bool = SchemaField(
            default=True,
            description="Pass on the files attached to the original message",
        )

        _message_id_not_blank = field_validator("message_id")(not_blank)

    class Output(SentOutput):
        pass

    def __init__(self):
        super().__init__(
            id="1462ccac-df8c-4efb-878e-8b44b01c793a",
            description=(
                "Forward an Outlook email to other people, with its files and a "
                f"note of your own. {DELIVERY_NOTE}"
            ),
            categories={BlockCategory.COMMUNICATION},
            input_schema=OutlookForwardBlock.Input,
            output_schema=OutlookForwardBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "message_id": "AAkALgAAAAAAHYQDEapmEc2byACqAC-EWg0A",
                "to": ["crew@example.com"],
                "body": "Can you take this one?",
            },
            test_output=[
                ("message_id", TEST_DRAFT.id),
                ("conversation_id", TEST_DRAFT.conversation_id),
                ("status", "accepted"),
            ],
            test_mock={
                "forward_email": lambda credentials, forward, files, zone: TEST_DRAFT
            },
            effect=BlockEffect.EXTERNAL,
            display_name="Forward Outlook Email",
        )

    @staticmethod
    async def forward_email(
        credentials: MicrosoftCredentials,
        forward: "OutlookForwardBlock.Input",
        files: list[LoadedFile],
        zone: ZoneInfo,
    ) -> SavedDraft:
        api = GraphAPI(credentials, "mail")
        message = item_path("me/messages", forward.message_id)
        draft = await start_draft(
            api,
            f"{message}/createForward",
            {"toRecipients": recipients(forward.to)},
            prefer=quoted_times(zone),
        )
        async with discarded_on_failure(api, draft):
            if changes := _forward_changes(forward, draft):
                draft = await change_draft(api, draft, changes)
            if not forward.include_original_files:
                originals, complete = await list_files(api, draft.id)
                if not complete:
                    raise OutlookError(
                        "The original message has too many attached files to leave "
                        "them all out. Nothing was sent.",
                        400,
                    )
                for file in originals:
                    await remove_file(api, draft, file.id)
            await attach_files(api, draft, files)
        await send_draft(api, draft)
        return SavedDraft.of(draft, forward.to)

    async def run(
        self,
        input_data: Input,
        *,
        credentials: MicrosoftCredentials,
        execution_context: ExecutionContext,
        **kwargs,
    ) -> BlockOutput:
        check_addresses(to=input_data.to, cc=input_data.cc, bcc=input_data.bcc)
        files = await load_files(input_data.attachments, execution_context)
        zone = chosen_zone("", execution_context.user_timezone)
        sent = await self.forward_email(credentials, input_data, files, zone)
        yield "message_id", sent.id
        yield "conversation_id", sent.conversation_id
        yield "status", "accepted"


def _forward_changes(
    forward: OutlookForwardBlock.Input, draft: GraphMessage
) -> dict[str, Any]:
    changes: dict[str, Any] = {}
    if forward.body.strip():
        written = written_body(forward.body, forward.content_type)
        changes["body"] = body_field(above_original(written, draft.body))
    if forward.cc:
        changes["ccRecipients"] = recipients(forward.cc)
    if forward.bcc:
        changes["bccRecipients"] = recipients(forward.bcc)
    if forward.subject.strip():
        changes["subject"] = forward.subject
    return changes
