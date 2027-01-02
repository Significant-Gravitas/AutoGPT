"""Send a new Outlook message, or save one as a draft."""

from typing import Any

from pydantic import field_validator

from backend.blocks._base import Block, BlockCategory, BlockEffect, BlockOutput
from backend.data.execution import ExecutionContext
from backend.data.model import SchemaField

from ._api import GraphAPI
from ._auth import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT, MicrosoftCredentials
from ._compose import (
    LoadedFile,
    attach_files,
    body_field,
    check_addresses,
    discarded_on_failure,
    load_files,
    recipients,
    send_draft,
    start_draft,
)
from ._fields import (
    DELIVERY_NOTE,
    TEST_DRAFT,
    DraftOutput,
    NewMessageInput,
    SavedDraft,
    SentOutput,
    not_blank,
)
from ._messages import written_body


class OutlookSendEmailBlock(Block):
    """Send an email."""

    class Input(NewMessageInput):
        body: str = SchemaField(description="Message, as plain text or HTML")

        _body_not_blank = field_validator("body")(not_blank)

    class Output(SentOutput):
        pass

    def __init__(self):
        super().__init__(
            id="176bcd50-0206-4f6d-93c2-031c1487230c",
            description=(
                "Send an email from your Outlook account, with files if you like. "
                f"{DELIVERY_NOTE}"
            ),
            categories={BlockCategory.COMMUNICATION},
            input_schema=OutlookSendEmailBlock.Input,
            output_schema=OutlookSendEmailBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "to": ["sam@example.com"],
                "subject": "Quote for the garden wall",
                "body": "Tuesday at 10 works for us.",
            },
            test_output=[
                ("message_id", TEST_DRAFT.id),
                ("conversation_id", TEST_DRAFT.conversation_id),
                ("status", "accepted"),
            ],
            test_mock={"send_email": lambda credentials, message, files: TEST_DRAFT},
            effect=BlockEffect.EXTERNAL,
            display_name="Send Outlook Email",
        )

    @staticmethod
    async def send_email(
        credentials: MicrosoftCredentials,
        message: dict[str, Any],
        files: list[LoadedFile],
    ) -> SavedDraft:
        api = GraphAPI(credentials, "mail")
        draft = await start_draft(api, "me/messages", message)
        async with discarded_on_failure(api, draft):
            await attach_files(api, draft, files)
        await send_draft(api, draft)
        return SavedDraft.of(draft, [])

    async def run(
        self,
        input_data: Input,
        *,
        credentials: MicrosoftCredentials,
        execution_context: ExecutionContext,
        **kwargs,
    ) -> BlockOutput:
        message = _new_message(input_data, input_data.body)
        files = await load_files(input_data.attachments, execution_context)
        sent = await self.send_email(credentials, message, files)
        yield "message_id", sent.id
        yield "conversation_id", sent.conversation_id
        yield "status", "accepted"


class OutlookCreateDraftBlock(Block):
    """Save an email as a draft."""

    class Input(NewMessageInput):
        body: str = SchemaField(
            default="",
            description="Message, as plain text or HTML",
            advanced=False,
        )

    class Output(DraftOutput):
        pass

    def __init__(self):
        super().__init__(
            id="bf58d9f7-e8ce-421b-9aeb-d4a7203b3321",
            description=(
                "Save an email in your Outlook Drafts folder, with files if you "
                "like, for you to check and send yourself. Nothing is sent."
            ),
            categories={BlockCategory.COMMUNICATION},
            input_schema=OutlookCreateDraftBlock.Input,
            output_schema=OutlookCreateDraftBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "to": ["sam@example.com"],
                "subject": "Quote for the garden wall",
                "body": "Tuesday at 10 works for us.",
            },
            test_output=[
                ("draft_id", TEST_DRAFT.id),
                ("conversation_id", TEST_DRAFT.conversation_id),
                ("draft_link", TEST_DRAFT.link),
            ],
            test_mock={"create_draft": lambda credentials, message, files: TEST_DRAFT},
            effect=BlockEffect.EXTERNAL_JUDGED,
            display_name="Create Outlook Draft",
        )

    @staticmethod
    async def create_draft(
        credentials: MicrosoftCredentials,
        message: dict[str, Any],
        files: list[LoadedFile],
    ) -> SavedDraft:
        api = GraphAPI(credentials, "mail")
        draft = await start_draft(api, "me/messages", message)
        async with discarded_on_failure(api, draft):
            await attach_files(api, draft, files)
        return SavedDraft.of(draft, [])

    async def run(
        self,
        input_data: Input,
        *,
        credentials: MicrosoftCredentials,
        execution_context: ExecutionContext,
        **kwargs,
    ) -> BlockOutput:
        message = _new_message(input_data, input_data.body)
        files = await load_files(input_data.attachments, execution_context)
        draft = await self.create_draft(credentials, message, files)
        yield "draft_id", draft.id
        yield "conversation_id", draft.conversation_id
        yield "draft_link", draft.link


def _new_message(data: NewMessageInput, body: str) -> dict[str, Any]:
    check_addresses(to=data.to, cc=data.cc, bcc=data.bcc)
    return {
        "subject": data.subject,
        "body": body_field(written_body(body, data.content_type)),
        "toRecipients": recipients(data.to),
        "ccRecipients": recipients(data.cc),
        "bccRecipients": recipients(data.bcc),
    }
