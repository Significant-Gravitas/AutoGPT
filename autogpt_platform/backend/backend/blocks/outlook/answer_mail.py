"""Reply to an Outlook message, or draft a reply."""

from typing import Any
from zoneinfo import ZoneInfo

from backend.blocks._base import Block, BlockCategory, BlockEffect, BlockOutput
from backend.data.execution import ExecutionContext
from backend.data.model import SchemaField

from ._api import GraphAPI, item_path, parse
from ._auth import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT, MicrosoftCredentials
from ._compose import (
    LoadedFile,
    attach_files,
    body_field,
    change_draft,
    check_addresses,
    discarded_on_failure,
    load_files,
    recipients,
    send_draft,
    start_draft,
)
from ._errors import OutlookError
from ._fields import (
    DELIVERY_NOTE,
    TEST_DRAFT,
    DraftOutput,
    ReplyInput,
    SavedDraft,
    SentOutput,
)
from ._messages import GraphMessage, above_original, addresses, written_body
from ._times import chosen_zone, quoted_times

_TEST_REPLY = {
    "credentials": TEST_CREDENTIALS_INPUT,
    "message_id": "AAkALgAAAAAAHYQDEapmEc2byACqAC-EWg0A",
    "body": "Tuesday at 10 works for us.",
}


class OutlookReplyBlock(Block):
    """Reply to an email."""

    class Input(ReplyInput):
        pass

    class Output(SentOutput):
        to: list[str] = SchemaField(description="Who the reply went to")

    def __init__(self):
        super().__init__(
            id="6b1af8c1-96e6-413e-93ea-09102748d14b",
            description=(
                "Reply to an email in Outlook, in the same conversation and with "
                f"the original quoted below. {DELIVERY_NOTE}"
            ),
            categories={BlockCategory.COMMUNICATION},
            input_schema=OutlookReplyBlock.Input,
            output_schema=OutlookReplyBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input=_TEST_REPLY,
            test_output=[
                ("message_id", TEST_DRAFT.id),
                ("conversation_id", TEST_DRAFT.conversation_id),
                ("to", TEST_DRAFT.to),
                ("status", "accepted"),
            ],
            test_mock={
                "send_reply": lambda credentials, reply, files, zone: TEST_DRAFT
            },
            effect=BlockEffect.EXTERNAL,
            display_name="Reply to Outlook Email",
        )

    @staticmethod
    async def send_reply(
        credentials: MicrosoftCredentials,
        reply: ReplyInput,
        files: list[LoadedFile],
        zone: ZoneInfo,
    ) -> SavedDraft:
        api = GraphAPI(credentials, "mail")
        draft = await _write_reply(api, reply, files, zone)
        await send_draft(api, draft)
        return SavedDraft.of(draft, addresses(draft.to_recipients))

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
        sent = await self.send_reply(credentials, input_data, files, zone)
        yield "message_id", sent.id
        yield "conversation_id", sent.conversation_id
        yield "to", sent.to
        yield "status", "accepted"


class OutlookDraftReplyBlock(Block):
    """Save a reply as a draft."""

    class Input(ReplyInput):
        pass

    class Output(DraftOutput):
        to: list[str] = SchemaField(description="Who the reply is addressed to")

    def __init__(self):
        super().__init__(
            id="409fa46c-41fd-4a48-afc2-bb1ee8f4febe",
            description=(
                "Write a reply to an email and save it in your Outlook Drafts "
                "folder, in the same conversation and with the original quoted "
                "below, for you to check and send yourself. Nothing is sent."
            ),
            categories={BlockCategory.COMMUNICATION},
            input_schema=OutlookDraftReplyBlock.Input,
            output_schema=OutlookDraftReplyBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input=_TEST_REPLY,
            test_output=[
                ("draft_id", TEST_DRAFT.id),
                ("conversation_id", TEST_DRAFT.conversation_id),
                ("to", TEST_DRAFT.to),
                ("draft_link", TEST_DRAFT.link),
            ],
            test_mock={
                "draft_reply": lambda credentials, reply, files, zone: TEST_DRAFT
            },
            effect=BlockEffect.EXTERNAL_JUDGED,
            display_name="Draft Outlook Reply",
        )

    @staticmethod
    async def draft_reply(
        credentials: MicrosoftCredentials,
        reply: ReplyInput,
        files: list[LoadedFile],
        zone: ZoneInfo,
    ) -> SavedDraft:
        draft = await _write_reply(GraphAPI(credentials, "mail"), reply, files, zone)
        return SavedDraft.of(draft, addresses(draft.to_recipients))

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
        draft = await self.draft_reply(credentials, input_data, files, zone)
        yield "draft_id", draft.id
        yield "conversation_id", draft.conversation_id
        yield "to", draft.to
        yield "draft_link", draft.link


async def _write_reply(
    api: GraphAPI, reply: ReplyInput, files: list[LoadedFile], zone: ZoneInfo
) -> GraphMessage:
    """A finished reply, saved as a draft."""
    message = item_path("me/messages", reply.message_id)
    original = parse(
        GraphMessage, await api.get(message, {"$select": "id,from,replyTo,isDraft"})
    )
    if original.is_draft:
        raise OutlookError(
            "That message is a draft that was never sent, so it can't be replied to.",
            400,
        )
    action = "createReplyAll" if reply.reply_all else "createReply"
    draft = await start_draft(api, f"{message}/{action}", {}, prefer=quoted_times(zone))
    async with discarded_on_failure(api, draft):
        draft = await change_draft(api, draft, _reply_changes(reply, original, draft))
        if not draft.to_recipients:
            raise OutlookError(
                "This message has no sender to reply to. Give the address in to.", 400
            )
        await attach_files(api, draft, files)
    return draft


def _reply_changes(
    reply: ReplyInput, original: GraphMessage, draft: GraphMessage
) -> dict[str, Any]:
    written = written_body(reply.body, reply.content_type)
    changes: dict[str, Any] = {"body": body_field(above_original(written, draft.body))}
    if reply.to:
        changes["toRecipients"] = recipients(reply.to)
    elif asked_for := addresses(original.reply_to):
        # Microsoft leaves it to the caller to honor an address the sender
        # asked for replies at. It takes the sender's own place.
        sender = original.sender.address.lower()
        others = [a for a in addresses(draft.to_recipients) if a.lower() != sender]
        changes["toRecipients"] = recipients([*asked_for, *others])
    if reply.cc:
        changes["ccRecipients"] = recipients(
            [*addresses(draft.cc_recipients), *reply.cc]
        )
    if reply.bcc:
        changes["bccRecipients"] = recipients(reply.bcc)
    if reply.subject.strip():
        changes["subject"] = reply.subject
    return changes
