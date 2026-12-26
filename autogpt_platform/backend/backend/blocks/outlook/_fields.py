"""Inputs and outputs the message-writing blocks share."""

from typing import Literal

from pydantic import BaseModel, field_validator

from backend.blocks._base import BlockSchemaInput, BlockSchemaOutput
from backend.data.model import SchemaField
from backend.util.file import MediaFileType

from ._auth import MicrosoftCredentialsInput, microsoft_credentials_field
from ._compose import MAX_SUBJECT_LENGTH
from ._messages import GraphMessage

DELIVERY_NOTE = (
    "Microsoft accepts the message first and delivers it afterwards, so an "
    "address that doesn't exist shows up later as a bounce email in the Inbox."
)


class WrittenMessageInput(BlockSchemaInput):
    credentials: MicrosoftCredentialsInput = microsoft_credentials_field("mail")
    cc: list[str] = SchemaField(
        advanced=False, default_factory=list, description="Email addresses to copy"
    )
    bcc: list[str] = SchemaField(
        advanced=False,
        default_factory=list,
        description="Email addresses to copy without others seeing",
    )
    content_type: Literal["auto", "plain", "html"] = SchemaField(
        default="auto",
        description="'auto' sends HTML when the text has tags, or force 'plain' or 'html'",
        advanced=True,
    )
    attachments: list[MediaFileType] = SchemaField(
        default_factory=list,
        description=(
            "Files to attach. Most mailboxes send at most 35 MB in all; Outlook "
            "takes no file over 150 MB, and AutoGPT's own file limit may be lower."
        ),
        advanced=True,
    )


class NewMessageInput(WrittenMessageInput):
    to: list[str] = SchemaField(description="Email addresses to send to", min_length=1)
    subject: str = SchemaField(
        description="Subject line", min_length=1, max_length=MAX_SUBJECT_LENGTH
    )


class ReplyInput(WrittenMessageInput):
    message_id: str = SchemaField(
        description="ID of the message to reply to, from Find Outlook Emails",
        min_length=1,
    )
    body: str = SchemaField(
        description="What to say, as plain text or HTML. The original is quoted below it."
    )
    reply_all: bool = SchemaField(
        advanced=False,
        default=False,
        description="Reply to everyone on the message, not only its sender",
    )
    to: list[str] = SchemaField(
        default_factory=list,
        description="Send to these addresses instead of the ones Outlook picks",
        advanced=True,
    )
    subject: str = SchemaField(
        default="",
        description="Replaces the usual 'Re:' subject",
        max_length=MAX_SUBJECT_LENGTH,
        advanced=True,
    )

    @field_validator("body")
    @classmethod
    def _body_not_blank(cls, value: str) -> str:
        return not_blank(value)


class SentOutput(BlockSchemaOutput):
    message_id: str = SchemaField(
        description=(
            "ID of the message, which stays the same once it is in Sent Items. "
            "It can take a moment to appear there."
        )
    )
    conversation_id: str = SchemaField(
        description="ID of the conversation, to look for replies later"
    )
    status: str = SchemaField(
        description="'accepted': Microsoft took the message and will deliver it"
    )


class DraftOutput(BlockSchemaOutput):
    draft_id: str = SchemaField(
        description="ID of the draft, which stays the same once it is sent"
    )
    conversation_id: str = SchemaField(description="ID of the conversation it is in")
    draft_link: str = SchemaField(description="Opens the draft in Outlook")


class SavedDraft(BaseModel):
    """What the writing blocks report about the message they made."""

    id: str
    conversation_id: str
    link: str = ""
    to: list[str] = []

    @classmethod
    def of(cls, draft: GraphMessage, to: list[str]) -> "SavedDraft":
        return cls(
            id=draft.id,
            conversation_id=draft.conversation_id,
            link=draft.web_link,
            to=to,
        )


def not_blank(value: str) -> str:
    if not value.strip():
        raise ValueError("Must not be blank.")
    return value


TEST_DRAFT = SavedDraft(
    id="AAkALgAAAAAAHYQDEapmEc2byACqAC-EWg0B",
    conversation_id="AAQkAGI2THVSAAA=",
    link="https://outlook.office365.com/owa/?ItemID=AAkALgAB",
    to=["sam@example.com"],
)
