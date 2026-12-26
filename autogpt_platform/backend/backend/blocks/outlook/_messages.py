"""Outlook messages: as Graph sends them, and as the blocks output them.

Message fields: https://learn.microsoft.com/graph/api/resources/message
Search: https://learn.microsoft.com/graph/search-query-parameter
"""

import asyncio
import html
import re
from datetime import datetime, timedelta, timezone

from pydantic import BaseModel, Field

from backend.util.html_to_text import BoundedHTML2Text

from ._api import GraphAPI, GraphModel, item_path
from ._paging import read_all

MESSAGE_FIELDS = (
    "id,conversationId,subject,bodyPreview,from,toRecipients,ccRecipients,"
    "bccRecipients,receivedDateTime,isRead,isDraft,hasAttachments,importance,"
    "parentFolderId,webLink,body"
)
MAX_ATTACHMENTS = 250
# An HTML body converts to at most this many times its own length of text.
_MAX_BODY_EXPANSION = 10
# Graph sorts a filtered list only by fields the filter names first, so a
# filter without dates of its own starts with a date every message passes.
_ANY_DATE = "receivedDateTime ge 1900-01-01T00:00:00Z"
_BODY_TAG = re.compile(r"<body[^>]*>", re.IGNORECASE)
# The tags people write messages with. Any other text in angle brackets, such as
# <sam@example.com>, is meant to be read.
_HTML_TAG = re.compile(
    r"</?(?:!doctype|html|head|body|style|div|p|br|hr|span|font|center|a|b|i|u|s|em"
    r"|strong|small|sub|sup|h[1-6]|ul|ol|li|table|thead|tbody|tr|td|th|img"
    r"|blockquote|pre|code|del|ins|mark|strike|big|tt|q|cite|abbr|kbd|samp|var"
    r"|address|section|article|header|footer|main|nav|figure|figcaption|dl|dt|dd"
    r"|caption|colgroup|col|tfoot|meta|link|title)(?:\s[^<>]*)?/?>",
    re.IGNORECASE,
)


class GraphAddress(GraphModel):
    address: str = ""
    name: str = ""


class GraphRecipient(GraphModel):
    email_address: GraphAddress = Field(default_factory=GraphAddress)

    @property
    def address(self) -> str:
        return self.email_address.address


class GraphBody(GraphModel):
    content_type: str = "text"
    content: str = ""

    @property
    def is_html(self) -> bool:
        return self.content_type.lower() == "html"


class GraphMessage(GraphModel):
    id: str
    conversation_id: str = ""
    subject: str = ""
    body_preview: str = ""
    sender: GraphRecipient = Field(default_factory=GraphRecipient, alias="from")
    reply_to: list[GraphRecipient] = Field(default_factory=list)
    to_recipients: list[GraphRecipient] = Field(default_factory=list)
    cc_recipients: list[GraphRecipient] = Field(default_factory=list)
    bcc_recipients: list[GraphRecipient] = Field(default_factory=list)
    received_date_time: datetime | None = None
    is_read: bool = False
    is_draft: bool = False
    has_attachments: bool = False
    importance: str = "normal"
    parent_folder_id: str = ""
    web_link: str = ""
    body: GraphBody = Field(default_factory=GraphBody)


class GraphAttachment(GraphModel):
    id: str
    name: str = ""
    content_type: str = ""
    size: int = 0
    is_inline: bool = False


class OutlookAttachment(BaseModel):
    filename: str
    content_type: str
    size: int = Field(description="Size in bytes")
    attachment_id: str


class OutlookEmail(BaseModel):
    id: str = Field(description="Message ID, which the other Outlook blocks take")
    conversation_id: str = Field(
        description="ID of the conversation, for Get Outlook Conversation"
    )
    subject: str = ""
    snippet: str = Field(default="", description="The first 255 characters")
    from_email: str = ""
    from_name: str = ""
    to: list[str] = Field(default_factory=list)
    cc: list[str] = Field(default_factory=list)
    bcc: list[str] = Field(default_factory=list)
    received_at: str = Field(default="", description="When it arrived, in UTC")
    body: str = Field(default="", description="The message as plain, readable text")
    is_read: bool = False
    is_draft: bool = False
    importance: str = Field(default="normal", description="low, normal or high")
    folder_id: str = Field(default="", description="ID of the folder it is in")
    link: str = Field(default="", description="Opens the message in Outlook")
    attachments: list[OutlookAttachment] = Field(
        default_factory=list, description="Attached files, without their content"
    )


class MessageQuery(BaseModel):
    """Which messages to find. Graph refuses `$search` together with `$filter`
    or `$orderby`, so words are searched for and everything else is filtered,
    by Graph when there are no words and by `matches` when there are."""

    search: str = ""
    unread_only: bool = False
    received_after: datetime | None = None
    received_before: datetime | None = None
    limit: int

    def params(self) -> dict[str, str]:
        params = {"$select": MESSAGE_FIELDS, "$top": str(self.limit)}
        if self.search:
            text = self._search_terms().replace("\\", "\\\\").replace('"', '\\"')
            return {**params, "$search": f'"{text}"'}
        return {
            **params,
            "$filter": self._filter(),
            "$orderby": "receivedDateTime desc",
        }

    def matches(self, message: GraphMessage) -> bool:
        if self.unread_only and message.is_read:
            return False
        received = message.received_date_time
        if received is None:
            return not (self.received_after or self.received_before)
        return not (
            (self.received_after and received < self.received_after)
            or (self.received_before and received >= self.received_before)
        )

    def _search_terms(self) -> str:
        # Search knows whole days only, in a time zone Microsoft doesn't name,
        # so it gets a day to spare each way and `matches` keeps the exact range.
        terms = [f"({self.search})"]
        if self.received_after:
            day = _utc(self.received_after) - timedelta(days=1)
            terms.append(f"received>={day:%Y-%m-%d}")
        if self.received_before:
            day = _utc(self.received_before) + timedelta(days=1)
            terms.append(f"received<={day:%Y-%m-%d}")
        return " AND ".join(terms)

    def _filter(self) -> str:
        clauses = []
        if self.received_after:
            clauses.append(f"receivedDateTime ge {_odata_time(self.received_after)}")
        if self.received_before:
            clauses.append(f"receivedDateTime lt {_odata_time(self.received_before)}")
        clauses = clauses or [_ANY_DATE]
        if self.unread_only:
            clauses.append("isRead eq false")
        return " and ".join(clauses)


def conversation_params(conversation_id: str, page_size: int) -> dict[str, str]:
    quoted = conversation_id.replace("'", "''")
    return {
        "$select": MESSAGE_FIELDS,
        "$top": str(page_size),
        "$filter": f"{_ANY_DATE} and conversationId eq '{quoted}'",
        "$orderby": "receivedDateTime desc",
    }


async def to_emails(api: GraphAPI, messages: list[GraphMessage]) -> list[OutlookEmail]:
    """In the same order. Microsoft serves a mailbox four requests at a time."""
    turn = asyncio.Semaphore(4)

    async def convert(message: GraphMessage) -> OutlookEmail:
        async with turn:
            return await _to_email(api, message)

    return list(await asyncio.gather(*map(convert, messages)))


async def _to_email(api: GraphAPI, message: GraphMessage) -> OutlookEmail:
    received = message.received_date_time
    return OutlookEmail(
        id=message.id,
        conversation_id=message.conversation_id,
        subject=message.subject,
        snippet=message.body_preview,
        from_email=message.sender.address,
        from_name=message.sender.email_address.name,
        to=addresses(message.to_recipients),
        cc=addresses(message.cc_recipients),
        bcc=addresses(message.bcc_recipients),
        received_at=_utc(received).isoformat() if received else "",
        body=await asyncio.to_thread(readable_text, message.body),
        is_read=message.is_read,
        is_draft=message.is_draft,
        importance=message.importance,
        folder_id=message.parent_folder_id,
        link=message.web_link,
        attachments=[
            OutlookAttachment(
                filename=attachment.name,
                content_type=attachment.content_type,
                size=attachment.size,
                attachment_id=attachment.id,
            )
            for attachment in (
                (await list_files(api, message.id))[0]
                if message.has_attachments
                else []
            )
        ],
    )


async def list_files(
    api: GraphAPI, message_id: str
) -> tuple[list[GraphAttachment], bool]:
    """The files attached to a message, leaving out pictures shown inside it, and
    whether that is all of them."""
    attachments, complete = await read_all(
        api,
        f"{item_path('me/messages', message_id)}/attachments",
        {"$select": "id,name,contentType,size,isInline"},
        GraphAttachment,
        MAX_ATTACHMENTS,
    )
    return [file for file in attachments if not file.is_inline], complete


def addresses(recipients: list[GraphRecipient]) -> list[str]:
    return [recipient.address for recipient in recipients if recipient.address]


def readable_text(body: GraphBody) -> str:
    if not body.is_html:
        return body.content
    converter = BoundedHTML2Text(_MAX_BODY_EXPANSION * len(body.content))
    converter.ignore_images = True
    converter.body_width = 0
    try:
        return converter.handle(body.content).strip()
    except Exception:
        # One message with markup the converter can't take must not cost the
        # reader all the others.
        return body.content


def written_body(text: str, content_type: str) -> GraphBody:
    """What a user wrote, as plain text or HTML; "auto" looks for tags."""
    if content_type == "auto":
        content_type = "html" if _HTML_TAG.search(text) else "plain"
    return GraphBody(
        content_type="html" if content_type == "html" else "text", content=text
    )


def above_original(written: GraphBody, original: GraphBody) -> GraphBody:
    """A reply or forward: what the user wrote, then the message it answers."""
    if not written.is_html and not original.is_html:
        return GraphBody(
            content_type="text", content=f"{written.content}\n\n{original.content}"
        )
    new, old = _as_html(written), _as_html(original)
    body_tag = _BODY_TAG.search(old)
    at = body_tag.end() if body_tag else 0
    return GraphBody(
        content_type="html", content=f"{old[:at]}<div>{new}</div><br>{old[at:]}"
    )


def _as_html(body: GraphBody) -> str:
    if body.is_html:
        return body.content
    return html.escape(body.content).replace("\r\n", "\n").replace("\n", "<br>")


def _utc(moment: datetime) -> datetime:
    return moment.astimezone(timezone.utc)


def _odata_time(moment: datetime) -> str:
    return _utc(moment).replace(tzinfo=None).isoformat() + "Z"
