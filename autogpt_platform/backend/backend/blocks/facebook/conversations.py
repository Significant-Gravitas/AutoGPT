"""Read the Messenger conversations people have with a Page.

https://developers.facebook.com/documentation/business-messaging/messenger-platform/conversations
"""

from datetime import datetime, timedelta

from pydantic import Field

from backend.blocks._person import PersonUse
from backend.sdk import Block, BlockCategory, BlockEffect, BlockOutput, SchemaField

from ._api import ApiModel, Listing, open_page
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
from ._scan import NewestFirst

CONVERSATIONS_PER_REQUEST = 25
# Meta gives apps no details of a conversation's older messages.
MESSAGES_SHOWN = 20
# Meta allows two of these requests a second for each Page:
# https://developers.facebook.com/documentation/business-messaging/messenger-platform/overview/rate-limiting
SECONDS_BETWEEN_REQUESTS = 0.5
REPLY_WINDOW = timedelta(hours=24)

_FIELDS = (
    "id,updated_time,participants,"
    f"messages.limit({MESSAGES_SHOWN}){{id,created_time,from,message,attachments}}"
)


class MessengerMessage(ApiModel):
    id: str
    text: str = ""
    sent_at: datetime
    from_page: bool = Field(description="True when your Page sent it")
    is_new: bool = Field(description="True when it came since the last check")
    has_attachment: bool = Field(
        default=False, description="Such as a photo or a file, which is not included"
    )


class MessengerConversation(ApiModel):
    id: str
    person_id: str = Field(
        default="", description="For Send Messenger Message. Only your Page can use it"
    )
    person_name: str = ""
    messages: list[MessengerMessage] = Field(
        description="The last messages of both sides, oldest first"
    )
    message_id: str = Field(description="The ID of the person's newest message")
    answered: bool = Field(
        description="True when your Page wrote after the person's newest message. "
        "An automatic answer counts too"
    )
    reply_by: datetime = Field(
        description="24 hours after the person's newest message. Facebook refuses a "
        "reply after that, except to people who came from an ad, who can have longer"
    )
    older_messages_missing: bool = Field(
        default=False,
        description=f"True when more than {MESSAGES_SHOWN} messages came at once. "
        "Facebook doesn't show apps the older ones, so read them in Messenger",
    )


class _Person(ApiModel):
    id: str = ""
    name: str = ""


class _MessageRow(ApiModel):
    id: str
    created_time: datetime
    sender: _Person | None = Field(default=None, alias="from")
    message: str | None = None
    attachments: Listing[_Person] | None = None

    @property
    def at(self) -> int:
        return int(self.created_time.timestamp())


class _ConversationRow(ApiModel):
    id: str
    updated_time: datetime
    participants: Listing[_Person] | None = None
    messages: Listing[_MessageRow] | None = None

    def new_item(
        self, page_id: str, checkpoint: Checkpoint
    ) -> NewItem[MessengerConversation] | None:
        """None when the person wrote nothing new. A message whose sender Meta leaves
        out is taken for the person's, so that it is not missed."""
        if self.messages is None:
            return None
        rows = sorted(reversed(self.messages.data), key=lambda row: row.at)
        theirs = [row for row in rows if not _wrote(page_id, row)]
        new = {row.id: row.at for row in theirs if checkpoint.is_new(row.id, row.at)}
        if not new:
            return None
        person = self._person(page_id, theirs[-1])
        goes_on = self.messages.next_cursor is not None
        some_known = any(row.id in checkpoint.seen for row in rows)
        return NewItem(
            id=theirs[-1].id,
            at=min(new.values()),
            covers=new,
            record=MessengerConversation(
                id=self.id,
                person_id=person.id,
                person_name=person.name,
                messages=[
                    MessengerMessage(
                        id=row.id,
                        text=row.message or "",
                        sent_at=row.created_time,
                        from_page=_wrote(page_id, row),
                        is_new=row.id in new,
                        has_attachment=bool(row.attachments and row.attachments.data),
                    )
                    for row in rows
                ],
                message_id=theirs[-1].id,
                answered=_wrote(page_id, rows[-1]),
                reply_by=theirs[-1].created_time + REPLY_WINDOW,
                older_messages_missing=goes_on
                and not some_known
                and rows[0].at >= checkpoint.since,
            ),
        )

    def _person(self, page_id: str, message: _MessageRow) -> _Person:
        others = self.participants.data if self.participants else []
        return next(
            (person for person in others if person.id != page_id),
            message.sender or _Person(),
        )


def _wrote(page_id: str, row: _MessageRow) -> bool:
    return row.sender is not None and row.sender.id == page_id


_TEST_CONVERSATION = MessengerConversation(
    id="t_10224000000000001",
    person_id="7700000000000001",
    person_name="Jordan Example",
    messages=[
        MessengerMessage(
            id="m_1",
            text="Do you deliver on Sundays?",
            sent_at=datetime.fromisoformat("2026-12-20T10:05:00+00:00"),
            from_page=False,
            is_new=True,
        )
    ],
    message_id="m_1",
    answered=False,
    reply_by=datetime.fromisoformat("2026-12-21T10:05:00+00:00"),
)


class FacebookGetNewConversationsBlock(Block):
    """The conversations in which somebody wrote since the last check."""

    person_use = PersonUse.CANT_TELL

    class Input(NewItemsInput):
        credentials: FacebookCredentialsInput = facebook_credentials_field(
            FacebookScope.MESSAGING, FacebookScope.MANAGE_METADATA
        )
        handled_ids: list[str] = handled_ids_field("message_id")

    class Output(NewItemsOutput):
        conversations: list[MessengerConversation] = SchemaField(
            description="Conversations with a new message, the longest waiting first"
        )
        conversation: MessengerConversation = SchemaField(
            description="Each conversation in turn"
        )
        person_id: str = SchemaField(
            description="The person in each one in turn, for Send Messenger Message"
        )
        message_id: str = SchemaField(
            description="The person's newest message in each one in turn"
        )

    def __init__(self):
        super().__init__(
            id="3c1a0227-9a89-473a-9438-d4f5ded2ff1e",
            description=(
                "Get the Messenger conversations in which somebody wrote to your "
                "Facebook Page since the last check, with who they are, what was "
                "said and whether your Page has answered. Run it every few minutes "
                "to answer new messages quickly."
            ),
            categories={BlockCategory.COMMUNICATION, BlockCategory.SOCIAL},
            input_schema=FacebookGetNewConversationsBlock.Input,
            output_schema=FacebookGetNewConversationsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT},
            test_output=[
                ("conversations", [_TEST_CONVERSATION]),
                ("conversation", _TEST_CONVERSATION),
                ("person_id", _TEST_CONVERSATION.person_id),
                ("message_id", _TEST_CONVERSATION.message_id),
                ("checkpoint", "checkpoint-1"),
                ("has_more", False),
            ],
            test_mock={
                "get_conversations": lambda credentials, data: Batch(
                    records=[_TEST_CONVERSATION],
                    checkpoint="checkpoint-1",
                    has_more=False,
                )
            },
            effect=BlockEffect.READ,
            display_name="Get New Messenger Conversations",
        )

    @staticmethod
    async def get_conversations(
        credentials: FacebookCredentials, data: Input
    ) -> Batch[MessengerConversation]:
        page = await open_page(credentials.access_token, data.page)
        checkpoint = read_checkpoint(
            data.checkpoint, f"conversations:{page.id}", data.first_check_hours
        )
        params = {
            "platform": "messenger",
            "fields": _FIELDS,
            "limit": str(CONVERSATIONS_PER_REQUEST),
        }
        order = NewestFirst(checkpoint.since)
        items: dict[str, NewItem[MessengerConversation]] = {}
        async for listing in page.pages(
            _ConversationRow,
            f"{page.id}/conversations",
            params,
            pause=SECONDS_BETWEEN_REQUESTS,
        ):
            for row in listing.data:
                if item := row.new_item(page.id, checkpoint):
                    items[row.id] = item
            if order.is_past([int(r.updated_time.timestamp()) for r in listing.data]):
                break
        return next_batch(checkpoint, [*items.values()], data.handled_ids, data.limit)

    async def run(
        self, input_data: Input, *, credentials: FacebookCredentials, **kwargs
    ) -> BlockOutput:
        found = await self.get_conversations(credentials, input_data)
        yield "conversations", found.records
        for conversation in found.records:
            yield "conversation", conversation
            yield "person_id", conversation.person_id
            yield "message_id", conversation.message_id
        yield "checkpoint", found.checkpoint
        yield "has_more", found.has_more
