"""Find Outlook messages and read whole conversations."""

from datetime import datetime

from pydantic import field_validator

from backend.blocks._base import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.data.execution import ExecutionContext
from backend.data.model import SchemaField

from ._api import GraphAPI, item_path
from ._auth import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    MicrosoftCredentials,
    MicrosoftCredentialsInput,
    microsoft_credentials_field,
)
from ._errors import OutlookError
from ._folders import folder_id
from ._messages import (
    GraphMessage,
    MessageQuery,
    OutlookEmail,
    conversation_params,
    to_email,
)
from ._paging import read_all, read_matching
from ._times import chosen_zone, in_utc, in_zone

MAX_CONVERSATION_MESSAGES = 100

TEST_EMAIL = OutlookEmail(
    id="AAkALgAAAAAAHYQDEapmEc2byACqAC-EWg0A",
    conversation_id="AAQkAGI2THVSAAA=",
    subject="Quote for the garden wall",
    snippet="Could you come and measure on Tuesday?",
    from_email="sam@example.com",
    from_name="Sam Patel",
    to=["owner@example.com"],
    received_at="2026-10-05T13:00:00+00:00",
    body="Could you come and measure on Tuesday?",
    folder_id="AQMkAGFolder",
    link="https://outlook.office365.com/owa/?ItemID=AAkALgAA",
)


class OutlookFindEmailsBlock(Block):
    """Search and read messages."""

    class Input(BlockSchemaInput):
        credentials: MicrosoftCredentialsInput = microsoft_credentials_field("mail")
        search: str = SchemaField(
            advanced=False,
            default="",
            description=(
                "Words to look for, or Outlook search terms such as "
                "from:sam@example.com, subject:invoice or hasAttachments:true. "
                "Empty lists every message."
            ),
        )
        folder: str = SchemaField(
            advanced=False,
            default="Inbox",
            description=(
                "Folder name, path or ID, e.g. Inbox, Sent Items or "
                "Clients/Smith. Empty looks in the whole mailbox."
            ),
        )
        unread_only: bool = SchemaField(
            advanced=False, default=False, description="Only messages not read yet"
        )
        received_after: datetime | None = SchemaField(
            advanced=False,
            default=None,
            description="Only messages that arrived at this time or later",
        )
        received_before: datetime | None = SchemaField(
            advanced=False,
            default=None,
            description="Only messages that arrived before this time",
        )
        max_results: int = SchemaField(
            advanced=False,
            default=10,
            ge=1,
            le=50,
            description="Most messages to return",
        )
        page_token: str = SchemaField(
            default="",
            description=(
                "next_page_token from an earlier run, for more of the same "
                "results. Keep every other input unchanged."
            ),
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        email: OutlookEmail = SchemaField(description="Each message, one at a time")
        emails: list[OutlookEmail] = SchemaField(
            description="The messages, newest first"
        )
        next_page_token: str = SchemaField(
            description=(
                "Pass as page_token for more. It can be there even when fewer "
                "messages than asked for came back."
            )
        )

    def __init__(self):
        super().__init__(
            id="bbe11211-aa2c-482d-8f38-4526b3a18b6d",
            description=(
                "Find and read Outlook emails by words, sender, folder, date or "
                "unread status. Returns each message's text, people and list of "
                "attached files, newest first, without marking anything as read."
            ),
            categories={BlockCategory.COMMUNICATION},
            input_schema=OutlookFindEmailsBlock.Input,
            output_schema=OutlookFindEmailsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "search": "quote"},
            test_output=[("email", TEST_EMAIL), ("emails", [TEST_EMAIL])],
            test_mock={
                "find_emails": lambda credentials, query, folder, page_token: (
                    [TEST_EMAIL],
                    "",
                )
            },
            effect=BlockEffect.READ,
            display_name="Find Outlook Emails",
        )

    @staticmethod
    async def find_emails(
        credentials: MicrosoftCredentials,
        query: MessageQuery,
        folder: str,
        page_token: str,
    ) -> tuple[list[OutlookEmail], str]:
        api = GraphAPI(credentials, "mail")
        path = "me/messages"
        if folder and not page_token:
            path = (
                f"{item_path('me/mailFolders', await folder_id(api, folder))}/messages"
            )
        messages, next_page = await read_matching(
            api, path, query.params(), page_token, GraphMessage, query.matches
        )
        return [await to_email(api, message) for message in messages], next_page

    async def run(
        self,
        input_data: Input,
        *,
        credentials: MicrosoftCredentials,
        execution_context: ExecutionContext,
        **kwargs,
    ) -> BlockOutput:
        zone = chosen_zone("", execution_context.user_timezone)
        after = input_data.received_after
        before = input_data.received_before
        query = MessageQuery(
            search=input_data.search.strip(),
            unread_only=input_data.unread_only,
            received_after=in_zone(after, zone) if after else None,
            received_before=in_zone(before, zone) if before else None,
            limit=input_data.max_results,
        )
        if (
            query.received_after
            and query.received_before
            and in_utc(query.received_after) >= in_utc(query.received_before)
        ):
            raise ValueError("received_after must be earlier than received_before.")
        emails, next_page = await self.find_emails(
            credentials,
            query,
            input_data.folder.strip(),
            input_data.page_token.strip(),
        )
        for email in emails:
            yield "email", email
        yield "emails", emails
        if next_page:
            yield "next_page_token", next_page


class OutlookGetConversationBlock(Block):
    """Read every message in a conversation."""

    class Input(BlockSchemaInput):
        credentials: MicrosoftCredentialsInput = microsoft_credentials_field("mail")
        conversation_id: str = SchemaField(
            description="Conversation ID from Find Outlook Emails or a sent message",
            min_length=1,
        )

        @field_validator("conversation_id")
        @classmethod
        def _not_blank(cls, value: str) -> str:
            if not value.strip():
                raise ValueError("Must not be blank.")
            return value

    class Output(BlockSchemaOutput):
        emails: list[OutlookEmail] = SchemaField(
            description="The conversation's messages, oldest first"
        )
        latest_email: OutlookEmail = SchemaField(
            description="The newest message that is not a draft, e.g. to reply to"
        )
        complete: bool = SchemaField(
            description=(
                f"False when it has more than {MAX_CONVERSATION_MESSAGES} "
                "messages and only the newest ones were returned"
            )
        )

    def __init__(self):
        super().__init__(
            id="56326578-e662-4482-9fcc-2e31eb92706a",
            description=(
                "Read a whole Outlook email conversation, oldest message first, "
                "from every folder including Sent Items. Unsent drafts are "
                "included and marked."
            ),
            categories={BlockCategory.COMMUNICATION},
            input_schema=OutlookGetConversationBlock.Input,
            output_schema=OutlookGetConversationBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "conversation_id": TEST_EMAIL.conversation_id,
            },
            test_output=[
                ("emails", [TEST_EMAIL]),
                ("latest_email", TEST_EMAIL),
                ("complete", True),
            ],
            test_mock={
                "read_conversation": lambda credentials, conversation_id: (
                    [TEST_EMAIL],
                    True,
                )
            },
            effect=BlockEffect.READ,
            display_name="Get Outlook Conversation",
        )

    @staticmethod
    async def read_conversation(
        credentials: MicrosoftCredentials, conversation_id: str
    ) -> tuple[list[OutlookEmail], bool]:
        api = GraphAPI(credentials, "mail")
        messages, complete = await read_all(
            api,
            "me/messages",
            conversation_params(conversation_id, page_size=50),
            GraphMessage,
            MAX_CONVERSATION_MESSAGES,
        )
        emails = [await to_email(api, message) for message in reversed(messages)]
        return emails, complete

    async def run(
        self, input_data: Input, *, credentials: MicrosoftCredentials, **kwargs
    ) -> BlockOutput:
        emails, complete = await self.read_conversation(
            credentials, input_data.conversation_id.strip()
        )
        if not emails:
            raise OutlookError(
                "Outlook has no conversation with that ID in this mailbox.", 404
            )
        yield "emails", emails
        sent = [email for email in emails if not email.is_draft]
        if sent:
            yield "latest_email", sent[-1]
        yield "complete", complete
