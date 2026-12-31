"""Send Messenger messages as a Page, in an open conversation or to a commenter.

https://developers.facebook.com/documentation/business-messaging/messenger-platform/send-messages
https://developers.facebook.com/documentation/business-messaging/messenger-platform/discovery/private-replies
"""

from backend.blocks._person import PersonUse
from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)

from ._api import ApiModel, graph_id, open_page, outgoing_text
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    FacebookCredentials,
    FacebookCredentialsInput,
    facebook_credentials_field,
    facebook_page_field,
)
from ._oauth import FacebookScope

MAX_MESSAGE_LENGTH = 2000


class SentMessage(ApiModel):
    recipient_id: str
    message_id: str


_TEST_COMMENT_ID = "122100000000000001_455000000000001"
_TEST_SENT = SentMessage(recipient_id="7700000000000001", message_id="m_2")


class MessageInput(BlockSchemaInput):
    credentials: FacebookCredentialsInput = facebook_credentials_field(
        FacebookScope.MESSAGING
    )
    text: str = SchemaField(
        description="The message, up to 2,000 characters; links are allowed"
    )
    page: str = facebook_page_field()


class FacebookSendMessageBlock(Block):
    """Answer somebody who wrote to the Page in the last 24 hours."""

    person_use = PersonUse.CANT_TELL

    class Input(MessageInput):
        person_id: str = SchemaField(
            description="The person's ID, from Get New Messenger Conversations; not "
            "their name",
            placeholder=_TEST_SENT.recipient_id,
        )

    class Output(BlockSchemaOutput):
        message_id: str = SchemaField(description="ID of the message that was sent")
        person_id: str = SchemaField(description="The person it was sent to")

    def __init__(self):
        super().__init__(
            id="df061b62-dd9d-438b-b07d-98d83b02da45",
            description=(
                "Send a Messenger message from your Facebook Page to somebody who "
                "wrote to it in the last 24 hours. A Page can't write to anyone "
                "first. In some places, such as California and Germany, the law may "
                "require saying that an answer is automated. Facebook does not allow "
                "Messenger between patients and healthcare providers."
            ),
            categories={BlockCategory.COMMUNICATION, BlockCategory.SOCIAL},
            input_schema=FacebookSendMessageBlock.Input,
            output_schema=FacebookSendMessageBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "person_id": _TEST_SENT.recipient_id,
                "text": "Yes, until noon. Shall we put you down for one?",
            },
            test_output=[
                ("message_id", _TEST_SENT.message_id),
                ("person_id", _TEST_SENT.recipient_id),
            ],
            test_mock={"send": lambda credentials, data: _TEST_SENT},
            effect=BlockEffect.EXTERNAL,
            display_name="Send Messenger Message",
        )

    @staticmethod
    async def send(credentials: FacebookCredentials, data: Input) -> SentMessage:
        body = {
            "recipient": {"id": graph_id(data.person_id, "person_id")},
            "messaging_type": "RESPONSE",
            "message": {"text": outgoing_text(data.text, MAX_MESSAGE_LENGTH)},
        }
        page = await open_page(credentials.access_token, data.page)
        return await page.post(SentMessage, f"{page.id}/messages", body)

    async def run(
        self, input_data: Input, *, credentials: FacebookCredentials, **kwargs
    ) -> BlockOutput:
        sent = await self.send(credentials, input_data)
        yield "message_id", sent.message_id
        yield "person_id", sent.recipient_id


class FacebookSendPrivateReplyBlock(Block):
    """Send a Messenger message to the person who wrote a comment."""

    person_use = PersonUse.CANT_TELL

    class Input(MessageInput):
        comment_id: str = SchemaField(
            description="ID of the comment, from Get New Facebook Comments",
            placeholder=_TEST_COMMENT_ID,
        )

    class Output(BlockSchemaOutput):
        message_id: str = SchemaField(description="ID of the message that was sent")
        person_id: str = SchemaField(
            description="The person's ID, for Send Messenger Message once they answer"
        )
        comment_id: str = SchemaField(
            description="ID of the comment, once its private reply was sent, for "
            "Reply to Facebook Comment"
        )

    def __init__(self):
        super().__init__(
            id="4d0a61fb-8e68-4ce7-8b15-fca4aa926b55",
            description=(
                "Send a private Messenger message from your Facebook Page to "
                "somebody who commented on one of its posts. Facebook allows one per "
                "comment, within 7 days of it; anything more has to wait until they "
                "answer."
            ),
            categories={BlockCategory.SOCIAL, BlockCategory.COMMUNICATION},
            input_schema=FacebookSendPrivateReplyBlock.Input,
            output_schema=FacebookSendPrivateReplyBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "comment_id": _TEST_COMMENT_ID,
                "text": "Here are our Sunday delivery times: https://example.com/times",
            },
            test_output=[
                ("message_id", _TEST_SENT.message_id),
                ("person_id", _TEST_SENT.recipient_id),
                ("comment_id", _TEST_COMMENT_ID),
            ],
            test_mock={"send": lambda credentials, data: _TEST_SENT},
            effect=BlockEffect.EXTERNAL,
            display_name="Send Facebook Private Reply",
        )

    @staticmethod
    async def send(credentials: FacebookCredentials, data: Input) -> SentMessage:
        body = {
            "recipient": {"comment_id": graph_id(data.comment_id, "comment_id")},
            "message": {"text": outgoing_text(data.text, MAX_MESSAGE_LENGTH)},
        }
        page = await open_page(credentials.access_token, data.page)
        return await page.post(SentMessage, f"{page.id}/messages", body)

    async def run(
        self, input_data: Input, *, credentials: FacebookCredentials, **kwargs
    ) -> BlockOutput:
        sent = await self.send(credentials, input_data)
        yield "message_id", sent.message_id
        yield "person_id", sent.recipient_id
        yield "comment_id", input_data.comment_id
