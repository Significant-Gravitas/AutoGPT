"""Send Instagram direct messages, to a commenter or in an open conversation."""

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

from ._api import InstagramClient, SentMessage
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    InstagramCredentials,
    InstagramCredentialsInput,
    instagram_account_field,
    instagram_credentials_field,
)
from ._oauth import InstagramScope

_TEST_COMMENT_ID = "17870913679156914"
_TEST_SENT = SentMessage(
    recipient_id="1784140000000777", message_id="aWdfZAG1faXRlbToy"
)


class InstagramSendPrivateReplyBlock(Block):
    """Send a direct message to the person who wrote a comment."""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: InstagramCredentialsInput = instagram_credentials_field(
            InstagramScope.MANAGE_COMMENTS, InstagramScope.MANAGE_MESSAGES
        )
        comment_id: str = SchemaField(
            description="ID of the comment, from Get Instagram Comments",
            placeholder=_TEST_COMMENT_ID,
        )
        text: str = SchemaField(
            description="The message, up to 1,000 bytes; links are allowed",
            min_length=1,
        )
        account: str = instagram_account_field()

    class Output(BlockSchemaOutput):
        message_id: str = SchemaField(description="ID of the message that was sent")
        recipient_id: str = SchemaField(
            description="The person's Instagram-scoped ID, for Send Instagram Direct "
            "Message once they answer"
        )
        comment_id: str = SchemaField(
            description="ID of the comment, once its private reply was sent, for "
            "Reply to Instagram Comment"
        )

    def __init__(self):
        super().__init__(
            id="c8269c96-583a-4bf3-9500-a1cb32ce3d92",
            description=(
                "Send a direct message to somebody who commented on your Instagram "
                "post or reel. Instagram allows one per comment, within 7 days of "
                "it; anything more has to wait until they answer."
            ),
            categories={BlockCategory.SOCIAL, BlockCategory.COMMUNICATION},
            input_schema=InstagramSendPrivateReplyBlock.Input,
            output_schema=InstagramSendPrivateReplyBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "comment_id": _TEST_COMMENT_ID,
                "text": "Here is the guide: https://example.com/guide",
            },
            test_output=[
                ("message_id", _TEST_SENT.message_id),
                ("recipient_id", _TEST_SENT.recipient_id),
                ("comment_id", _TEST_COMMENT_ID),
            ],
            test_mock={"send": lambda credentials, data: _TEST_SENT},
            effect=BlockEffect.EXTERNAL,
            display_name="Send Instagram Private Reply",
        )

    @staticmethod
    async def send(credentials: InstagramCredentials, data: Input) -> SentMessage:
        return await InstagramClient(credentials).send_private_reply(
            data.account, data.comment_id, data.text
        )

    async def run(
        self, input_data: Input, *, credentials: InstagramCredentials, **kwargs
    ) -> BlockOutput:
        sent = await self.send(credentials, input_data)
        yield "message_id", sent.message_id
        yield "recipient_id", sent.recipient_id
        yield "comment_id", input_data.comment_id


class InstagramSendDirectMessageBlock(Block):
    """Send a direct message to somebody who wrote in the last 24 hours."""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: InstagramCredentialsInput = instagram_credentials_field(
            InstagramScope.MANAGE_MESSAGES
        )
        recipient_id: str = SchemaField(
            description="The person's Instagram-scoped ID, from Send Instagram "
            "Private Reply; not their username",
            placeholder=_TEST_SENT.recipient_id,
        )
        text: str = SchemaField(
            description="The message, up to 1,000 bytes; links are allowed",
            min_length=1,
        )
        account: str = instagram_account_field()

    class Output(BlockSchemaOutput):
        message_id: str = SchemaField(description="ID of the message that was sent")
        recipient_id: str = SchemaField(description="The person it was sent to")

    def __init__(self):
        super().__init__(
            id="acbebc3c-c5b3-4206-9da6-51a2b68e1566",
            description=(
                "Send an Instagram direct message to somebody who messaged your "
                "account in the last 24 hours. Instagram does not let a business "
                "message anyone first; to answer a comment, use Send Instagram "
                "Private Reply."
            ),
            categories={BlockCategory.SOCIAL, BlockCategory.COMMUNICATION},
            input_schema=InstagramSendDirectMessageBlock.Input,
            output_schema=InstagramSendDirectMessageBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "recipient_id": _TEST_SENT.recipient_id,
                "text": "Happy to help! What would you like to know?",
            },
            test_output=[
                ("message_id", _TEST_SENT.message_id),
                ("recipient_id", _TEST_SENT.recipient_id),
            ],
            test_mock={"send": lambda credentials, data: _TEST_SENT},
            effect=BlockEffect.EXTERNAL,
            display_name="Send Instagram Direct Message",
        )

    @staticmethod
    async def send(credentials: InstagramCredentials, data: Input) -> SentMessage:
        return await InstagramClient(credentials).send_message(
            data.account, data.recipient_id, data.text
        )

    async def run(
        self, input_data: Input, *, credentials: InstagramCredentials, **kwargs
    ) -> BlockOutput:
        sent = await self.send(credentials, input_data)
        yield "message_id", sent.message_id
        yield "recipient_id", sent.recipient_id
