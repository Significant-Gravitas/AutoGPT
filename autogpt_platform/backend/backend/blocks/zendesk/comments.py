from backend.blocks.zendesk._api import ZendeskClient, ZendeskTicket
from backend.blocks.zendesk._config import (
    CREDENTIALS_DESCRIPTION,
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    ZendeskCredentials,
    ZendeskCredentialsInput,
    zendesk,
)
from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)

_TEST_TICKET = ZendeskTicket(id=35436, subject="Double charge", status="open")


# Defined first because both classes bind it as their mockable ``comment``.
async def add_comment(
    credentials: ZendeskCredentials, ticket_id: int, body: str, public: bool
) -> ZendeskTicket:
    return await ZendeskClient(credentials).add_comment(ticket_id, body, public=public)


# A public reply and an internal note are two blocks because their effects
# differ: one reaches the customer, the other stays inside the team.
class ZendeskReplyToTicketBlock(Block):
    """Send the requester a public reply on a Zendesk ticket."""

    class Input(BlockSchemaInput):
        credentials: ZendeskCredentialsInput = zendesk.credentials_field(
            description=CREDENTIALS_DESCRIPTION
        )
        ticket_id: int = SchemaField(description="The ticket's number")
        body: str = SchemaField(description="The reply the requester reads")

    class Output(BlockSchemaOutput):
        ticket: ZendeskTicket = SchemaField(description="The ticket after the reply")

    def __init__(self):
        super().__init__(
            id="6adb06b7-6ac7-4257-995e-e4d484209c08",
            description=(
                "Post a public reply on a Zendesk ticket. The requester sees it, "
                "and the account's triggers may email it to them."
            ),
            categories={BlockCategory.COMMUNICATION, BlockCategory.ISSUE_TRACKING},
            input_schema=ZendeskReplyToTicketBlock.Input,
            output_schema=ZendeskReplyToTicketBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "ticket_id": 35436,
                "body": "We have refunded the second charge.",
            },
            test_output=[("ticket", _TEST_TICKET)],
            test_mock={
                "comment": lambda credentials, ticket_id, body, public: _TEST_TICKET
            },
            is_irreversible_action=True,
            effect=BlockEffect.EXTERNAL,
        )

    comment = staticmethod(add_comment)

    async def run(
        self, input_data: Input, *, credentials: ZendeskCredentials, **kwargs
    ) -> BlockOutput:
        yield "ticket", await self.comment(
            credentials, input_data.ticket_id, input_data.body, True
        )


class ZendeskAddInternalNoteBlock(Block):
    """Add a note to a Zendesk ticket that only agents see."""

    class Input(BlockSchemaInput):
        credentials: ZendeskCredentialsInput = zendesk.credentials_field(
            description=CREDENTIALS_DESCRIPTION
        )
        ticket_id: int = SchemaField(description="The ticket's number")
        body: str = SchemaField(description="The note, for Zendesk agents only")

    class Output(BlockSchemaOutput):
        ticket: ZendeskTicket = SchemaField(description="The ticket after the note")

    def __init__(self):
        super().__init__(
            id="98a4bc18-feb3-43a9-bec2-8342a610afa5",
            description=(
                "Add an internal note to a Zendesk ticket: Zendesk agents see it, the "
                "requester does not."
            ),
            categories={BlockCategory.COMMUNICATION, BlockCategory.ISSUE_TRACKING},
            input_schema=ZendeskAddInternalNoteBlock.Input,
            output_schema=ZendeskAddInternalNoteBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "ticket_id": 35436,
                "body": "Refund approved by finance.",
            },
            test_output=[("ticket", _TEST_TICKET)],
            test_mock={
                "comment": lambda credentials, ticket_id, body, public: _TEST_TICKET
            },
            effect=BlockEffect.EXTERNAL_JUDGED,
        )

    comment = staticmethod(add_comment)

    async def run(
        self, input_data: Input, *, credentials: ZendeskCredentials, **kwargs
    ) -> BlockOutput:
        yield "ticket", await self.comment(
            credentials, input_data.ticket_id, input_data.body, False
        )
