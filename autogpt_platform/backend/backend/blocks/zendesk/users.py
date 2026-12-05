from backend.blocks.zendesk._api import ZendeskClient, ZendeskUser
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

_TEST_USER = ZendeskUser(
    id=20978392, name="Jo Rivera", email="jo@example.com", role="end-user"
)


class ZendeskGetUserBlock(Block):
    """Look up a Zendesk user, such as a ticket's requester."""

    class Input(BlockSchemaInput):
        credentials: ZendeskCredentialsInput = zendesk.credentials_field(
            description=CREDENTIALS_DESCRIPTION
        )
        user_id: int = SchemaField(
            description="The user's id, e.g. a ticket's requester_id or assignee_id"
        )

    class Output(BlockSchemaOutput):
        user: ZendeskUser = SchemaField(description="The user")

    def __init__(self):
        super().__init__(
            id="f9c4a163-f1cc-4477-8b23-126b80d61edc",
            description=(
                "Get a Zendesk user by id, such as the customer who asked for a "
                "ticket: name, email, role, organization and time zone."
            ),
            categories={BlockCategory.CRM},
            input_schema=ZendeskGetUserBlock.Input,
            output_schema=ZendeskGetUserBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT, "user_id": 20978392},
            test_output=[("user", _TEST_USER)],
            test_mock={"get_user": lambda credentials, user_id: _TEST_USER},
            effect=BlockEffect.READ,
        )

    @staticmethod
    async def get_user(credentials: ZendeskCredentials, user_id: int) -> ZendeskUser:
        return await ZendeskClient(credentials).get_user(user_id)

    async def run(
        self, input_data: Input, *, credentials: ZendeskCredentials, **kwargs
    ) -> BlockOutput:
        yield "user", await self.get_user(credentials, input_data.user_id)
