from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)

from ._api import AsanaClient, AsanaUser, AsanaWorkspace
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    AsanaCredentials,
    AsanaCredentialsInput,
    asana,
)
from ._oauth import AsanaScope

MAX_WORKSPACES = 100
MAX_USERS = 2000

_TEST_WORKSPACE = AsanaWorkspace(
    gid="1205000000000010", name="Sleepy Cat Studio", is_organization=True
)
_TEST_USER = AsanaUser(
    gid="1205000000000020", name="Robin Example", email="robin@example.com"
)


class AsanaListWorkspacesBlock(Block):
    """List the Asana workspaces this connection can reach."""

    class Input(BlockSchemaInput):
        credentials: AsanaCredentialsInput = asana.credentials_field(
            description="Your Asana connection",
            required_scopes={AsanaScope.WORKSPACES_READ},
        )

    class Output(BlockSchemaOutput):
        workspaces: list[AsanaWorkspace] = SchemaField(
            description="Workspaces and organizations", default_factory=list
        )

    def __init__(self):
        super().__init__(
            id="4a8d9b70-fea1-42b5-93d1-2463e3f105de",
            description=(
                "List the Asana workspaces and organizations you belong to, with "
                "the IDs the other Asana blocks ask for."
            ),
            categories={BlockCategory.PRODUCTIVITY},
            input_schema=AsanaListWorkspacesBlock.Input,
            output_schema=AsanaListWorkspacesBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={"credentials": TEST_CREDENTIALS_INPUT},
            test_output=[("workspaces", [_TEST_WORKSPACE])],
            test_mock={"list_workspaces": lambda credentials: [_TEST_WORKSPACE]},
            effect=BlockEffect.READ,
        )

    @staticmethod
    async def list_workspaces(credentials: AsanaCredentials) -> list[AsanaWorkspace]:
        return await AsanaClient(credentials).list_workspaces(MAX_WORKSPACES)

    async def run(
        self, input_data: Input, *, credentials: AsanaCredentials, **kwargs
    ) -> BlockOutput:
        yield "workspaces", await self.list_workspaces(credentials)


class AsanaListUsersBlock(Block):
    """List the people in an Asana workspace, to assign tasks to."""

    class Input(BlockSchemaInput):
        credentials: AsanaCredentialsInput = asana.credentials_field(
            description="Your Asana connection",
            required_scopes={AsanaScope.USERS_READ},
        )
        workspace_id: str = SchemaField(
            description="Workspace ID, from List Asana Workspaces"
        )
        limit: int = SchemaField(
            description=f"Most people to return (1-{MAX_USERS})", default=200
        )

    class Output(BlockSchemaOutput):
        users: list[AsanaUser] = SchemaField(
            description="The workspace's people, alphabetically", default_factory=list
        )

    def __init__(self):
        super().__init__(
            id="3198bea3-47a5-4767-9858-d68c0ceffb4a",
            description=(
                "List the people in an Asana workspace with their user IDs and "
                "emails, for choosing who a task is assigned to."
            ),
            categories={BlockCategory.PRODUCTIVITY},
            input_schema=AsanaListUsersBlock.Input,
            output_schema=AsanaListUsersBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "workspace_id": _TEST_WORKSPACE.gid,
            },
            test_output=[("users", [_TEST_USER])],
            test_mock={
                "list_users": lambda credentials, workspace_id, limit: [_TEST_USER]
            },
            effect=BlockEffect.READ,
        )

    @staticmethod
    async def list_users(
        credentials: AsanaCredentials, workspace_id: str, limit: int
    ) -> list[AsanaUser]:
        return await AsanaClient(credentials).list_users(workspace_id, limit)

    async def run(
        self, input_data: Input, *, credentials: AsanaCredentials, **kwargs
    ) -> BlockOutput:
        limit = max(1, min(input_data.limit, MAX_USERS))
        yield "users", await self.list_users(
            credentials, input_data.workspace_id, limit
        )
