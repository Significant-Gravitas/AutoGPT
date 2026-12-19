from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)

from ._api import AsanaClient, AsanaProject, AsanaSection
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    AsanaCredentials,
    AsanaCredentialsInput,
    asana,
)
from ._oauth import AsanaScope

MAX_PROJECTS = 500
MAX_SECTIONS = 200

_TEST_PROJECT = AsanaProject(
    gid="1205000000000100",
    name="Launch plan",
    permalink_url="https://app.asana.com/0/1205000000000100",
)
_TEST_SECTION = AsanaSection(gid="1205000000000200", name="Doing")


class AsanaListProjectsBlock(Block):
    """List the projects in an Asana workspace."""

    class Input(BlockSchemaInput):
        credentials: AsanaCredentialsInput = asana.credentials_field(
            description="Your Asana connection",
            required_scopes={AsanaScope.PROJECTS_READ},
        )
        workspace_id: str = SchemaField(
            description="Workspace ID, from List Asana Workspaces"
        )
        include_archived: bool = SchemaField(
            description="Include archived projects", default=False
        )
        limit: int = SchemaField(
            description=f"Most projects to return (1-{MAX_PROJECTS})", default=100
        )

    class Output(BlockSchemaOutput):
        projects: list[AsanaProject] = SchemaField(
            description="The workspace's projects", default_factory=list
        )

    def __init__(self):
        super().__init__(
            id="dc017417-f678-4a6f-9bdc-d97843e57ba4",
            description="List the projects in an Asana workspace, with their IDs.",
            categories={BlockCategory.PRODUCTIVITY},
            input_schema=AsanaListProjectsBlock.Input,
            output_schema=AsanaListProjectsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "workspace_id": "1205000000000010",
            },
            test_output=[("projects", [_TEST_PROJECT])],
            test_mock={"list_projects": lambda *_: [_TEST_PROJECT]},
            effect=BlockEffect.READ,
        )

    @staticmethod
    async def list_projects(
        credentials: AsanaCredentials,
        workspace_id: str,
        include_archived: bool,
        limit: int,
    ) -> list[AsanaProject]:
        return await AsanaClient(credentials).list_projects(
            workspace_id, include_archived, limit
        )

    async def run(
        self, input_data: Input, *, credentials: AsanaCredentials, **kwargs
    ) -> BlockOutput:
        limit = max(1, min(input_data.limit, MAX_PROJECTS))
        yield "projects", await self.list_projects(
            credentials, input_data.workspace_id, input_data.include_archived, limit
        )


class AsanaListSectionsBlock(Block):
    """List the sections (board columns) of an Asana project."""

    class Input(BlockSchemaInput):
        credentials: AsanaCredentialsInput = asana.credentials_field(
            description="Your Asana connection",
            required_scopes={AsanaScope.PROJECTS_READ},
        )
        project_id: str = SchemaField(description="The project's ID")

    class Output(BlockSchemaOutput):
        sections: list[AsanaSection] = SchemaField(
            description="The project's sections, in order", default_factory=list
        )

    def __init__(self):
        super().__init__(
            id="2a227a70-62f3-4845-bc84-c5d193fe8d3f",
            description=(
                "List the sections of an Asana project: the columns of its board "
                "or the headings of its list."
            ),
            categories={BlockCategory.PRODUCTIVITY},
            input_schema=AsanaListSectionsBlock.Input,
            output_schema=AsanaListSectionsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "project_id": _TEST_PROJECT.gid,
            },
            test_output=[("sections", [_TEST_SECTION])],
            test_mock={
                "list_sections": lambda credentials, project_id: [_TEST_SECTION]
            },
            effect=BlockEffect.READ,
        )

    @staticmethod
    async def list_sections(
        credentials: AsanaCredentials, project_id: str
    ) -> list[AsanaSection]:
        return await AsanaClient(credentials).list_sections(project_id, MAX_SECTIONS)

    async def run(
        self, input_data: Input, *, credentials: AsanaCredentials, **kwargs
    ) -> BlockOutput:
        yield "sections", await self.list_sections(credentials, input_data.project_id)


class AsanaMoveTaskToSectionBlock(Block):
    """Move an Asana task into a section of its project."""

    class Input(BlockSchemaInput):
        credentials: AsanaCredentialsInput = asana.credentials_field(
            description="Your Asana connection",
            required_scopes={AsanaScope.TASKS_WRITE},
        )
        task_id: str = SchemaField(description="The task to move")
        section_id: str = SchemaField(
            description="The section to move it to, from List Asana Sections"
        )

    class Output(BlockSchemaOutput):
        task_id: str = SchemaField(description="The task that moved")
        section_id: str = SchemaField(description="The section it is in now")

    def __init__(self):
        super().__init__(
            id="a3916b6a-9fc5-4dde-b3f5-244d28bad6b2",
            description=(
                "Move an Asana task to another section of its project, such as "
                "another column of a board. It goes to the top of that section. "
                "Given a section of another project, Asana adds the task to that "
                "project too and keeps it in its own."
            ),
            categories={BlockCategory.PRODUCTIVITY},
            input_schema=AsanaMoveTaskToSectionBlock.Input,
            output_schema=AsanaMoveTaskToSectionBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "task_id": "1205000000000001",
                "section_id": _TEST_SECTION.gid,
            },
            test_output=[
                ("task_id", "1205000000000001"),
                ("section_id", _TEST_SECTION.gid),
            ],
            test_mock={"move": lambda credentials, section_id, task_id: None},
            effect=BlockEffect.EXTERNAL_JUDGED,
        )

    @staticmethod
    async def move(credentials: AsanaCredentials, section_id: str, task_id: str):
        await AsanaClient(credentials).add_task_to_section(section_id, task_id)

    async def run(
        self, input_data: Input, *, credentials: AsanaCredentials, **kwargs
    ) -> BlockOutput:
        await self.move(credentials, input_data.section_id, input_data.task_id)
        yield "task_id", input_data.task_id
        yield "section_id", input_data.section_id
