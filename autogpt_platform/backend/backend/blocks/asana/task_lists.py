from enum import Enum

from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)

from ._api import PAGE_SIZE, AsanaClient, AsanaTask
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    AsanaCredentials,
    AsanaCredentialsInput,
    asana,
)
from ._oauth import AsanaScope
from .tasks import TEST_TASK

MAX_TASKS = 500


class AsanaSortBy(str, Enum):
    MODIFIED_AT = "modified_at"
    DUE_DATE = "due_date"
    CREATED_AT = "created_at"
    COMPLETED_AT = "completed_at"
    RELEVANCE = "relevance"


class AsanaListTasksBlock(Block):
    """List the tasks in a project or section, or a person's tasks."""

    class Input(BlockSchemaInput):
        credentials: AsanaCredentialsInput = asana.credentials_field(
            description="Your Asana connection",
            required_scopes={AsanaScope.TASKS_READ},
        )
        project_id: str = SchemaField(
            description="List this project's tasks", default=""
        )
        section_id: str = SchemaField(
            description="List this section's tasks instead", default=""
        )
        assignee: str = SchemaField(
            description="Or list this person's tasks: 'me' or a user ID", default=""
        )
        workspace_id: str = SchemaField(
            description="The workspace, when listing a person's tasks", default=""
        )
        include_completed: bool = SchemaField(
            description="Include completed tasks", default=False
        )
        limit: int = SchemaField(
            description=f"Most tasks to return (1-{MAX_TASKS})", default=50
        )

    class Output(BlockSchemaOutput):
        tasks: list[AsanaTask] = SchemaField(
            description="The tasks", default_factory=list
        )

    def __init__(self):
        super().__init__(
            id="d271bb47-c114-456e-8e22-67422bcec978",
            description=(
                "List the open tasks in an Asana project or section, or the tasks "
                "assigned to someone in a workspace. Works on every Asana plan."
            ),
            categories={BlockCategory.PRODUCTIVITY},
            input_schema=AsanaListTasksBlock.Input,
            output_schema=AsanaListTasksBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "project_id": "1205000000000100",
            },
            test_output=[("tasks", [TEST_TASK])],
            test_mock={"list_tasks": lambda credentials, data, limit: [TEST_TASK]},
            effect=BlockEffect.READ,
        )

    @staticmethod
    async def list_tasks(
        credentials: AsanaCredentials, data: Input, limit: int
    ) -> list[AsanaTask]:
        return await AsanaClient(credentials).list_tasks(
            project_id=data.project_id,
            section_id=data.section_id,
            assignee=data.assignee,
            workspace_id=data.workspace_id,
            include_completed=data.include_completed,
            limit=limit,
        )

    async def run(
        self, input_data: Input, *, credentials: AsanaCredentials, **kwargs
    ) -> BlockOutput:
        place = input_data.project_id or input_data.section_id
        if input_data.assignee and not place and not input_data.workspace_id:
            raise ValueError(
                "Listing a person's tasks needs a workspace ID too, from List Asana "
                "Workspaces."
            )
        if not (place or (input_data.assignee and input_data.workspace_id)):
            raise ValueError(
                "Give a project ID, a section ID, or an assignee and a workspace ID."
            )
        limit = max(1, min(input_data.limit, MAX_TASKS))
        yield "tasks", await self.list_tasks(credentials, input_data, limit)


class AsanaSearchTasksBlock(Block):
    """Search a workspace's tasks by text, assignee, project or section."""

    class Input(BlockSchemaInput):
        credentials: AsanaCredentialsInput = asana.credentials_field(
            description="Your Asana connection",
            required_scopes={AsanaScope.TASKS_READ},
        )
        workspace_id: str = SchemaField(
            description="Workspace to search, from List Asana Workspaces"
        )
        text: str = SchemaField(
            description="Words to find in task titles and descriptions", default=""
        )
        assignee: str = SchemaField(
            description="Only tasks assigned to this person: 'me' or a user ID",
            default="",
        )
        project_id: str = SchemaField(
            description="Only tasks in this project", default=""
        )
        section_id: str = SchemaField(
            description="Only tasks in this section", default="", advanced=True
        )
        include_completed: bool = SchemaField(
            description="Include completed tasks", default=False
        )
        sort_by: AsanaSortBy = SchemaField(
            description="What to order the results by, latest first",
            default=AsanaSortBy.MODIFIED_AT,
            advanced=True,
        )
        limit: int = SchemaField(
            description=f"Most tasks to return (1-{PAGE_SIZE})", default=20
        )

    class Output(BlockSchemaOutput):
        tasks: list[AsanaTask] = SchemaField(
            description="Matching tasks", default_factory=list
        )

    def __init__(self):
        super().__init__(
            id="1df5f7d0-dad1-406c-8e51-da8e83567f6e",
            description=(
                "Search an Asana workspace's tasks by text, assignee, project or "
                "section. Asana allows search on paid plans only."
            ),
            categories={BlockCategory.PRODUCTIVITY, BlockCategory.SEARCH},
            input_schema=AsanaSearchTasksBlock.Input,
            output_schema=AsanaSearchTasksBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "workspace_id": "1205000000000010",
                "text": "venue",
            },
            test_output=[("tasks", [TEST_TASK])],
            test_mock={
                "search": lambda credentials, workspace_id, filters, limit: [TEST_TASK]
            },
            effect=BlockEffect.READ,
        )

    @staticmethod
    async def search(
        credentials: AsanaCredentials,
        workspace_id: str,
        filters: dict[str, str],
        limit: int,
    ) -> list[AsanaTask]:
        return await AsanaClient(credentials).search_tasks(workspace_id, filters, limit)

    async def run(
        self, input_data: Input, *, credentials: AsanaCredentials, **kwargs
    ) -> BlockOutput:
        limit = max(1, min(input_data.limit, PAGE_SIZE))
        yield "tasks", await self.search(
            credentials, input_data.workspace_id, search_filters(input_data), limit
        )


def search_filters(data: AsanaSearchTasksBlock.Input) -> dict[str, str]:
    """Asana's search query parameters for the filters that were given."""
    filters = {
        "text": data.text,
        "assignee.any": data.assignee,
        # Given both, Asana returns the project's tasks as well as the section's.
        "projects.any": "" if data.section_id else data.project_id,
        "sections.any": data.section_id,
        "sort_by": data.sort_by.value,
    }
    if not data.include_completed:
        filters["completed"] = "false"
    return {key: value for key, value in filters.items() if value}


class AsanaListSubtasksBlock(Block):
    """List the subtasks of an Asana task."""

    class Input(BlockSchemaInput):
        credentials: AsanaCredentialsInput = asana.credentials_field(
            description="Your Asana connection",
            required_scopes={AsanaScope.TASKS_READ},
        )
        task_id: str = SchemaField(description="The parent task's ID")
        limit: int = SchemaField(
            description=f"Most subtasks to return (1-{MAX_TASKS})", default=50
        )

    class Output(BlockSchemaOutput):
        subtasks: list[AsanaTask] = SchemaField(
            description="The task's subtasks", default_factory=list
        )

    def __init__(self):
        super().__init__(
            id="ada4f5a8-4deb-47e1-bb73-3699f277f820",
            description="List the subtasks of an Asana task, done or not.",
            categories={BlockCategory.PRODUCTIVITY},
            input_schema=AsanaListSubtasksBlock.Input,
            output_schema=AsanaListSubtasksBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "task_id": "1205000000000002",
            },
            test_output=[("subtasks", [TEST_TASK])],
            test_mock={
                "list_subtasks": lambda credentials, task_id, limit: [TEST_TASK]
            },
            effect=BlockEffect.READ,
        )

    @staticmethod
    async def list_subtasks(
        credentials: AsanaCredentials, task_id: str, limit: int
    ) -> list[AsanaTask]:
        return await AsanaClient(credentials).list_subtasks(task_id, limit)

    async def run(
        self, input_data: Input, *, credentials: AsanaCredentials, **kwargs
    ) -> BlockOutput:
        limit = max(1, min(input_data.limit, MAX_TASKS))
        yield "subtasks", await self.list_subtasks(
            credentials, input_data.task_id, limit
        )
