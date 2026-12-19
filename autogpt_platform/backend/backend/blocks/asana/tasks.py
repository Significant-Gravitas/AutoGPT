from datetime import date
from typing import Any, Optional

from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)

from ._api import AsanaClient, AsanaTask, checked_gid
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    AsanaCredentials,
    AsanaCredentialsInput,
    asana,
)
from ._oauth import AsanaScope

ASSIGNEE_HELP = (
    "Who does it: 'me', an email address, or a user ID from List Asana Users"
)

TEST_TASK = AsanaTask(
    gid="1205000000000001",
    name="Chase the venue quote",
    notes="Ask for the Friday rate.",
    due_on="2026-12-04",
    permalink_url="https://app.asana.com/0/1205000000000100/1205000000000001",
)


class AsanaCreateTaskBlock(Block):
    """Create a task in an Asana project, or in a workspace with no project."""

    class Input(BlockSchemaInput):
        credentials: AsanaCredentialsInput = asana.credentials_field(
            description="Your Asana connection",
            required_scopes={AsanaScope.TASKS_WRITE},
        )
        name: str = SchemaField(description="The task's title")
        notes: str = SchemaField(description="The task's description", default="")
        project_id: str = SchemaField(
            description="Project to add the task to, from List Asana Projects",
            default="",
        )
        section_id: str = SchemaField(
            description="Section of that project to put the task in",
            default="",
            advanced=True,
        )
        workspace_id: str = SchemaField(
            description="Workspace for a task in no project, from List Asana Workspaces",
            default="",
            advanced=True,
        )
        assignee: str = SchemaField(description=ASSIGNEE_HELP, default="")
        due_on: Optional[date] = SchemaField(
            description="The date the task is due", default=None
        )

    class Output(BlockSchemaOutput):
        task_id: str = SchemaField(description="The new task's ID")
        task: AsanaTask = SchemaField(description="The created task")
        url: str = SchemaField(description="Link to the task in Asana")

    def __init__(self):
        super().__init__(
            id="0beb1bba-8170-4f59-89ac-722b9476da2c",
            description=(
                "Create an Asana task with a title, description, assignee and due "
                "date, in a project (and section) or in a workspace. A task in no "
                "project is private to you and its assignee."
            ),
            categories={BlockCategory.PRODUCTIVITY},
            input_schema=AsanaCreateTaskBlock.Input,
            output_schema=AsanaCreateTaskBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "name": TEST_TASK.name,
                "notes": TEST_TASK.notes,
                "project_id": "1205000000000100",
                "due_on": "2026-12-04",
            },
            test_output=[
                ("task_id", TEST_TASK.gid),
                ("task", TEST_TASK),
                ("url", TEST_TASK.permalink_url),
            ],
            test_mock={
                "create": lambda credentials, fields, section_id: (TEST_TASK, "")
            },
            effect=BlockEffect.EXTERNAL_JUDGED,
        )

    @staticmethod
    async def create(
        credentials: AsanaCredentials, fields: dict[str, Any], section_id: str
    ) -> tuple[AsanaTask, str]:
        """The new task, and why it is not in the section if the move failed."""
        client = AsanaClient(credentials)
        task = await client.create_task(fields)
        if not section_id:
            return task, ""
        try:
            await client.add_task_to_section(section_id, task.gid)
        # The task exists by now, so any failure must still hand back its ID.
        except Exception as e:
            return task, str(e) or type(e).__name__
        return task, ""

    async def run(
        self, input_data: Input, *, credentials: AsanaCredentials, **kwargs
    ) -> BlockOutput:
        task, not_moved = await self.create(
            credentials, create_task_fields(input_data), input_data.section_id
        )
        yield "task_id", task.gid
        yield "task", task
        yield "url", task.permalink_url
        if not_moved:
            yield "error", (
                f"Created task {task.gid} ({task.permalink_url}), but could not put "
                f"it in section {input_data.section_id}: {not_moved.rstrip('.')}. "
                "Move it there in Asana; running this block again makes a second task."
            )


def create_task_fields(data: AsanaCreateTaskBlock.Input) -> dict[str, Any]:
    """The create-task request: Asana needs a project or a workspace."""
    if not data.project_id and not data.workspace_id:
        raise ValueError("Give a project ID or a workspace ID for the new task.")
    if data.section_id and not data.project_id:
        raise ValueError("A section belongs to a project: give its project ID too.")
    if data.section_id:
        # The move into the section comes after the create, so check its ID first.
        checked_gid(data.section_id)
    fields = task_fields(data.name, data.notes, data.assignee, data.due_on)
    if data.project_id:
        fields["projects"] = [data.project_id]
    else:
        fields["workspace"] = data.workspace_id
    return fields


def task_fields(
    name: str, notes: str, assignee: str, due_on: date | None
) -> dict[str, Any]:
    fields: dict[str, Any] = {"name": name}
    if notes:
        fields["notes"] = notes
    if assignee:
        fields["assignee"] = assignee
    if due_on:
        fields["due_on"] = due_on.isoformat()
    return fields


class AsanaGetTaskBlock(Block):
    """Read one Asana task."""

    class Input(BlockSchemaInput):
        credentials: AsanaCredentialsInput = asana.credentials_field(
            description="Your Asana connection",
            required_scopes={AsanaScope.TASKS_READ},
        )
        task_id: str = SchemaField(description="The task's ID")

    class Output(BlockSchemaOutput):
        task: AsanaTask = SchemaField(description="The task")

    def __init__(self):
        super().__init__(
            id="d040c656-a899-4edd-9be6-1b9c1f716186",
            description=(
                "Get an Asana task: its title, description, assignee, due date, "
                "projects, parent and whether it is done."
            ),
            categories={BlockCategory.PRODUCTIVITY},
            input_schema=AsanaGetTaskBlock.Input,
            output_schema=AsanaGetTaskBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "task_id": TEST_TASK.gid,
            },
            test_output=[("task", TEST_TASK)],
            test_mock={"get": lambda credentials, task_id: TEST_TASK},
            effect=BlockEffect.READ,
        )

    @staticmethod
    async def get(credentials: AsanaCredentials, task_id: str) -> AsanaTask:
        return await AsanaClient(credentials).get_task(task_id)

    async def run(
        self, input_data: Input, *, credentials: AsanaCredentials, **kwargs
    ) -> BlockOutput:
        yield "task", await self.get(credentials, input_data.task_id)


class AsanaUpdateTaskBlock(Block):
    """Change an Asana task's title, description, assignee or due date."""

    class Input(BlockSchemaInput):
        credentials: AsanaCredentialsInput = asana.credentials_field(
            description="Your Asana connection",
            required_scopes={AsanaScope.TASKS_WRITE},
        )
        task_id: str = SchemaField(description="The task's ID")
        name: str = SchemaField(description="New title; blank keeps it", default="")
        notes: str = SchemaField(
            description="New description; blank keeps it", default=""
        )
        assignee: str = SchemaField(
            description=f"{ASSIGNEE_HELP}; blank keeps it", default=""
        )
        due_on: Optional[date] = SchemaField(
            description="New due date; blank keeps it", default=None
        )
        unassign: bool = SchemaField(
            description="Remove the assignee", default=False, advanced=True
        )
        clear_due_date: bool = SchemaField(
            description="Remove the due date, and the start date if the task has one",
            default=False,
            advanced=True,
        )

    class Output(BlockSchemaOutput):
        task: AsanaTask = SchemaField(description="The task as it is now")

    def __init__(self):
        super().__init__(
            id="df593d04-ca54-4735-8c9f-6fb814fd63a9",
            description=(
                "Update an Asana task's title, description, assignee or due date, "
                "leaving the fields you leave blank as they are."
            ),
            categories={BlockCategory.PRODUCTIVITY},
            input_schema=AsanaUpdateTaskBlock.Input,
            output_schema=AsanaUpdateTaskBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "task_id": TEST_TASK.gid,
                "assignee": "me",
            },
            test_output=[("task", TEST_TASK)],
            test_mock={"update": lambda credentials, task_id, fields: TEST_TASK},
            effect=BlockEffect.EXTERNAL_JUDGED,
        )

    @staticmethod
    async def update(
        credentials: AsanaCredentials, task_id: str, fields: dict[str, Any]
    ) -> AsanaTask:
        return await AsanaClient(credentials).update_task(task_id, fields)

    async def run(
        self, input_data: Input, *, credentials: AsanaCredentials, **kwargs
    ) -> BlockOutput:
        fields = update_task_fields(input_data)
        yield "task", await self.update(credentials, input_data.task_id, fields)


def update_task_fields(data: AsanaUpdateTaskBlock.Input) -> dict[str, Any]:
    if data.unassign and data.assignee:
        raise ValueError("Give an assignee or ask to unassign, not both.")
    if data.clear_due_date and data.due_on:
        raise ValueError("Give a due date or ask to clear it, not both.")
    fields = task_fields(data.name, data.notes, data.assignee, data.due_on)
    if not data.name:
        del fields["name"]
    if data.unassign:
        fields["assignee"] = None
    if data.clear_due_date:
        fields["due_on"] = None
    if not fields:
        raise ValueError("Nothing to change: give at least one new value.")
    return fields


class AsanaCompleteTaskBlock(Block):
    """Mark an Asana task done, or reopen it."""

    class Input(BlockSchemaInput):
        credentials: AsanaCredentialsInput = asana.credentials_field(
            description="Your Asana connection",
            required_scopes={AsanaScope.TASKS_WRITE},
        )
        task_id: str = SchemaField(description="The task's ID")
        completed: bool = SchemaField(
            description="Mark the task done; turn off to reopen it", default=True
        )

    class Output(BlockSchemaOutput):
        task: AsanaTask = SchemaField(description="The task as it is now")

    def __init__(self):
        super().__init__(
            id="0cccfdd5-08e9-4f7f-9498-bc039f56102c",
            description="Mark an Asana task complete, or reopen a completed one.",
            categories={BlockCategory.PRODUCTIVITY},
            input_schema=AsanaCompleteTaskBlock.Input,
            output_schema=AsanaCompleteTaskBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "task_id": TEST_TASK.gid,
            },
            test_output=[("task", TEST_TASK)],
            test_mock={"complete": lambda credentials, task_id, completed: TEST_TASK},
            effect=BlockEffect.EXTERNAL_JUDGED,
        )

    @staticmethod
    async def complete(
        credentials: AsanaCredentials, task_id: str, completed: bool
    ) -> AsanaTask:
        return await AsanaClient(credentials).update_task(
            task_id, {"completed": completed}
        )

    async def run(
        self, input_data: Input, *, credentials: AsanaCredentials, **kwargs
    ) -> BlockOutput:
        yield "task", await self.complete(
            credentials, input_data.task_id, input_data.completed
        )


class AsanaCreateSubtaskBlock(Block):
    """Add a subtask under an Asana task."""

    class Input(BlockSchemaInput):
        credentials: AsanaCredentialsInput = asana.credentials_field(
            description="Your Asana connection",
            required_scopes={AsanaScope.TASKS_WRITE},
        )
        parent_task_id: str = SchemaField(description="The task to add it under")
        name: str = SchemaField(description="The subtask's title")
        notes: str = SchemaField(description="The subtask's description", default="")
        assignee: str = SchemaField(description=ASSIGNEE_HELP, default="")
        due_on: Optional[date] = SchemaField(
            description="The date the subtask is due", default=None
        )

    class Output(BlockSchemaOutput):
        subtask_id: str = SchemaField(description="The new subtask's ID")
        subtask: AsanaTask = SchemaField(description="The created subtask")

    def __init__(self):
        super().__init__(
            id="4202e416-9912-4eba-8dfd-2217650ddae6",
            description=(
                "Create a subtask under an Asana task, with a title, description, "
                "assignee and due date."
            ),
            categories={BlockCategory.PRODUCTIVITY},
            input_schema=AsanaCreateSubtaskBlock.Input,
            output_schema=AsanaCreateSubtaskBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "parent_task_id": "1205000000000002",
                "name": TEST_TASK.name,
            },
            test_output=[("subtask_id", TEST_TASK.gid), ("subtask", TEST_TASK)],
            test_mock={"create": lambda credentials, parent_id, fields: TEST_TASK},
            effect=BlockEffect.EXTERNAL_JUDGED,
        )

    @staticmethod
    async def create(
        credentials: AsanaCredentials, parent_id: str, fields: dict[str, Any]
    ) -> AsanaTask:
        return await AsanaClient(credentials).create_subtask(parent_id, fields)

    async def run(
        self, input_data: Input, *, credentials: AsanaCredentials, **kwargs
    ) -> BlockOutput:
        fields = task_fields(
            input_data.name, input_data.notes, input_data.assignee, input_data.due_on
        )
        subtask = await self.create(credentials, input_data.parent_task_id, fields)
        yield "subtask_id", subtask.gid
        yield "subtask", subtask
