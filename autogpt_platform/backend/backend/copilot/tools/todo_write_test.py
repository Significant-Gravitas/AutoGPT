"""Tests for TodoWriteTool."""

import pytest

from backend.copilot.model import ChatSession
from backend.copilot.tools.models import ErrorResponse, TodoItem, TodoWriteResponse
from backend.copilot.tools.todo_write import TodoWriteTool


@pytest.fixture()
def tool() -> TodoWriteTool:
    return TodoWriteTool()


@pytest.fixture()
def session() -> ChatSession:
    return ChatSession.new(user_id="test-user", dry_run=False)


@pytest.mark.asyncio
async def test_valid_todo_list(tool: TodoWriteTool, session: ChatSession):
    result = await tool._execute(
        user_id=None,
        session=session,
        todos=[
            {
                "content": "Write tests",
                "activeForm": "Writing tests",
                "status": "pending",
            },
            {
                "content": "Ship PR",
                "activeForm": "Shipping PR",
                "status": "in_progress",
            },
        ],
    )

    assert isinstance(result, TodoWriteResponse)
    assert result.session_id == session.session_id
    assert len(result.todos) == 2
    assert result.todos[0] == TodoItem(
        content="Write tests",
        activeForm="Writing tests",
        status="pending",
    )
    assert result.todos[1].status == "in_progress"


@pytest.mark.asyncio
async def test_default_status_is_pending(tool: TodoWriteTool, session: ChatSession):
    result = await tool._execute(
        user_id=None,
        session=session,
        todos=[{"content": "Write tests", "activeForm": "Writing tests"}],
    )

    assert isinstance(result, TodoWriteResponse)
    assert result.todos[0].status == "pending"


@pytest.mark.asyncio
async def test_missing_todos_returns_error(tool: TodoWriteTool, session: ChatSession):
    result = await tool._execute(user_id=None, session=session)

    assert isinstance(result, ErrorResponse)
    assert "todos" in result.message.lower()


@pytest.mark.asyncio
async def test_non_list_todos_returns_error(tool: TodoWriteTool, session: ChatSession):
    result = await tool._execute(user_id=None, session=session, todos="not a list")

    assert isinstance(result, ErrorResponse)


@pytest.mark.asyncio
async def test_invalid_item_returns_error(tool: TodoWriteTool, session: ChatSession):
    # Missing required `activeForm` field.
    result = await tool._execute(
        user_id=None,
        session=session,
        todos=[{"content": "Missing active form"}],
    )

    assert isinstance(result, ErrorResponse)


@pytest.mark.asyncio
async def test_multiple_in_progress_rejected(tool: TodoWriteTool, session: ChatSession):
    """Exactly one item should be in_progress at a time — SDK parity rule."""
    result = await tool._execute(
        user_id=None,
        session=session,
        todos=[
            {
                "content": "A",
                "activeForm": "Doing A",
                "status": "in_progress",
            },
            {
                "content": "B",
                "activeForm": "Doing B",
                "status": "in_progress",
            },
        ],
    )

    assert isinstance(result, ErrorResponse)
    assert "in_progress" in result.message


def test_openai_schema_shape(tool: TodoWriteTool):
    schema = tool.as_openai_tool()
    assert schema["type"] == "function"
    assert schema["function"]["name"] == "TodoWrite"
    params = schema["function"]["parameters"]
    assert params["required"] == ["todos"]
    items = params["properties"]["todos"]["items"]
    assert items["required"] == ["content", "activeForm"]
    assert items["properties"]["status"]["enum"] == [
        "pending",
        "in_progress",
        "completed",
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("tasks_on", [True, False], ids=["tasks on", "tasks off"])
async def test_a_step_named_with_a_short_form_is_pointed_out_only_with_tasks_on(
    tool: TodoWriteTool, session: ChatSession, mocker, tasks_on: bool
):
    """With tasks on, the answer names the step to write out in full, so a
    task listed and finished in this turn shows it in plain words; with
    tasks off the answer is as it was."""
    from unittest.mock import AsyncMock

    from backend.copilot.tasks import todo_note

    mocker.patch.object(todo_note, "tasks_enabled", AsyncMock(return_value=tasks_on))

    result = await tool._execute(
        user_id=session.user_id,
        session=session,
        todos=[
            {
                "content": "Draft the PM brief",
                "activeForm": "Drafting the PM brief",
                "status": "in_progress",
            }
        ],
    )

    assert isinstance(result, TodoWriteResponse)
    if tasks_on:
        assert result.message.startswith("Task list updated. Plain words: ")
        assert 'step 1 ("Draft the PM brief") uses PM' in result.message
    else:
        assert result.message == "Task list updated."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "turn_user, metadata",
    [("guest-1", {}), ("test-user", {"team_expert": True})],
    ids=["another participant's turn", "a team's expert's chat"],
)
async def test_no_note_is_asked_for_in_a_turn_that_keeps_no_tasks(
    tool: TodoWriteTool, session: ChatSession, mocker, turn_user, metadata
):
    """A task is its creator's own, and a team's chat keeps none: the answer
    is as it was, and the switch is not even read."""
    from unittest.mock import AsyncMock

    from backend.copilot.tasks import todo_note

    switch = mocker.patch.object(
        todo_note, "tasks_enabled", AsyncMock(return_value=True)
    )
    session.metadata = session.metadata.model_copy(update=metadata)

    result = await tool._execute(
        user_id=turn_user,
        session=session,
        todos=[
            {
                "content": "Draft the PM brief",
                "activeForm": "Drafting the PM brief",
                "status": "in_progress",
            }
        ],
    )

    assert isinstance(result, TodoWriteResponse)
    assert result.message == "Task list updated."
    switch.assert_not_awaited()
