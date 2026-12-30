"""A task starts during the reply, from the turn's stream (pure: the start
itself and the flag are stubbed)."""

import asyncio
import json
import logging
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from prisma.enums import ExpertTaskOrigin
from pytest_mock import MockerFixture

from backend.copilot.executor.utils import CoPilotExecutionEntry
from backend.copilot.model import ONBOARDING_INTERVIEW_KIND, ChatSession
from backend.copilot.response_model import (
    StreamTextDelta,
    StreamToolInputAvailable,
    StreamToolOutputAvailable,
)
from backend.copilot.tasks import early, given, start
from backend.copilot.tasks.chat_rows_fixtures import (
    assistant_row,
    setup_answer,
    user_row,
)
from backend.copilot.tasks.early import EarlyTaskStart
from backend.copilot.tasks.signals import TaskSignal, turn_ref
from backend.data.expert_task_models import ExpertTaskStep

_TODOS = {
    "todos": [
        {"content": "Find flights", "status": "in_progress", "activeForm": "Finding"},
        {"content": "Book the hotel", "status": "pending", "activeForm": "Booking"},
    ]
}
_CLI_TODO_ANSWER = "Todos have been modified successfully."


@pytest.fixture
def spawned(mocker: MockerFixture) -> list[asyncio.Task]:
    """Every background task the watch spawns, the flag read first."""
    tasks: list[asyncio.Task] = []

    def spawn(coro: Any, *, name: str) -> asyncio.Task:
        task = asyncio.ensure_future(coro)
        tasks.append(task)
        return task

    mocker.patch.object(early, "spawn_background_task", side_effect=spawn)
    return tasks


@pytest.fixture(autouse=True)
def may_be_on(mocker: MockerFixture) -> MagicMock:
    return mocker.patch.object(early, "tasks_may_be_on", return_value=True)


@pytest.fixture
def flag(mocker: MockerFixture) -> AsyncMock:
    return mocker.patch.object(early, "tasks_enabled", AsyncMock(return_value=True))


@pytest.fixture
def started(mocker: MockerFixture) -> AsyncMock:
    return mocker.patch.object(early, "start_for_signal", AsyncMock(return_value=None))


@pytest.fixture(autouse=True)
def tasks_db(mocker: MockerFixture) -> MagicMock:
    """The chat's open tasks (none) and the writes a to-do list's ticks make."""
    db = MagicMock()
    db.list_chat_tasks = AsyncMock(return_value=[])
    db.update_expert_task = AsyncMock(return_value=None)
    db.get_expert_task = AsyncMock(return_value=None)
    mocker.patch.object(early, "expert_tasks_db", return_value=db)
    return db


def _entry(**changes: Any) -> CoPilotExecutionEntry:
    return CoPilotExecutionEntry.model_validate(
        {
            "session_id": "chat-1",
            "turn_id": "turn-1",
            "user_id": "user-1",
            "message": "Plan my trip",
        }
        | changes
    )


def _session(*rows: Any, **changes: Any) -> ChatSession:
    session = ChatSession.new("user-1", dry_run=False, session_id="chat-1", **changes)
    session.messages = list(rows) or [
        user_row(0, "Hello"),
        assistant_row(1, "Hi."),
        user_row(2, "Plan my trip"),
    ]
    return session


def _watch(**changes: Any) -> EarlyTaskStart:
    watch = EarlyTaskStart.for_turn(_entry(**changes), _session())
    assert watch is not None
    return watch


def _todo_input(call_id: str = "call-todo") -> StreamToolInputAvailable:
    return StreamToolInputAvailable(
        toolCallId=call_id, toolName="TodoWrite", input=_TODOS
    )


def _output(
    call_id: str, name: str | None, output: str | dict, *, success: bool = True
) -> StreamToolOutputAvailable:
    return StreamToolOutputAvailable(
        toolCallId=call_id, toolName=name, output=output, success=success
    )


def _handoff(call_id: str, child: str, tool: str = "handoff_to_expert") -> list:
    status = "transferred" if tool == "handoff_to_expert" else "running"
    return [
        StreamToolInputAvailable(
            toolCallId=call_id, toolName=tool, input={"prompt": "Write the report"}
        ),
        _output(
            call_id,
            tool,
            json.dumps(
                {"type": "mcp_tool_output", "status": status, "sub_session_id": child}
            ),
        ),
    ]


async def _settle(spawned: list[asyncio.Task]) -> None:
    await asyncio.gather(*spawned)


def _signals(started: AsyncMock) -> list[TaskSignal]:
    return [signal for call in started.await_args_list for signal in call.args[1]]


async def test_a_to_do_list_starts_one_task_from_its_input_keyed_by_the_turn(
    spawned, flag, started
):
    watch = _watch()

    watch.observe(_todo_input())
    watch.observe(_output("call-todo", "TodoWrite", _CLI_TODO_ANSWER))
    await _settle(spawned)

    started.assert_awaited_once()
    read, [signal] = started.await_args.args
    assert started.await_args.kwargs == {"turn_id": "turn-1", "open_tasks": []}
    assert signal.origin == ExpertTaskOrigin.TODO_LIST
    assert signal.steps == [
        ExpertTaskStep(name="Find flights", state="doing"),
        ExpertTaskStep(name="Book the hotel", state="todo"),
    ]
    # Every row saved before the turn is read; the turn's own come after.
    assert (read.fresh_from, read.last_sequence, signal.sequence) == (3, 2, 3)
    assert [row.content for row in read.rows] == ["Plan my trip"]
    assert (read.session.session_id, read.session.user_id) == ("chat-1", "user-1")
    # start._create_task keys the task by the turn, as the keeper does.
    assert turn_ref("turn-1") == "turn:turn-1"


_WAITS = {
    "approval": (
        _output(
            "call-send",
            "send_email",
            json.dumps(
                {
                    "type": "approval_required",
                    "tool_name": "send_email",
                    "review_id": "review-1",
                }
            ),
        ),
        ExpertTaskOrigin.WAITING,
    ),
    "approval held by an outside tool, which reads as an error to the SDK": (
        _output(
            "call-mcp",
            "notion_create_page",
            json.dumps({"type": "approval_required", "review_id": "review-2"}),
            success=False,
        ),
        ExpertTaskOrigin.WAITING,
    ),
    "question": (
        _output(
            "call-q",
            "ask_question",
            json.dumps({"type": "agent_builder_clarification_needed"}),
        ),
        ExpertTaskOrigin.WAITING,
    ),
    "sign-in": (
        _output(
            "call-run",
            "run_agent",
            json.dumps({"type": "need_login", "message": "Please sign in"}),
            success=False,
        ),
        ExpertTaskOrigin.WAITING,
    ),
    "connect an account": (
        _output("call-run", "run_agent", {"type": "setup_requirements"}),
        ExpertTaskOrigin.WAITING,
    ),
    "opening question card": (
        _output(
            "call-o",
            "expert_onboarding",
            json.dumps(
                {
                    "type": "expert_onboarding",
                    "expert_id": "expert-1",
                    "greeting": "Hi, I'm Riley.",
                    "steps": [],
                }
            ),
        ),
        ExpertTaskOrigin.WAITING,
    ),
    "routine": (
        _output(
            "call-r",
            "schedule_routine",
            json.dumps(
                {"type": "routine", "routine": {"id": "routine-1", "enabled": True}}
            ),
        ),
        ExpertTaskOrigin.SCHEDULE,
    ),
    "follow-up": (
        _output(
            "call-f",
            "schedule_followup",
            json.dumps({"type": "schedule_created", "schedule_id": "job-1"}),
        ),
        ExpertTaskOrigin.SCHEDULE,
    ),
}


@pytest.mark.parametrize("name", sorted(_WAITS))
async def test_a_wait_or_a_schedule_starts_a_task(spawned, flag, started, name):
    chunk, origin = _WAITS[name]
    watch = _watch()

    watch.observe(chunk)
    await _settle(spawned)

    [signal] = _signals(started)
    assert (signal.origin, signal.origin_ref) == (origin, chunk.toolCallId)


@pytest.mark.parametrize("tool", ["handoff_to_expert", "delegate_to_expert"])
async def test_work_given_to_another_expert_starts_a_task(spawned, flag, started, tool):
    watch = _watch()

    for chunk in _handoff("call-h", "child-1", tool):
        watch.observe(chunk)
    await _settle(spawned)

    [signal] = _signals(started)
    assert (signal.origin, signal.prompt) == (
        ExpertTaskOrigin.HANDOFF,
        "Write the report",
    )


_NOT_SIGNALS = {
    "a to-do list that failed": _output(
        "call-todo",
        "TodoWrite",
        "<tool_use_error>bad input</tool_use_error>",
        success=False,
    ),
    "an error that mentions an approval": _output(
        "call-send",
        "send_email",
        json.dumps({"type": "error", "message": "approval_required was refused"}),
        success=False,
    ),
    "a tool that is not a signal": _output(
        "call-web", "web_fetch", json.dumps({"type": "web_fetch", "content": "hi"})
    ),
    "a question that failed": _output(
        "call-q", "ask_question", json.dumps({"type": "error", "message": "no"})
    ),
    "a handoff that did not go through": _handoff("call-h", "child-1")[1].model_copy(
        update={"output": json.dumps({"type": "mcp_tool_output", "status": "failed"})}
    ),
}


@pytest.mark.parametrize("name", sorted(_NOT_SIGNALS))
async def test_anything_else_starts_nothing(spawned, flag, started, name):
    watch = _watch()

    watch.observe(_todo_input())
    watch.observe(_NOT_SIGNALS[name])
    await _settle(spawned)

    started.assert_not_awaited()


async def test_a_tool_that_is_not_a_signal_spawns_nothing(spawned, flag, started):
    watch = _watch()
    await _settle(spawned)

    watch.observe(_output("call-web", "web_fetch", {"type": "web_fetch"}))
    watch.observe(_output("call-file", "read_workspace_file", "plain text"))

    assert len(spawned) == 1  # the flag read alone


async def test_only_the_first_signal_starts_a_task_and_each_handoff_starts_one(
    spawned, flag, started
):
    watch = _watch()
    await _settle(spawned)
    chunks = [
        _todo_input(),
        _output("call-todo", "TodoWrite", _CLI_TODO_ANSWER),
        *_WAITS["approval"][:1],
        *_WAITS["question"][:1],
        *_handoff("call-h1", "child-1"),
        *_handoff("call-h2", "child-2"),
        *_handoff("call-d", "child-3", "delegate_to_expert"),
        _todo_input("call-todo-2"),
        _output("call-todo-2", "TodoWrite", _CLI_TODO_ANSWER),
    ]

    for chunk in chunks:
        watch.observe(chunk)
    await _settle(spawned)

    assert [s.origin_ref for s in _signals(started)] == [
        "call-todo",
        "call-h1",
        "call-h2",
        "call-d",
    ]


async def test_once_the_task_started_only_a_handoff_a_to_do_list_or_a_sign_in_is_handed_on(
    spawned, flag, started
):
    watch = _watch()
    watch.observe(_todo_input())
    watch.observe(_output("call-todo", "TodoWrite", _CLI_TODO_ANSWER))
    await _settle(spawned)
    before = len(spawned)

    watch.observe(_WAITS["approval"][0])
    watch.observe(_WAITS["question"][0])
    assert len(spawned) == before
    watch.observe(_todo_input("call-todo-2"))
    watch.observe(_output("call-todo-2", "TodoWrite", _CLI_TODO_ANSWER))
    assert len(spawned) == before + 1
    for chunk in _handoff("call-h", "child-1"):
        watch.observe(chunk)
    await _settle(spawned)

    assert len(spawned) == before + 2
    # The later list ticks the turn's task; it starts nothing.
    assert [s.origin_ref for s in _signals(started)] == ["call-todo", "call-h"]


async def test_a_sign_in_after_the_start_is_handed_on(spawned, flag, started):
    """A sign-in asked once the turn's task started needs the person at once,
    while the reply still runs: it is handed on to be written on the task."""
    watch = _watch()
    watch.observe(_todo_input())
    watch.observe(_output("call-todo", "TodoWrite", _CLI_TODO_ANSWER))
    await _settle(spawned)
    before = len(spawned)

    watch.observe(
        _output("call-run", "run_capability", setup_answer(("github", "GitHub")))
    )
    await _settle(spawned)

    assert len(spawned) == before + 1


class _Broken:
    """Not a chunk at all: reading anything off it fails."""

    def __getattr__(self, name: str) -> Any:
        raise RuntimeError(f"no {name}")


async def test_malformed_chunks_are_swallowed(spawned, flag, started):
    watch = _watch()

    for chunk in [
        _Broken(),
        _output("call-a", "send_email", "approval_required, but not JSON"),
        _output(
            "call-b",
            "send_email",
            '{"type": "approval_required", "review_id": "rev',
        ),
        # The to-do list's input never came: still a to-do list, no steps yet.
        _output("call-todo", "TodoWrite", _CLI_TODO_ANSWER),
    ]:
        watch.observe(chunk)
    await _settle(spawned)

    [signal] = _signals(started)
    assert (signal.origin, signal.steps) == (ExpertTaskOrigin.TODO_LIST, [])


async def test_with_tasks_off_no_task_is_read_or_written(
    spawned, mocker: MockerFixture
):
    mocker.patch.object(early, "tasks_enabled", AsyncMock(return_value=False))
    db = MagicMock()
    mocker.patch.object(early, "expert_tasks_db", return_value=db)
    mocker.patch.object(start, "expert_tasks_db", return_value=db)
    mocker.patch.object(given, "expert_tasks_db", return_value=db)
    mocker.patch.object(given, "chat_db", return_value=db)
    watch = _watch()

    watch.observe(_todo_input())
    watch.observe(_output("call-todo", "TodoWrite", _CLI_TODO_ANSWER))
    for chunk in _handoff("call-h", "child-1"):
        watch.observe(chunk)
    watch.observe(_todo_input("call-todo-2"))
    watch.observe(_output("call-todo-2", "TodoWrite", _CLI_TODO_ANSWER))
    await _settle(spawned)

    assert db.mock_calls == []


async def test_a_flag_off_turn_spawns_nothing_once_the_flag_answer_is_known(
    spawned, started, mocker: MockerFixture
):
    mocker.patch.object(early, "tasks_enabled", AsyncMock(return_value=False))
    watch = _watch()
    await _settle(spawned)

    watch.observe(_todo_input())
    watch.observe(_output("call-todo", "TodoWrite", _CLI_TODO_ANSWER))
    watch.observe(_WAITS["approval"][0])

    assert len(spawned) == 1  # the flag read alone
    started.assert_not_awaited()


async def test_a_large_non_signal_output_is_never_parsed_on_the_turns_path(
    spawned, flag, started, mocker: MockerFixture
):
    watch = _watch()
    await _settle(spawned)
    page = json.dumps({"type": "web_fetch", "content": "x" * 1_000_000})
    chunks = [
        _output("call-web", "web_fetch", page),
        _output("call-file", "read_workspace_file", "y" * 1_000_000),
    ]
    loads = mocker.patch.object(json, "loads", wraps=json.loads)

    for chunk in chunks:
        watch.observe(chunk)

    loads.assert_not_called()
    assert len(spawned) == 1  # the flag read alone


async def test_a_start_slower_than_its_limit_is_cut_off_and_logged(
    spawned, flag, mocker: MockerFixture, caplog
):
    never = asyncio.Event()

    async def stuck(*_args: Any, **_kwargs: Any) -> None:
        await never.wait()

    mocker.patch.object(early, "start_for_signal", side_effect=stuck)
    mocker.patch.object(early.config, "task_early_start_timeout_s", 0.05)
    watch = _watch()

    with caplog.at_level(logging.WARNING, logger=early.logger.name):
        watch.observe(_todo_input())
        watch.observe(_output("call-todo", "TodoWrite", _CLI_TODO_ANSWER))
        await _settle(spawned)

    assert "gave up after 0.05s" in caplog.text


async def test_a_start_that_fails_is_logged_and_never_raised(
    spawned, flag, mocker: MockerFixture, caplog
):
    mocker.patch.object(
        early, "start_for_signal", AsyncMock(side_effect=RuntimeError("db down"))
    )
    watch = _watch()

    with caplog.at_level(logging.ERROR, logger=early.logger.name):
        watch.observe(_todo_input())
        watch.observe(_output("call-todo", "TodoWrite", _CLI_TODO_ANSWER))
        await _settle(spawned)

    assert "db down" in caplog.text


@pytest.mark.parametrize(
    "entry, session",
    [
        ({"user_id": None}, {}),
        ({}, {"archived": True}),
    ],
    ids=["no user", "an archived chat"],
)
async def test_nothing_is_watched_without_a_user_or_in_an_archived_chat(
    spawned, flag, entry, session
):
    chat = _session()
    if session:
        chat.archived_at = chat.started_at

    assert EarlyTaskStart.for_turn(_entry(**entry), chat) is None
    assert spawned == []


async def test_an_onboarding_interview_is_never_watched_though_it_asks(
    spawned, flag, started
):
    """The interview asks its questions with ask_question; none starts a task."""
    chat = _session()
    chat.metadata.kind = ONBOARDING_INTERVIEW_KIND

    assert EarlyTaskStart.for_turn(_entry(), chat) is None
    assert spawned == []
    flag.assert_not_called()


async def test_nothing_is_watched_where_tasks_cannot_be_on(spawned, flag, may_be_on):
    may_be_on.return_value = False

    assert EarlyTaskStart.for_turn(_entry(), _session()) is None
    assert spawned == []
    flag.assert_not_called()


async def test_a_turn_whose_message_the_loaded_chat_lacks_starts_from_that_message(
    spawned, flag, started
):
    """The engine appends the turn's message when the cached chat missed it:
    the task's ask is that message, not an earlier one."""
    session = _session(user_row(0, "Old ask"), assistant_row(1, "Done."))
    watch = EarlyTaskStart.for_turn(_entry(message="Plan my trip"), session)
    assert watch is not None

    watch.observe(_todo_input())
    watch.observe(_output("call-todo", "TodoWrite", _CLI_TODO_ANSWER))
    await _settle(spawned)

    read, _ = started.await_args.args
    assert [(row.content, row.sequence) for row in read.rows] == [
        ("Plan my trip", None)
    ]


async def test_a_turn_no_person_typed_starts_from_the_last_message_they_did(
    spawned, flag, started
):
    session = _session(user_row(0, "Send the invoices"), assistant_row(1, "On it."))
    watch = EarlyTaskStart.for_turn(
        _entry(message="carry on", is_user_message=False), session
    )
    assert watch is not None

    watch.observe(_todo_input())
    watch.observe(_output("call-todo", "TodoWrite", _CLI_TODO_ANSWER))
    await _settle(spawned)

    read, _ = started.await_args.args
    assert [row.content for row in read.rows] == ["Send the invoices"]


async def test_text_and_other_chunks_are_ignored(spawned, flag, started):
    watch = _watch()

    watch.observe(StreamTextDelta(id="t-1", delta="approval_required"))
    await _settle(spawned)

    started.assert_not_awaited()


async def _give_work() -> None:
    await early.start_given_work_soon(
        "user-1",
        from_session_id="otto-chat",
        child_session_id="thread-1",
        prompt="Write the report",
        turn_id="turn-1",
    )


async def test_work_given_to_a_new_thread_starts_its_task_there(
    flag, mocker: MockerFixture
):
    given = mocker.patch.object(early, "start_given_work", AsyncMock())

    await _give_work()

    given.assert_awaited_once_with(
        "user-1",
        from_session_id="otto-chat",
        child_session_id="thread-1",
        prompt="Write the report",
        turn_id="turn-1",
    )


async def test_work_given_with_tasks_off_reads_and_writes_no_task(
    mocker: MockerFixture,
):
    mocker.patch.object(early, "tasks_enabled", AsyncMock(return_value=False))
    db = MagicMock()
    mocker.patch.object(early, "expert_tasks_db", return_value=db)
    mocker.patch.object(start, "expert_tasks_db", return_value=db)
    mocker.patch.object(given, "expert_tasks_db", return_value=db)
    mocker.patch.object(given, "chat_db", return_value=db)

    await _give_work()

    assert db.mock_calls == []


async def test_a_given_works_start_slower_than_its_limit_is_cut_off_and_logged(
    flag, mocker: MockerFixture, caplog
):
    never = asyncio.Event()

    async def stuck(*_args: Any, **_kwargs: Any) -> None:
        await never.wait()

    mocker.patch.object(early, "start_given_work", side_effect=stuck)
    mocker.patch.object(early.config, "task_early_start_timeout_s", 0.05)

    with caplog.at_level(logging.WARNING, logger=early.logger.name):
        await _give_work()

    assert "gave up after 0.05s" in caplog.text


async def test_a_given_works_start_that_fails_is_logged_and_never_raised(
    flag, mocker: MockerFixture, caplog
):
    mocker.patch.object(
        early, "start_given_work", AsyncMock(side_effect=RuntimeError("db down"))
    )

    with caplog.at_level(logging.ERROR, logger=early.logger.name):
        await _give_work()

    assert "db down" in caplog.text


@pytest.mark.parametrize(
    "entry, metadata",
    [
        ({"user_id": "guest-1"}, {}),
        ({}, {"team_expert": True}),
        ({}, {"team_expert": True, "team_routine_id": "routine-1"}),
    ],
    ids=["another participant's turn", "a team's expert's chat", "its routine's run"],
)
async def test_a_turn_that_keeps_no_tasks_is_never_watched(
    spawned, flag, entry, metadata
):
    """A task is its creator's own, and a team's chat keeps none."""
    chat = _session()
    chat.metadata = chat.metadata.model_copy(update=metadata)

    assert EarlyTaskStart.for_turn(_entry(**entry), chat) is None
    assert spawned == []
    flag.assert_not_called()
