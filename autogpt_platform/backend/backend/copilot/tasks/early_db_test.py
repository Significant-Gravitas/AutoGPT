"""A task started during the reply is the one the keeper keeps after it, and
the two never make two (against the real Postgres)."""

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus
from prisma.models import ChatSession as PrismaChatSession
from pytest_mock import MockerFixture

from backend.api.features.tasks.sources import load_home_feed
from backend.copilot.executor.utils import CoPilotExecutionEntry
from backend.copilot.model import ChatSession
from backend.copilot.response_model import (
    StreamToolInputAvailable,
    StreamToolOutputAvailable,
)
from backend.copilot.tasks import early, keeper
from backend.copilot.tasks.approval_links_db_test import _park
from backend.copilot.tasks.chat_rows_fixtures import (
    assistant_row,
    file_written,
    save_rows,
    setup_answer,
    setup_card,
    todo_call,
    todos,
    user_row,
)
from backend.copilot.tasks.early import EarlyTaskStart
from backend.copilot.tasks.keeper import keep_tasks_after_turn
from backend.copilot.tasks.keeper_db_test import _ended, _turn
from backend.copilot.tasks.words import QUESTION
from backend.data import expert_tasks
from backend.data.db_accessors import chat_db
from backend.data.expert_task_fixtures import (
    new_chat,
    new_expert,
    new_task,
    task_draft,
    task_user,
)
from backend.data.expert_task_models import ExpertTaskChanges, ExpertTaskStep
from backend.data.tenancy import tenancy_for_new_row
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")

_ASK = "Plan my trip and book the hotel"
_TODOS = {
    "todos": [
        {"content": "Find flights", "status": "in_progress", "activeForm": "Finding"},
        {"content": "Book the hotel", "status": "pending", "activeForm": "Booking"},
    ]
}
# A race of two writers is let through together, or fails after this long.
_RACE_LIMIT_S = 30


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker: MockerFixture) -> None:
    mocker.patch.object(keeper, "tasks_enabled", AsyncMock(return_value=True))
    mocker.patch.object(early, "tasks_enabled", AsyncMock(return_value=True))
    mocker.patch.object(early, "tasks_may_be_on", return_value=True)


@pytest.fixture
def spawned(mocker: MockerFixture) -> list[asyncio.Task]:
    tasks: list[asyncio.Task] = []

    def spawn(coro: Any, *, name: str) -> asyncio.Task:
        task = asyncio.ensure_future(coro)
        tasks.append(task)
        return task

    mocker.patch.object(early, "spawn_background_task", side_effect=spawn)
    return tasks


async def _loaded(chat_id: str, user_id: str) -> ChatSession:
    """The chat as the processor loads it when the turn starts."""
    info = await chat_db().get_chat_session_metadata(chat_id)
    page = await chat_db().get_chat_messages_paginated(
        chat_id, limit=50, user_id=user_id
    )
    assert info is not None and page is not None
    return ChatSession(**info.model_dump(), messages=page.messages)


async def _watch(
    chat_id: str, user_id: str, turn_id: str = "turn-1", message: str = _ASK
) -> EarlyTaskStart:
    entry = CoPilotExecutionEntry(
        session_id=chat_id, turn_id=turn_id, user_id=user_id, message=message
    )
    watch = EarlyTaskStart.for_turn(entry, await _loaded(chat_id, user_id))
    assert watch is not None
    return watch


def _todo_streamed(
    watch: EarlyTaskStart, call_id: str = "call-todo", *items: tuple[str, str]
) -> None:
    watch.observe(
        StreamToolInputAvailable(
            toolCallId=call_id,
            toolName="TodoWrite",
            input=todos(*items) if items else _TODOS,
        )
    )
    watch.observe(
        StreamToolOutputAvailable(
            toolCallId=call_id,
            toolName="TodoWrite",
            output='{"type": "todo_write", "message": "Task list updated."}',
        )
    )


async def test_the_task_started_in_the_reply_is_the_one_the_keeper_keeps(
    user_id, spawned
):
    chat_id = await new_chat(user_id)
    await save_rows(chat_id, [user_row(0, _ASK)])
    watch = await _watch(chat_id, user_id)

    _todo_streamed(watch)
    await asyncio.gather(*spawned)

    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert (task.origin, task.origin_ref, task.status) == (
        ExpertTaskOrigin.TODO_LIST,
        "turn:turn-1",
        ExpertTaskStatus.WORKING,
    )
    assert (task.title, task.start_message_id, task.start_sequence) == (
        _ASK,
        f"{chat_id}:msg-0",
        0,
    )
    # The turn's own rows are still to be read by the keeper.
    assert task.last_sequence == 0
    assert [step.name for step in task.steps] == ["Find flights", "Book the hotel"]
    assert await expert_tasks.list_task_links(task.id, user_id) == []

    # The turn's rows land, then the keeper runs after it.
    await save_rows(
        chat_id,
        [
            *todo_call(1, "call-todo", ("Find flights", "completed")),
            *await _park(user_id, chat_id, 3, "Hotel"),
        ],
    )
    await keep_tasks_after_turn(_turn(user_id, chat_id, ended_at=_ended(4)))

    [kept] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert kept.id == task.id
    [link] = await expert_tasks.list_task_links(task.id, user_id)
    assert (link.kind, link.ref_id, link.data["turn"], link.data["sequence"]) == (
        "approval",
        "review-Hotel",
        "turn-1",
        3,
    )
    assert kept.steps == [ExpertTaskStep(name="Find flights", state="done")]
    assert kept.status == ExpertTaskStatus.NEEDS_YOU
    assert kept.last_sequence == 4


async def test_a_later_to_do_list_in_the_reply_saves_its_ticks_on_the_task(
    user_id, spawned
):
    """Home reads the task's saved steps, so each to-do list the reply streams
    ticks them, not only the keeper once the reply ends."""
    chat_id = await new_chat(user_id)
    await save_rows(chat_id, [user_row(0, _ASK)])
    watch = await _watch(chat_id, user_id)

    _todo_streamed(watch)
    _todo_streamed(
        watch,
        "call-todo-2",
        ("Find flights", "completed"),
        ("Book the hotel", "in_progress"),
    )
    await asyncio.gather(*spawned)

    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert task.steps == [
        ExpertTaskStep(name="Find flights", state="done"),
        ExpertTaskStep(name="Book the hotel", state="doing"),
    ]
    assert (task.status, task.standing) == (ExpertTaskStatus.WORKING, "Book the hotel")
    # The turn's own rows are still the keeper's to read.
    assert task.last_sequence == 0
    events = await expert_tasks.list_task_events(task.id, user_id)
    [changed] = [event for event in events if event.kind == "step_changed"]
    assert (changed.turn_id, changed.data) == ("turn-1", {"done": 1, "total": 2})


async def test_a_to_do_list_in_a_later_reply_ticks_the_chats_open_task(
    user_id, spawned
):
    chat_id = await new_chat(user_id)
    await save_rows(chat_id, [user_row(0, _ASK)])
    earlier_id = await new_task(
        task_draft(user_id, chat_id, origin_ref="call-earlier", turn_id="turn-0")
    )
    earlier = await expert_tasks.get_expert_task(earlier_id, user_id)
    assert earlier is not None
    watch = await _watch(chat_id, user_id)

    _todo_streamed(
        watch,
        "call-todo",
        ("Find flights", "completed"),
        ("Book the hotel", "in_progress"),
    )
    await asyncio.gather(*spawned)

    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert task.id == earlier.id
    assert [(step.name, step.state) for step in task.steps] == [
        ("Find flights", "done"),
        ("Book the hotel", "doing"),
    ]
    assert task.version == earlier.version + 1


async def test_a_tick_never_moves_a_step_back_or_clears_the_list(user_id, spawned):
    """Only what the Expert marked done counts, and a list that streamed no
    input names no steps: the saved ones stay."""
    chat_id = await new_chat(user_id)
    await save_rows(chat_id, [user_row(0, _ASK)])
    watch = await _watch(chat_id, user_id)

    _todo_streamed(
        watch,
        "call-todo",
        ("Find flights", "completed"),
        ("Book the hotel", "in_progress"),
    )
    _todo_streamed(
        watch, "call-todo-2", ("Find flights", "pending"), ("Book the hotel", "pending")
    )
    watch.observe(
        StreamToolOutputAvailable(
            toolCallId="call-todo-3",
            toolName="TodoWrite",
            output='{"type": "todo_write", "message": "Task list updated."}',
        )
    )
    await asyncio.gather(*spawned)

    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert [(step.name, step.state) for step in task.steps] == [
        ("Find flights", "done"),
        ("Book the hotel", "doing"),
    ]
    events = await expert_tasks.list_task_events(task.id, user_id)
    assert [event.kind for event in events] == ["created"]


async def test_a_tick_after_the_keeper_kept_the_turn_changes_nothing(user_id, spawned):
    """A tick still on its way when the keeper has read the turn's rows leaves
    the keeper's record as it is."""
    chat_id = await new_chat(user_id)
    await save_rows(chat_id, [user_row(0, _ASK)])
    watch = await _watch(chat_id, user_id)
    _todo_streamed(watch)
    await asyncio.gather(*spawned)
    await save_rows(
        chat_id,
        todo_call(1, "call-todo", ("Find flights", "completed"), ("Hotel", "pending")),
    )
    await keep_tasks_after_turn(_turn(user_id, chat_id, ended_at=_ended(2)))
    [kept] = await expert_tasks.list_chat_tasks(chat_id, user_id)

    _todo_streamed(
        watch, "call-todo-2", ("Find flights", "completed"), ("Book it", "pending")
    )
    await asyncio.gather(*spawned)

    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert (task.version, task.steps) == (kept.version, kept.steps)


async def test_a_tick_waits_for_the_last_turns_keeper_so_the_work_stays_one_task(
    user_id, spawned
):
    """A queued message starts the next turn before the last turn's keeper
    has kept it. Ticks that landed first would have that keeper judge its
    turn against this turn's list, close the task, and leave this turn's
    keeper to start a second task for the same work."""
    chat_id = await new_chat(user_id)
    await save_rows(
        chat_id,
        [
            user_row(0, _ASK),
            *todo_call(
                1, "todo-1", ("Find flights", "in_progress"), ("Hotel", "pending")
            ),
            assistant_row(3, "On it."),
        ],
    )
    await keep_tasks_after_turn(
        _turn(user_id, chat_id, turn_id="turn-0", ended_at=_ended(3))
    )
    # Turn 1's rows are saved; its keeper has not run when turn 2 starts.
    await save_rows(
        chat_id,
        [
            user_row(4, "Go on"),
            *todo_call(
                5, "todo-2", ("Find flights", "completed"), ("Hotel", "in_progress")
            ),
            assistant_row(7, "Flights found."),
            user_row(8, "Finish it"),
        ],
    )
    watch = await _watch(chat_id, user_id, "turn-2", "Finish it")
    _todo_streamed(
        watch, "todo-3", ("Find flights", "completed"), ("Hotel", "completed")
    )
    await asyncio.gather(*spawned)

    await keep_tasks_after_turn(
        _turn(user_id, chat_id, turn_id="turn-1", ended_at=_ended(7))
    )
    await save_rows(
        chat_id,
        [
            *todo_call(
                9, "todo-3", ("Find flights", "completed"), ("Hotel", "completed")
            ),
            assistant_row(11, "All booked."),
        ],
    )
    await keep_tasks_after_turn(
        _turn(user_id, chat_id, turn_id="turn-2", ended_at=_ended(11))
    )

    tasks = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert [(task.origin_ref, task.status) for task in tasks] == [
        ("turn:turn-0", ExpertTaskStatus.DONE)
    ]
    assert tasks[0].last_sequence == 11


async def test_ticks_go_on_once_the_last_turns_keeper_has_kept_it(user_id, spawned):
    """The wait is only for the last turn's keeper: a list streamed before it
    writes is left to it, and the next list's ticks are saved once it has."""
    chat_id = await new_chat(user_id)
    await save_rows(chat_id, [user_row(0, _ASK)])
    first = await _watch(chat_id, user_id, "turn-0")
    _todo_streamed(
        first, "todo-1", ("Find flights", "in_progress"), ("Hotel", "pending")
    )
    await asyncio.gather(*spawned)
    await save_rows(
        chat_id,
        [
            *todo_call(
                1, "todo-1", ("Find flights", "in_progress"), ("Hotel", "pending")
            ),
            assistant_row(3, "On it."),
            user_row(4, "Go on"),
        ],
    )
    watch = await _watch(chat_id, user_id, "turn-1", "Go on")
    moved = (("Find flights", "completed"), ("Hotel", "in_progress"))

    _todo_streamed(watch, "todo-2", *moved)
    await asyncio.gather(*spawned)
    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert [step.state for step in task.steps] == ["doing", "todo"]

    await keep_tasks_after_turn(
        _turn(user_id, chat_id, turn_id="turn-0", ended_at=_ended(3))
    )
    _todo_streamed(watch, "todo-3", *moved)
    await asyncio.gather(*spawned)

    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert [(step.name, step.state) for step in task.steps] == [
        ("Find flights", "done"),
        ("Hotel", "doing"),
    ]
    assert (task.standing, task.last_sequence) == ("Hotel", 3)


def _sign_in_streamed(watch: EarlyTaskStart, call_id: str = "call-run") -> None:
    """A tool answers that the person has to connect GitHub first: the chat
    shows "Connect your apps"."""
    watch.observe(
        StreamToolOutputAvailable(
            toolCallId=call_id,
            toolName="run_capability",
            output=json.dumps(setup_answer(("github", "GitHub"))),
        )
    )


async def test_a_sign_in_in_the_reply_needs_the_person_at_once_naming_the_app(
    user_id, spawned
):
    """The reply goes on after the card (the Expert may try another way), so
    the keeper reads it only once the turn ends; the start during the reply
    records the ask the moment it shows. The status stays Working in the
    record: Home reads the ask as needing the person while the chat runs."""
    chat_id = await new_chat(user_id)
    await save_rows(chat_id, [user_row(0, _ASK)])
    watch = await _watch(chat_id, user_id)

    _todo_streamed(
        watch,
        "call-todo",
        ("Find flights", "completed"),
        ("Book the hotel", "in_progress"),
    )
    _sign_in_streamed(watch)
    await asyncio.gather(*spawned)

    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert (task.status, task.waiting_on) == (
        ExpertTaskStatus.WORKING,
        "You to connect GitHub",
    )
    # The turn's own rows are still the keeper's to read.
    assert task.last_sequence == 0


async def test_a_sign_in_as_the_turns_first_signal_marks_the_chats_open_task(
    user_id, spawned
):
    chat_id = await new_chat(user_id)
    await save_rows(chat_id, [user_row(0, _ASK)])
    task_id = await new_task(task_draft(user_id, chat_id, origin_ref="call-earlier"))
    watch = await _watch(chat_id, user_id)

    _sign_in_streamed(watch)
    await asyncio.gather(*spawned)

    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    assert (task.status, task.waiting_on) == (
        ExpertTaskStatus.WORKING,
        "You to connect GitHub",
    )


async def test_a_sign_in_after_every_step_is_ticked_asks_nothing(user_id, spawned):
    """Never waiting beside a full set of ticked steps."""
    chat_id = await new_chat(user_id)
    await save_rows(chat_id, [user_row(0, _ASK)])
    watch = await _watch(chat_id, user_id)

    _todo_streamed(
        watch, "call-todo", ("Find flights", "completed"), ("Book it", "completed")
    )
    _sign_in_streamed(watch)
    await asyncio.gather(*spawned)

    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert (task.status, task.waiting_on) == (ExpertTaskStatus.WORKING, None)


_ANSWER = "The first week of May"


async def _waiting_on_the_question(user_id: str) -> tuple[str, str]:
    """A chat whose task the keeper left needing the person's answer to the
    Expert's question, and the answer they typed since, which opens the next
    turn: the chat and the task."""
    chat_id = await new_chat(user_id)
    await save_rows(
        chat_id,
        [
            user_row(0, _ASK),
            *todo_call(
                1, "todo-1", ("Find flights", "in_progress"), ("Book it", "pending")
            ),
            assistant_row(3, "Which week works for you?"),
            user_row(4, _ANSWER),
        ],
    )
    task_id = await new_task(task_draft(user_id, chat_id, turn_id="turn-0"))
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    waiting = await expert_tasks.update_expert_task(
        task_id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(
            status=ExpertTaskStatus.NEEDS_YOU,
            waiting_on=QUESTION,
            standing="Waiting on your answer",
            last_sequence=3,
        ),
        events=[],
    )
    assert waiting is not None
    return chat_id, task_id


async def test_a_sign_in_in_the_reply_to_the_persons_answer_needs_them_at_once(
    user_id, spawned
):
    """The person answered the Expert's question, so the chat runs again and
    Home reads the task as Working. The reply asks for a sign-in: the task
    needs them again at once, for the sign-in, while the chat still runs."""
    chat_id, task_id = await _waiting_on_the_question(user_id)
    watch = await _watch(chat_id, user_id, "turn-1", _ANSWER)

    _sign_in_streamed(watch)
    await asyncio.gather(*spawned)

    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    assert (task.status, task.waiting_on) == (
        ExpertTaskStatus.WORKING,
        "You to connect GitHub",
    )
    await PrismaChatSession.prisma().update(
        where={"id": chat_id}, data={"chatStatus": "running"}
    )
    feed = await load_home_feed(user_id, datetime.now(UTC))
    assert [
        (card.kind, card.ask) for card in feed.cards if card.task.id == task_id
    ] == [("setup", "Connect GitHub so I can find flights?")]
    assert feed.summary.needs_you == 1


async def test_the_answer_a_sign_in_reopened_the_task_on_is_logged_once(
    user_id, spawned
):
    """The write that takes the task back to Working logs the question's
    answer, which the keeper after the turn no longer sees as waited on, so
    it is logged once; the keeper then decides the sign-in as for any."""
    chat_id, task_id = await _waiting_on_the_question(user_id)
    watch = await _watch(chat_id, user_id, "turn-1", _ANSWER)
    _sign_in_streamed(watch)
    await asyncio.gather(*spawned)
    await save_rows(
        chat_id,
        [
            *setup_card(5, "call-run", ("github", "GitHub")),
            assistant_row(7, "I need your GitHub account to go on."),
        ],
    )

    await keep_tasks_after_turn(
        _turn(user_id, chat_id, turn_id="turn-1", ended_at=_ended(7))
    )

    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    assert (task.status, task.waiting_on) == (
        ExpertTaskStatus.NEEDS_YOU,
        "You to connect GitHub",
    )
    events = await expert_tasks.list_task_events(task_id, user_id)
    answered = [event.data for event in events if event.kind == "answered"]
    assert answered == [{"kind": "question"}]
    changed = [
        (event.data["from"], event.data["to"])
        for event in events
        if event.kind == "status_changed"
    ]
    assert changed == [("NEEDS_YOU", "WORKING"), ("WORKING", "NEEDS_YOU")]


@pytest.mark.parametrize(
    "title", ["Plan the trip", "Getting started"], ids=["chat", "opening question"]
)
async def test_an_answer_whose_reply_saved_a_file_past_a_sign_in_is_done(
    user_id, spawned, title
):
    """The person answered the question a task with no to-do list waited on
    (one in the chat, or an Expert's opening question). The reply asked for
    a GitHub sign-in, which took the task back to Working at once, then did
    the work another way and saved a file. The keeper settles it on the
    answer as it would with no sign-in asked: Done, with the file."""
    chat_id = await new_chat(user_id)
    await save_rows(
        chat_id,
        [
            user_row(0, _ASK),
            assistant_row(1, "Which week works for you?"),
            user_row(2, _ANSWER),
        ],
    )
    draft = task_draft(user_id, chat_id, turn_id="turn-0", steps=(), title=title)
    task_id = await new_task(draft)
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    await expert_tasks.update_expert_task(
        task_id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(
            status=ExpertTaskStatus.NEEDS_YOU, waiting_on=QUESTION, last_sequence=1
        ),
        events=[],
    )
    watch = await _watch(chat_id, user_id, "turn-1", _ANSWER)
    _sign_in_streamed(watch)
    await asyncio.gather(*spawned)
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    assert (task.status, task.waiting_on) == (
        ExpertTaskStatus.WORKING,
        "You to connect GitHub",
    )
    await save_rows(
        chat_id,
        [
            *setup_card(3, "call-run", ("github", "GitHub")),
            *file_written(5, "call-file", "trip.md"),
            assistant_row(7, "I saved the plan in trip.md."),
        ],
    )

    await keep_tasks_after_turn(
        _turn(user_id, chat_id, turn_id="turn-1", ended_at=_ended(7))
    )

    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    assert (task.status, task.waiting_on) == (ExpertTaskStatus.DONE, None)
    assert task.result is not None
    assert [file.name for file in task.result.files] == ["trip.md"]
    events = await expert_tasks.list_task_events(task_id, user_id)
    answered = [event.data for event in events if event.kind == "answered"]
    assert answered == [{"kind": "question"}]
    changed = [
        (event.data["from"], event.data["to"], event.data.get("reason"))
        for event in events
        if event.kind == "status_changed"
    ]
    assert changed == [
        ("NEEDS_YOU", "WORKING", "sign_in_asked"),
        ("WORKING", "DONE", "answers_settled"),
    ]


async def test_a_question_the_person_has_not_answered_keeps_waiting(user_id, spawned):
    """A turn the person did not open by writing (a background job's result)
    leaves the question waiting: the keeper asks it first after the turn."""
    chat_id = await new_chat(user_id)
    await save_rows(
        chat_id,
        [
            user_row(0, _ASK),
            assistant_row(1, "Which week works for you?"),
            user_row(2, "The search finished.", background_task_stage="followup"),
        ],
    )
    task_id = await new_task(task_draft(user_id, chat_id, turn_id="turn-0"))
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    await expert_tasks.update_expert_task(
        task_id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(
            status=ExpertTaskStatus.NEEDS_YOU, waiting_on=QUESTION, last_sequence=1
        ),
        events=[],
    )
    watch = await _watch(chat_id, user_id, "turn-1", "The search finished.")

    _sign_in_streamed(watch)
    await asyncio.gather(*spawned)

    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    assert (task.status, task.waiting_on) == (ExpertTaskStatus.NEEDS_YOU, QUESTION)


async def test_a_chat_with_an_open_task_starts_nothing_new(user_id, spawned):
    chat_id = await new_chat(user_id)
    await save_rows(chat_id, [user_row(0, _ASK)])
    await new_task(task_draft(user_id, chat_id, origin_ref="call-earlier"))
    watch = await _watch(chat_id, user_id)

    _todo_streamed(watch)
    await asyncio.gather(*spawned)

    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert task.origin_ref == "call-earlier"


async def test_a_subtask_thread_starts_nothing(user_id, spawned):
    parent_id = await new_chat(user_id)
    organization_id, team_id = await tenancy_for_new_row(user_id, None)
    row = await PrismaChatSession.prisma().create(
        data={
            "userId": user_id,
            "organizationId": organization_id,
            "teamId": team_id,
            "metadata": SafeJson({"delegated_by_session_id": parent_id}),
        }
    )
    await save_rows(row.id, [user_row(0, _ASK)])
    watch = await _watch(row.id, user_id)

    _todo_streamed(watch)
    await asyncio.gather(*spawned)

    assert await expert_tasks.list_chat_tasks(row.id, user_id) == []


async def test_a_handoff_in_the_reply_starts_the_task_in_the_experts_chat(
    user_id, spawned
):
    expert_id = await new_expert(user_id)
    parent_id = await new_chat(user_id)
    organization_id, team_id = await tenancy_for_new_row(user_id, None)
    child = await PrismaChatSession.prisma().create(
        data={
            "userId": user_id,
            "organizationId": organization_id,
            "teamId": team_id,
            "expertId": expert_id,
            "metadata": SafeJson(
                {
                    "delegated_by_session_id": parent_id,
                    "handed_off_from_expert_id": "otto",
                }
            ),
        }
    )
    await save_rows(parent_id, [user_row(0, "Get Scout to write the report")])
    watch = await _watch(parent_id, user_id)

    watch.observe(
        StreamToolInputAvailable(
            toolCallId="call-h",
            toolName="handoff_to_expert",
            input={"prompt": "Write the report"},
        )
    )
    watch.observe(
        StreamToolOutputAvailable(
            toolCallId="call-h",
            toolName="handoff_to_expert",
            output=(
                '{"type": "mcp_tool_output", "status": "transferred", '
                f'"sub_session_id": "{child.id}"}}'
            ),
        )
    )
    await asyncio.gather(*spawned)

    assert await expert_tasks.list_chat_tasks(parent_id, user_id) == []
    [task] = await expert_tasks.list_chat_tasks(child.id, user_id)
    assert (task.origin, task.from_session_id, task.title) == (
        ExpertTaskOrigin.HANDOFF,
        parent_id,
        "Write the report",
    )


async def test_the_early_start_and_the_keeper_racing_leave_one_task(
    user_id, spawned, mocker: MockerFixture
):
    """Both read "no open task" before either writes, and the stream gave the
    approval's answer before the to-do list's while the rows hold the list
    first: the turn's key makes the second writer find the first's task."""
    chat_id = await new_chat(user_id)
    await save_rows(chat_id, [user_row(0, _ASK)])
    watch = await _watch(chat_id, user_id)
    parked = await _park(user_id, chat_id, 3, "Hotel")
    await save_rows(
        chat_id, [*todo_call(1, "call-todo", ("Find flights", "doing")), *parked]
    )
    both_read = asyncio.Barrier(2)
    read_open = expert_tasks.list_chat_tasks
    reads = 0

    async def read_then_wait(*args: Any, **kwargs: Any):
        nonlocal reads
        found = await read_open(*args, **kwargs)
        reads += 1
        if reads <= 2:
            async with asyncio.timeout(_RACE_LIMIT_S):
                await both_read.wait()
        return found

    mocker.patch.object(expert_tasks, "list_chat_tasks", side_effect=read_then_wait)

    watch.observe(
        StreamToolOutputAvailable(
            toolCallId="call-Hotel",
            toolName="send_email",
            output=parked[1].content or "",
        )
    )
    await asyncio.gather(
        *spawned, keep_tasks_after_turn(_turn(user_id, chat_id, ended_at=_ended(4)))
    )

    assert reads >= 2
    [task] = await read_open(chat_id, user_id)
    assert task.origin_ref == "turn:turn-1"
    [link] = await expert_tasks.list_task_links(task.id, user_id)
    assert link.ref_id == "review-Hotel"
