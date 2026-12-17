"""The task events the keeper's writes send, turn by turn against the real
Postgres: each once, and nothing for a run that changes nothing."""

from collections.abc import AsyncIterator
from unittest.mock import Mock

import pytest
import pytest_asyncio

from backend.copilot.tasks import keeper
from backend.copilot.tasks.chat_rows_fixtures import assistant_row, todo_call, user_row
from backend.copilot.tasks.keeper_asks_fixtures import (
    approve,
    card,
    question,
    reply,
    turn_ends,
)
from backend.data.expert_task_fixtures import new_chat, task_user
from backend.util.task_analytics_fixtures import (
    capture_events,
    sent,
    switch_tasks,
    task_events,
)

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture
def capture(mocker, monkeypatch: pytest.MonkeyPatch) -> Mock:
    mocker.patch.object(keeper, "tasks_enabled", return_value=True)
    switch_tasks(monkeypatch, on=True)
    return capture_events(monkeypatch)


async def test_a_to_do_list_starts_a_task_once(user_id, capture):
    chat_id = await new_chat(user_id)
    rows = [
        user_row(0, "Email the three venues"),
        *todo_call(1, "todo-1", ("Draft", "in_progress"), ("Send", "pending")),
        assistant_row(3, "Drafting now."),
    ]

    await turn_ends(user_id, chat_id, 1, rows)
    await turn_ends(user_id, chat_id, 1, [])

    [created] = sent(capture, "expert_task_created")
    assert (created["origin"], created["steps_total"]) == ("todo_list", 2)
    assert task_events(capture) == ["expert_task_created"]


async def test_ticking_every_step_finishes_the_task_once(user_id, capture):
    chat_id = await new_chat(user_id)
    await turn_ends(
        user_id,
        chat_id,
        1,
        [
            user_row(0, "Email the three venues"),
            *todo_call(1, "todo-1", ("Draft", "in_progress"), ("Send", "pending")),
        ],
    )

    done = [*todo_call(3, "todo-2", ("Draft", "completed"), ("Send", "completed"))]
    await turn_ends(user_id, chat_id, 2, done)
    await turn_ends(user_id, chat_id, 2, [])

    [finished] = sent(capture, "expert_task_finished")
    assert (finished["steps_done"], finished["steps_total"]) == (2, 2)
    assert (finished["reason"], finished["decided_by_level"]) == ("all_steps_done", 1)
    assert task_events(capture) == ["expert_task_created", "expert_task_finished"]


async def test_a_question_asked_then_answered_in_the_chat(user_id, capture):
    chat_id = await new_chat(user_id)
    asked = await question(chat_id, 1, "q1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Plan the trip"), *asked])

    answer = await reply(chat_id, 3, "In May")
    await turn_ends(user_id, chat_id, 2, [answer, assistant_row(4, "Booking May.")])

    [waiting] = sent(capture, "expert_task_waiting_started")
    [answered] = sent(capture, "expert_task_answered")
    assert (waiting["waiting_for"], waiting["new_ask"]) == ("question", False)
    assert (answered["answer_kind"], answered["surface"]) == ("question", "chat")
    # The reply left nothing open, so the answer settled the task (rule 7c);
    # one write logs the finish, then the answer.
    assert task_events(capture) == [
        "expert_task_created",
        "expert_task_waiting_started",
        "expert_task_finished",
        "expert_task_answered",
    ]


async def test_a_wait_starts_again_only_when_something_new_is_asked(user_id, capture):
    """One of two cards answered shrinks the wait, which asks nothing new; a
    card parked while the task still waits is a new ask."""
    chat_id = await new_chat(user_id)
    parked = [
        *await card(user_id, chat_id, 1, "call-a"),
        *await card(user_id, chat_id, 3, "call-b"),
    ]
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Email the venues"), *parked])

    answered = await approve(chat_id, 5, "call-a")
    await turn_ends(user_id, chat_id, 2, [answered, assistant_row(6, "Sent one.")])
    shrunk = sent(capture, "expert_task_waiting_started")

    another = await card(user_id, chat_id, 7, "call-c")
    await turn_ends(user_id, chat_id, 3, another)

    waits = sent(capture, "expert_task_waiting_started")
    assert [(w["waiting_for"], w["new_ask"]) for w in shrunk] == [("approval", False)]
    assert [(w["waiting_for"], w["new_ask"]) for w in waits] == [
        ("approval", False),
        ("approval", True),
    ]
