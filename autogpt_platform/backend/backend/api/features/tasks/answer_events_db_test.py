"""A question answered on Home is counted once, as answered on Home, against
the real database: the pick reaches the chat as the person's answer, and the
keeper, which logs every answer to the question a task waited on, sends one
``expert_task_answered`` with surface "home" for it and none from the chat."""

from unittest.mock import AsyncMock, Mock

import pytest
from prisma.models import ExpertTask

from backend.copilot import db as chat_db
from backend.copilot.model import ChatMessage
from backend.copilot.tasks import keeper
from backend.copilot.tasks.chat_rows_fixtures import assistant_row, at, user_row
from backend.copilot.tasks.keeper_asks_fixtures import question, reply, turn_ends
from backend.data.expert_task_fixtures import new_chat
from backend.util.task_analytics_fixtures import (
    capture_events,
    sent,
    switch_tasks,
    task_events,
)

from . import answer

pytestmark = pytest.mark.asyncio(loop_scope="session")

OPTIONS = ["In May", "In June"]


@pytest.fixture
def capture(mocker, monkeypatch: pytest.MonkeyPatch, tasks_on) -> Mock:
    mocker.patch.object(keeper, "tasks_enabled", return_value=True)
    switch_tasks(monkeypatch, on=True)
    return capture_events(monkeypatch)


async def _asked(user_id: str) -> tuple[str, str]:
    """A chat whose Expert asked a question with choices, and the task the
    keeper started waiting on it."""
    chat_id = await new_chat(user_id)
    asked = await question(chat_id, 1, "q1")
    await chat_db.set_session_pending_question(
        chat_id, user_id, "When should we go?", at(1), options=OPTIONS
    )
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Plan the trip"), *asked])
    task = await ExpertTask.prisma().find_first_or_raise(where={"sessionId": chat_id})
    return chat_id, task.id


def _lands_in_the_chat(landed: list[ChatMessage]):
    """``send_to_chat`` as the chat saves it: the person's row, with what
    the sender put on it."""

    async def save(*, message: str, metadata=None, **_) -> None:
        landed.append(user_row(3, message, **(metadata or {})))

    return AsyncMock(side_effect=save)


async def test_a_question_answered_on_home_counts_once_as_home(
    user_id, client_for, capture, mocker
):
    chat_id, task_id = await _asked(user_id)
    landed: list[ChatMessage] = []
    mocker.patch.object(answer, "send_to_chat", new=_lands_in_the_chat(landed))

    async with client_for(user_id) as client:
        picked = await client.post(
            f"/api/tasks/{task_id}/answer",
            json={"option": "In May", "asked_at": at(1).isoformat()},
        )
    assert picked.status_code == 200, picked.text
    await turn_ends(user_id, chat_id, 2, [*landed, assistant_row(4, "Booking May.")])
    await turn_ends(user_id, chat_id, 2, [])

    [answered] = sent(capture, "expert_task_answered")
    assert answered["task_id"] == task_id
    assert (answered["answer_kind"], answered["surface"]) == ("question", "home")
    assert "In May" not in str(answered)
    assert task_events(capture).count("expert_task_answered") == 1


async def test_the_same_question_answered_in_the_chat_still_counts_as_chat(
    user_id, capture
):
    chat_id, task_id = await _asked(user_id)

    answer_row = await reply(chat_id, 3, "In May")
    await turn_ends(user_id, chat_id, 2, [answer_row, assistant_row(4, "Booking.")])

    [answered] = sent(capture, "expert_task_answered")
    assert (answered["task_id"], answered["surface"]) == (task_id, "chat")
