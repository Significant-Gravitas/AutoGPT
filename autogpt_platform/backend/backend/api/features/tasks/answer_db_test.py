"""A question answered on Home by picking one of its options, against the real
database: the pick goes to the chat as the person's answer, in the words the
chat's own question card sends, and only while that question still stands."""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from prisma.enums import ExpertTaskStatus
from prisma.models import ChatSession

from backend.copilot import db as chat_db
from backend.data.expert_task_fixtures import new_chat, new_task, task_draft

from . import answer

pytestmark = pytest.mark.asyncio(loop_scope="session")

ASKED = datetime(2026, 12, 3, 9, 30, 12, 345678, tzinfo=UTC)
# What a browser sends back: the same time, to the millisecond.
ASKED_IN_BROWSER = "2026-12-03T09:30:12.345Z"
OPTIONS = ["Order deadlines", "A short thank-you"]


async def _asking(user_id: str, *, options=OPTIONS, allow_multiple=False):
    chat = await new_chat(user_id)
    await chat_db.set_session_pending_question(
        chat,
        user_id,
        "Which headline?",
        ASKED,
        options=options,
        allow_multiple=allow_multiple,
    )
    task_id = await new_task(
        task_draft(user_id, chat, waiting_on="Your answer"),
        ExpertTaskStatus.NEEDS_YOU,
    )
    return chat, task_id


def _pick(option: str, asked_at: str = ASKED_IN_BROWSER) -> dict:
    return {"option": option, "asked_at": asked_at}


async def test_a_pick_is_sent_as_the_chats_own_answer(
    user_id, client_for, tasks_on, mocker
):
    chat, task_id = await _asking(user_id)
    send = mocker.patch.object(answer, "send_to_chat", new=AsyncMock())

    async with client_for(user_id) as client:
        first = await client.post(
            f"/api/tasks/{task_id}/answer", json=_pick("A short thank-you")
        )
        again = await client.post(
            f"/api/tasks/{task_id}/answer", json=_pick("A short thank-you")
        )

    assert first.status_code == 200 and again.status_code == 200
    assert first.json()["id"] == task_id
    sent = send.await_args_list[0].kwargs
    assert sent["user_id"] == user_id and sent["session_id"] == chat
    assert sent["message"] == (
        "**Here are my answers:**\n\n"
        "> Which headline?\n\n"
        "A short thank-you\n\n"
        "Please proceed."
    )
    # A double click is the same message, which the chat takes once.
    assert send.await_args_list[1].kwargs["message_id"] == sent["message_id"]


@pytest.mark.parametrize("change", ["answered", "asked_again"])
async def test_a_question_that_moved_on_is_answered_elsewhere(
    user_id, client_for, tasks_on, mocker, change
):
    chat, task_id = await _asking(user_id)
    if change == "answered":
        await chat_db.clear_session_pending_question(chat, user_id)
    else:
        await chat_db.set_session_pending_question(
            chat,
            user_id,
            "Which headline?",
            ASKED + timedelta(hours=1),
            options=OPTIONS,
        )
    send = mocker.patch.object(answer, "send_to_chat", new=AsyncMock())

    async with client_for(user_id) as client:
        response = await client.post(
            f"/api/tasks/{task_id}/answer", json=_pick("Order deadlines")
        )

    assert response.status_code == 409
    assert response.json()["detail"] == answer.ANSWERED
    send.assert_not_awaited()


async def test_a_pick_the_question_did_not_offer_is_refused(
    user_id, client_for, tasks_on, mocker
):
    _, task_id = await _asking(user_id)
    send = mocker.patch.object(answer, "send_to_chat", new=AsyncMock())

    async with client_for(user_id) as client:
        response = await client.post(
            f"/api/tasks/{task_id}/answer", json=_pick("Something else")
        )

    assert response.status_code == 422
    send.assert_not_awaited()


@pytest.mark.parametrize(
    "options, allow_multiple", [([], False), (OPTIONS, True)], ids=["words", "many"]
)
async def test_a_question_one_pick_cannot_answer_stays_for_the_chat(
    user_id, client_for, tasks_on, mocker, options, allow_multiple
):
    _, task_id = await _asking(user_id, options=options, allow_multiple=allow_multiple)
    send = mocker.patch.object(answer, "send_to_chat", new=AsyncMock())

    async with client_for(user_id) as client:
        response = await client.post(
            f"/api/tasks/{task_id}/answer", json=_pick("Order deadlines")
        )

    assert response.status_code == 409
    assert response.json()["detail"] == answer.IN_THE_CHAT
    send.assert_not_awaited()


async def test_an_archived_chat_takes_no_answer(user_id, client_for, tasks_on, mocker):
    chat, task_id = await _asking(user_id)
    await ChatSession.prisma().update(
        where={"id": chat}, data={"archivedAt": datetime.now(UTC)}
    )
    send = mocker.patch.object(answer, "send_to_chat", new=AsyncMock())

    async with client_for(user_id) as client:
        response = await client.post(
            f"/api/tasks/{task_id}/answer", json=_pick("Order deadlines")
        )

    assert response.status_code == 409
    send.assert_not_awaited()
