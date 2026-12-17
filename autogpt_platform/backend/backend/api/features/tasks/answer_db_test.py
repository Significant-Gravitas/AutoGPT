"""A question answered on Home by picking one of its options, against the real
database: the pick goes to the chat as the person's answer, in the words the
chat's own question card sends, and only while that question still stands."""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from prisma.enums import ExpertTaskStatus
from prisma.models import ChatMessage, ChatSession

from backend.copilot import db as chat_db
from backend.data import expert_task_reads
from backend.data.expert_task_fixtures import new_chat, new_task, task_draft

from . import answer, card_copy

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

    assert first.status_code == 200
    assert first.json()["id"] == task_id
    sent = send.await_args_list[0].kwargs
    assert sent["user_id"] == user_id and sent["session_id"] == chat
    # The chat's own question card sends these words for one question and
    # one pick: QuestionDock/__tests__/helpers.test.ts pins the same text.
    assert sent["message"] == (
        "**Here are my answers:**\n\n"
        "> Which headline?\n\n"
        "A short thank-you\n\n"
        "Please proceed."
    )


async def test_a_sent_pick_closes_the_question(user_id, client_for, tasks_on, mocker):
    """The answer can wait in the turn queue, or behind a running turn, for a
    while: the question is closed once it is sent, so Home stops offering it
    and a second pick, from another tab, sends nothing."""
    chat, task_id = await _asking(user_id)
    send = mocker.patch.object(answer, "send_to_chat", new=AsyncMock())

    async with client_for(user_id) as client:
        first = await client.post(
            f"/api/tasks/{task_id}/answer", json=_pick("Order deadlines")
        )
        second = await client.post(
            f"/api/tasks/{task_id}/answer", json=_pick("A short thank-you")
        )

    assert first.status_code == 200
    assert second.status_code == 409
    assert second.json()["detail"] == answer.ANSWERED
    assert send.await_count == 1
    stored = await ChatSession.prisma().find_unique(where={"id": chat})
    assert stored is not None and "pending_question" not in (stored.metadata or {})


async def test_a_question_asked_again_while_the_pick_was_sent_stays_open(
    user_id, client_for, tasks_on, mocker
):
    """Only the question the pick answered is closed: one the chat asked in
    the meantime still waits for its own answer."""
    chat, task_id = await _asking(user_id)

    async def ask_again(**_):
        await chat_db.set_session_pending_question(
            chat, user_id, "Which day?", ASKED + timedelta(hours=1), options=OPTIONS
        )

    mocker.patch.object(answer, "send_to_chat", new=AsyncMock(side_effect=ask_again))

    async with client_for(user_id) as client:
        response = await client.post(
            f"/api/tasks/{task_id}/answer", json=_pick("Order deadlines")
        )

    assert response.status_code == 200
    stored = await ChatSession.prisma().find_unique(where={"id": chat})
    assert stored is not None
    assert (stored.metadata or {})["pending_question"]["text"] == "Which day?"


async def test_a_pick_that_was_not_sent_leaves_the_question_open(
    user_id, client_for, tasks_on, mocker
):
    chat, task_id = await _asking(user_id)
    refused = HTTPException(status_code=429, detail="Usage limit reached")
    mocker.patch.object(answer, "send_to_chat", new=AsyncMock(side_effect=refused))

    async with client_for(user_id) as client:
        response = await client.post(
            f"/api/tasks/{task_id}/answer", json=_pick("Order deadlines")
        )

    assert response.status_code == 429
    stored = await ChatSession.prisma().find_unique(where={"id": chat})
    assert stored is not None and "pending_question" in (stored.metadata or {})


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


def _one_long_row() -> list[tuple[str, str]]:
    return [("assistant", "x" * (card_copy.ASKING_TEXT_MAX_CHARS + 1))]


def _draft_then_many_short_rows() -> list[tuple[str, str]]:
    """A turn that writes the draft, then a line between each of many tool
    calls: each line after a tool result is a row of its own."""
    rows = [("assistant", "Here is the draft. Use code THANKS20 at checkout.")]
    for n in range(expert_task_reads.ASKING_TEXT_ROWS + 1):
        rows += [("tool", '{"ok": true}'), ("assistant", f"Checked contact {n}.")]
    return rows


@pytest.mark.parametrize(
    "written",
    [_one_long_row, _draft_then_many_short_rows],
    ids=["too_long", "more_rows_than_read"],
)
async def test_a_question_about_more_than_home_can_show_is_answered_in_the_chat(
    user_id, client_for, tasks_on, mocker, written
):
    """The card offers no choices when what the Expert wrote when it asked
    is too long to show, or more than was read (the draft first, then many
    short lines): a pick sent anyway, from a card read before, is turned
    away the same way."""
    chat, task_id = await _asking(user_id)
    for n, (role, content) in enumerate(written(), start=1):
        await ChatMessage.prisma().create(
            data={"sessionId": chat, "role": role, "content": content, "sequence": n}
        )
    send = mocker.patch.object(answer, "send_to_chat", new=AsyncMock())

    async with client_for(user_id) as client:
        response = await client.post(
            f"/api/tasks/{task_id}/answer", json=_pick("Order deadlines")
        )
        feed = (await client.get("/api/tasks/home")).json()

    assert response.status_code == 409
    assert response.json()["detail"] == answer.IN_THE_CHAT
    send.assert_not_awaited()
    [card] = feed["cards"]
    assert card["options"] == [] and card["context"] is None


async def test_home_shows_what_a_question_is_about(user_id, client_for, tasks_on):
    chat, _ = await _asking(user_id)
    await ChatMessage.prisma().create(
        data={
            "sessionId": chat,
            "role": "assistant",
            "content": "Order by December 16 for delivery before the holidays.",
            "sequence": 1,
        }
    )

    async with client_for(user_id) as client:
        feed = (await client.get("/api/tasks/home")).json()

    [card] = feed["cards"]
    assert card["options"] == OPTIONS
    assert card["context"] == "Order by December 16 for delivery before the holidays."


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
