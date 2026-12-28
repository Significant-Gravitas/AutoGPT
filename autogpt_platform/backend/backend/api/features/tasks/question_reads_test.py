"""Which chats Home reads the asked questions for, and what a failed read
costs. The read itself is faked; no database."""

from collections.abc import Sequence

import pytest

from backend.copilot.tasks.words import QUESTION, approvals_line
from backend.data.expert_task_reads import TaskChat

from . import question_reads
from .feed_fixtures import S, chat_row, task_row

_OPENING = ["Which product outcome should I start with?", "Which calendar?"]


class _Reads:
    """A stand-in for ``get_asked_questions`` that records the chats it was
    asked for and answers *found* for them."""

    def __init__(self, found: dict[str, list[str]]):
        self.found = found
        self.asked: list[list[str]] = []

    async def __call__(
        self, user_id: str, session_ids: Sequence[str], scope: object = None
    ) -> dict[str, list[str]]:
        self.asked.append(list(session_ids))
        return {sid: self.found[sid] for sid in session_ids if sid in self.found}


@pytest.fixture
def reads(monkeypatch) -> _Reads:
    fake = _Reads(
        {
            "chat-open": _OPENING,
            "chat-joined": ["Which folder first?", "Which name?"],
        }
    )
    monkeypatch.setattr(
        question_reads.expert_task_questions, "get_asked_questions", fake
    )
    return fake


async def test_only_chats_waiting_on_an_answer_their_stored_ask_cannot_say_are_read(
    reads,
):
    """An opening question card (nothing stored) and several questions
    stored joined are read; a single stored question, a task waiting on
    something else, one not waiting on the person and a chat that was not
    read are not, and come back as they were."""
    tasks = [
        task_row("open", S.NEEDS_YOU, waiting_on=QUESTION),
        task_row("joined", S.NEEDS_YOU, waiting_on=QUESTION),
        task_row("single", S.NEEDS_YOU, waiting_on=QUESTION),
        task_row("approvals", S.NEEDS_YOU, waiting_on=approvals_line(2)),
        task_row("working", S.WORKING, waiting_on=QUESTION),
        task_row("stuck", S.STUCK, waiting_on=QUESTION),
        task_row("unread", S.NEEDS_YOU, waiting_on=QUESTION),
    ]
    chats = {
        "chat-open": chat_row("chat-open"),
        "chat-joined": chat_row(
            "chat-joined", question="Which folder first?; Which name?"
        ),
        "chat-single": chat_row("chat-single", question="Which list?"),
        "chat-approvals": chat_row("chat-approvals"),
        "chat-working": chat_row("chat-working"),
        "chat-stuck": chat_row("chat-stuck"),
    }

    filled = await question_reads.with_asked_questions("u1", tasks, chats)

    assert reads.asked == [["chat-joined", "chat-open"]]
    assert filled["chat-open"].questions == _OPENING
    assert filled["chat-joined"].questions == ["Which folder first?", "Which name?"]
    assert filled["chat-joined"].question == "Which folder first?; Which name?"
    for session_id in ("chat-single", "chat-approvals", "chat-working", "chat-stuck"):
        assert filled[session_id] is chats[session_id]
    assert "chat-unread" not in filled


async def test_a_chat_the_read_found_nothing_for_stays_as_it_was(reads):
    tasks = [task_row("quiet", S.NEEDS_YOU, waiting_on=QUESTION)]
    chats = {"chat-quiet": chat_row("chat-quiet")}

    filled = await question_reads.with_asked_questions("u1", tasks, chats)

    assert reads.asked == [["chat-quiet"]]
    assert filled["chat-quiet"] is chats["chat-quiet"]
    assert filled["chat-quiet"].questions == []


async def test_with_no_task_waiting_on_an_unclear_ask_nothing_is_read(reads):
    """The chat and task pages pass no tasks: the wrapper reads nothing."""
    chats = {"chat-open": chat_row("chat-open")}

    assert await question_reads.with_asked_questions("u1", [], chats) is chats
    assert reads.asked == []


async def test_a_failed_read_costs_the_headline_never_the_page(monkeypatch):
    """The read raising leaves every chat as read, so the card keeps
    "I need your answer in the chat." and Home still loads."""

    async def unreachable(user_id: str, session_ids: Sequence[str]):
        raise RuntimeError("database unreachable")

    monkeypatch.setattr(
        question_reads.expert_task_questions, "get_asked_questions", unreachable
    )
    tasks = [task_row("open", S.NEEDS_YOU, waiting_on=QUESTION)]
    chats: dict[str, TaskChat] = {"chat-open": chat_row("chat-open")}

    filled = await question_reads.with_asked_questions("u1", tasks, chats)

    assert filled is chats
    assert filled["chat-open"].questions == []
