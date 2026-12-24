from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest

from backend.copilot import model
from backend.copilot.markers import append_error_marker
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.stream_registry import CANCELLED_MESSAGE
from backend.copilot.tree import TREE_KEY
from backend.copilot.turn_queue import _refusal

from . import delegated_answer
from .expert_delegation import DELEGATED_TASK_KEY
from .models import ApprovalRequiredResponse, ClarificationNeededResponse

_TREE = "task-tree"
_TASK = ChatMessage(
    role="user",
    content="do it",
    metadata={
        "from_session_id": "delegator",
        DELEGATED_TASK_KEY: True,
        TREE_KEY: _TREE,
    },
)
_THEIRS = ChatMessage(role="user", content="between us")
_CALL = {"id": "a", "function": {"name": "web_search", "arguments": "{}"}}


_CARD = ApprovalRequiredResponse(
    message="Held for the user's approval (review r1); nothing has run yet.",
    tool_name="send_email",
    reason="It sends an email.",
    review_id="r1",
)


def _said(content: str, *calls: dict) -> ChatMessage:
    return ChatMessage(role="assistant", content=content, tool_calls=[*calls] or None)


def _found(content: str = "{}") -> ChatMessage:
    return ChatMessage(role="tool", content=content, tool_call_id="a")


def _thought(content: str = "hm") -> ChatMessage:
    return ChatMessage(role="reasoning", content=content)


async def _answer(
    monkeypatch: pytest.MonkeyPatch, rows: list[ChatMessage]
) -> delegated_answer.SavedAnswer:
    thread = ChatSession.new("user-1", dry_run=False)
    thread.messages = rows
    monkeypatch.setattr(
        delegated_answer, "get_saved_chat_session", AsyncMock(return_value=thread)
    )
    return await delegated_answer.saved_answer("thread", "delegator", "Bea")


@pytest.mark.asyncio
@pytest.mark.parametrize("went_on", [False, True])
@pytest.mark.parametrize(
    "rows, answer, calls",
    [
        pytest.param([_said("The report")], "The report", 0, id="one message"),
        pytest.param(
            [_said("The report", _CALL), _found(), _said("Done.")],
            "The report\n\nDone.",
            1,
            id="a report before its last words",
        ),
        pytest.param(
            [_said("", _CALL), _found(), _thought(), _said("Found it")],
            "Found it",
            1,
            id="what it thought is left out",
        ),
    ],
)
async def test_the_answer_is_all_the_turn_wrote(
    monkeypatch, rows, answer, calls, went_on
):
    after = [_THEIRS, _said("Private", _CALL), _found(), _said("Private")]

    got = await _answer(monkeypatch, [_TASK, *rows, *(after if went_on else [])])

    assert (got.outcome, got.result.response_text) == ("completed", answer)
    assert len(got.result.tool_calls) == calls
    assert (got.asked is not None) is went_on


@pytest.mark.asyncio
async def test_what_it_thought_after_its_last_words_does_not_matter(monkeypatch):
    got = await _answer(monkeypatch, [_TASK, _said("Found it"), _thought()])

    assert (got.outcome, got.result.response_text) == ("completed", "Found it")


@pytest.mark.asyncio
async def test_a_message_taken_up_before_the_answer_leaves_none(monkeypatch):
    got = await _answer(
        monkeypatch, [_TASK, _said("", _CALL), _found(), _THEIRS, _said("Private")]
    )

    assert got.outcome == "refused" and "went on" in got.result.refusal
    assert "Private" not in repr(got.result)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "rows",
    [
        pytest.param([], id="nothing"),
        pytest.param([_said("Let me look", _CALL)], id="its call"),
        pytest.param([_said("Let me look", _CALL), _found()], id="its call's result"),
        pytest.param([_thought()], id="what it thought"),
        pytest.param(
            [
                _said("", _CALL),
                _found(_CARD.model_copy(update={"review_id": None}).model_dump_json()),
            ],
            id="a call that was refused outright",
        ),
    ],
)
async def test_an_answer_that_was_not_saved_is_not_made_up(monkeypatch, rows):
    got = await _answer(monkeypatch, [_TASK, *rows])

    assert got.outcome == "refused"
    assert "couldn't be read" in got.result.refusal
    assert got.result.response_text == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("text", ["", "The report"])
@pytest.mark.parametrize(
    "last, told",
    [
        pytest.param(
            _CARD,
            "Bea waits for the user's approval in that chat. It sends an email.",
            id="a card",
        ),
        pytest.param(
            ClarificationNeededResponse(message="Which week?"),
            "Bea asked the user in that chat: Which week?",
            id="a question",
        ),
    ],
)
async def test_a_turn_that_ends_on_what_it_waits_for_says_so(
    monkeypatch, last, told, text
):
    """Without a word after it. Never as an answer that couldn't be read."""
    rows = [_said(text, _CALL), _found(last.model_dump_json()), _thought()]

    got = await _answer(monkeypatch, [_TASK, *rows])

    assert got.outcome == "completed"
    assert got.result.response_text == (f"{text}\n\n{told}" if text else told)


@pytest.mark.asyncio
async def test_a_task_that_told_of_its_card_is_left_at_that(monkeypatch):
    rows = [_said("", _CALL), _found(_CARD.model_dump_json()), _said("Please approve")]

    got = await _answer(monkeypatch, [_TASK, *rows])

    assert (got.outcome, got.result.response_text) == ("completed", "Please approve")


@pytest.mark.asyncio
@pytest.mark.parametrize("went_on", [False, True])
async def test_a_stop_gives_none_of_the_text(monkeypatch, went_on):
    half = ChatSession.new("user-1", dry_run=False)
    half.messages = [_TASK, _said("Half")]
    append_error_marker(half, CANCELLED_MESSAGE, retryable=False)

    got = await _answer(monkeypatch, [*half.messages, *([_THEIRS] if went_on else [])])

    assert got.outcome == "failed" and got.stopped is not None
    assert got.result.response_text == ""


@pytest.mark.asyncio
async def test_a_turn_that_was_not_started_gives_the_reason(monkeypatch):
    note = ChatMessage(role="assistant", content="No credits", metadata=_refusal(_TREE))

    got = await _answer(monkeypatch, [_TASK, note])

    assert (got.outcome, got.result.refusal) == ("refused", "No credits")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "read", [AsyncMock(return_value=None), AsyncMock(side_effect=RuntimeError("down"))]
)
async def test_a_thread_that_cannot_be_read_gives_no_answer(monkeypatch, read):
    monkeypatch.setattr(delegated_answer, "get_saved_chat_session", read)

    got = await delegated_answer.saved_answer("thread", "delegator", "Bea")

    assert got.outcome == "refused" and "couldn't be read" in got.result.refusal


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "locks, tries", [([True], 1), ([False, False, True], 3), ([False] * 9, 5)]
)
async def test_a_save_that_outlasts_one_try_for_its_lock_is_waited_for(
    monkeypatch, locks, tries
):
    asked: list[str] = []

    @asynccontextmanager
    async def lock(_session_id):
        asked.append("held")
        yield locks[len(asked) - 1]
        asked[-1] = "released"

    async def read(_session_id):
        # Not under the lock: a save would wait for the read.
        assert asked == ["released"] * tries
        return None

    monkeypatch.setattr(model, "_get_session_lock", lock)
    monkeypatch.setattr(model, "_get_session_from_db", read)

    assert await model.get_saved_chat_session("thread") is None
    assert len(asked) == tries


@pytest.mark.asyncio
async def test_a_redis_that_does_not_answer_is_not_waited_for_again(monkeypatch):
    now = 0.0
    tries = 0

    @asynccontextmanager
    async def lock(_session_id):
        nonlocal now, tries
        tries += 1
        now += 180
        yield False

    monkeypatch.setattr(model, "monotonic", lambda: now)
    monkeypatch.setattr(model, "_get_session_lock", lock)
    monkeypatch.setattr(model, "_get_session_from_db", AsyncMock(return_value=None))

    assert await model.get_saved_chat_session("thread") is None
    assert tries == 1
