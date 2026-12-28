from contextlib import asynccontextmanager
from datetime import UTC, datetime
from unittest.mock import AsyncMock, Mock

import pytest

from backend.copilot import model
from backend.copilot.gate.held import _WAKE_KEY, HeldCall, _result_row
from backend.copilot.hidden_rows import HIDDEN_FROM_MODEL_KEY
from backend.copilot.markers import append_error_marker
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.sdk.response_adapter import INTERRUPTED_TOOL_OUTPUT
from backend.copilot.sdk.stream_accumulator import ToolCallEntry
from backend.copilot.stream_registry import CANCELLED_MESSAGE
from backend.copilot.tree import HELD_IN_TREES_KEY, TREE_KEY, root_envelope
from backend.copilot.turn_queue import _refusal
from backend.util import json

from . import delegated_answer
from .expert_delegation import DELEGATED_TASK_KEY, SESSION_MESSAGE_OPENING
from .models import (
    ApprovalRequiredResponse,
    ClarificationNeededResponse,
    WorkspaceFileInfoData,
)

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


_CUT_SHORT = _found(json.dumps(INTERRUPTED_TOOL_OUTPUT))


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
    assert got.task is not None and got.task.content == "do it"
    assert (got.went_on and got.went_on.content) == ("between us" if went_on else None)


@pytest.mark.asyncio
@pytest.mark.parametrize("after", [[], [_THEIRS, _said("Private")]])
async def test_what_it_thought_after_its_last_words_does_not_matter(monkeypatch, after):
    got = await _answer(monkeypatch, [_TASK, _said("Found it"), _thought(), *after])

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
        pytest.param([_said("", _CALL), _CUT_SHORT], id="a call that was cut short"),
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
@pytest.mark.parametrize(
    "first, told",
    [
        pytest.param(0, "couldn't be read", id="its message was not saved"),
        pytest.param(400, "may still be running", id="its message is not loaded"),
    ],
)
async def test_a_named_task_that_is_not_there(monkeypatch, first, told):
    """Only a thread that is loaded from its middle can hold it further back."""
    rows = [
        row.model_copy(update={"sequence": first + index})
        for index, row in enumerate([_THEIRS, _said("Private")])
    ]
    thread = ChatSession.new("user-1", dry_run=False)
    thread.messages = rows
    read = AsyncMock(return_value=thread)
    monkeypatch.setattr(delegated_answer, "get_saved_chat_session", read)

    got = await delegated_answer.saved_answer("thread", "delegator", "Bea", "t-1")

    assert got.outcome == "refused" and told in got.result.refusal
    assert "Private" not in repr(got.result)


@pytest.mark.asyncio
@pytest.mark.parametrize("ends", ["a card", "words", "a stop"])
async def test_a_notice_of_the_platforms_after_it_hides_nothing(monkeypatch, ends):
    notice = ChatMessage(
        role="assistant",
        content="Your schedule was paused",
        metadata={HIDDEN_FROM_MODEL_KEY: True},
    )
    thread = ChatSession.new("user-1", dry_run=False)
    thread.messages = [_TASK, _said("The report", _CALL)]
    if ends == "a stop":
        append_error_marker(thread, CANCELLED_MESSAGE, retryable=False)
    else:
        thread.messages.append(_found(_CARD.model_dump_json()))
    if ends == "words":
        thread.messages.append(_said("Done."))

    got = await _answer(monkeypatch, [*thread.messages, notice])

    assert "schedule" not in repr(got.result)
    if ends == "a stop":
        assert got.outcome == "failed" and got.stopped is not None
    elif ends == "words":
        assert got.result.response_text == "The report\n\nDone."
    else:
        assert "waits for the user's approval" in got.result.response_text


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


def _woken(tree: str) -> ChatMessage:
    metadata = {_WAKE_KEY: True, HELD_IN_TREES_KEY: [tree]}
    return ChatMessage(role="user", content="I answered", metadata=metadata)


def _ran(review_id: str, tree: str) -> ChatMessage:
    call = HeldCall(
        review_id=review_id,
        tool_name="send_email",
        tool_call_id="sdk-1",
        args={},
        envelope=root_envelope(tree),
    )
    late = _result_row(call, "Sent", "approved")
    return ChatMessage(role="user", content=late.content, metadata=late.metadata)


_REPORTED = [
    ChatMessage(role="user", content="mine"),
    _said("Private, from before the task"),
    _TASK,
    _said("The report", _CALL),
    _found(_CARD.model_dump_json()),
    _said("Shall I send it?"),
]


@pytest.mark.asyncio
async def test_a_report_from_before_the_tasks_card_stays_in_the_answer(monkeypatch):
    rows = [*_REPORTED, _woken(_TREE), _ran("r1", _TREE), _said("Sent.")]

    got = await _answer(monkeypatch, rows)

    assert (got.outcome, got.result.response_text) == (
        "completed",
        "The report\n\nShall I send it?\n\nSent.",
    )
    assert len(got.result.tool_calls) == 1


@pytest.mark.asyncio
async def test_a_note_of_the_delegators_does_not_start_the_answer_anew(monkeypatch):
    note = ChatMessage(
        role="user",
        content=f'{SESSION_MESSAGE_OPENING}"delegator">\nby the way\n</session_message>',
        metadata={"from_session_id": "delegator"},
    )
    rows = [_TASK, _said("The report", _CALL), _found(), note, _said("Done.")]

    got = await _answer(monkeypatch, rows)

    assert (got.outcome, got.result.response_text) == (
        "completed",
        "The report\n\nDone.",
    )
    assert len(got.result.tool_calls) == 1


@pytest.mark.asyncio
async def test_a_card_that_was_answered_and_nothing_after_it_is_no_answer(monkeypatch):
    got = await _answer(monkeypatch, [*_REPORTED, _woken(_TREE), _ran("r1", _TREE)])

    assert got.outcome == "refused" and "couldn't be read" in got.result.refusal


@pytest.mark.asyncio
@pytest.mark.parametrize("reported", [_REPORTED, _REPORTED[:3] + [_said("The report")]])
async def test_a_card_of_the_users_bridges_nothing(monkeypatch, reported):
    rows = [*reported, _woken("users-tree"), _ran("r0", "users-tree"), _said("Private")]

    got = await _answer(monkeypatch, rows)

    assert "Private" not in repr(got.result)
    if len(reported) == len(_REPORTED):
        # It still waited for its own card.
        assert got.outcome == "refused"
    else:
        assert got.result.response_text == "The report"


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
async def test_a_save_is_not_waited_for_when_asked_not_to(monkeypatch):
    lock = Mock(side_effect=AssertionError("waited"))
    monkeypatch.setattr(model, "_get_session_lock", lock)
    monkeypatch.setattr(model, "_get_session_from_db", AsyncMock(return_value=None))

    assert await model.get_saved_chat_session("thread", wait_for_save=False) is None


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


@pytest.mark.asyncio
@pytest.mark.parametrize("task", [None, _TASK])
async def test_files_are_not_listed_when_the_task_has_no_known_time(monkeypatch, task):
    """The whole thread's would be listed, those from before the task too."""
    listed = AsyncMock(return_value=[])
    monkeypatch.setattr(delegated_answer, "list_sub_workspace_files", listed)

    files = await delegated_answer.files_of_the_task("user-1", "thread", task, None, [])

    assert files is None
    listed.assert_not_awaited()


@pytest.mark.asyncio
async def test_only_files_the_tasks_own_calls_wrote_are_named(monkeypatch):
    """The user can write one after the rows were read, and its id can be the start of
    one of the task's. Tools and blocks name a file in ways of their own."""
    own = ["id-report", "id-shot", "id-look", "id-block", "id-inner", "id-long"]
    listed = [
        WorkspaceFileInfoData(
            file_id=name, name=name, path=name, mime_type="", size_bytes=1
        )
        for name in (*own, "id-users", "id-rep", "id-old")
    ]
    monkeypatch.setattr(
        delegated_answer, "list_sub_workspace_files", AsyncMock(return_value=listed)
    )
    calls = [
        ToolCallEntry(
            tool_call_id=name, tool_name=name, input={}, output=output, success=None
        )
        for name, output in {
            "write_workspace_file": '{"file_id": "id-report", "replaced_file_id": "id-old"}',
            "browser_screenshot": '{"result": {"file_id": "id-shot"}}',
            "desktop_browser": {"screenshot_file_id": "id-look"},
            "run_block": '{"outputs": {"file_out": ["workspace://id-block#image/png"]}}',
            "bash_exec": json.dumps({"stdout": json.dumps({"file_id": "id-inner"})}),
            "run_agent": '<tool-output-truncated>\n$: {file_id="id-long", rows=[…',
            "deep": "[" * 100_000 + "]" * 100_000,
            "web_search": None,
        }.items()
    ]
    task = _TASK.model_copy(update={"created_at": datetime(2026, 12, 24, tzinfo=UTC)})

    files = await delegated_answer.files_of_the_task(
        "user-1", "thread", task, None, calls
    )

    assert [file.name for file in files or []] == own


@pytest.mark.asyncio
async def test_a_redis_that_cannot_be_reached_is_tried_once(monkeypatch, caplog):
    unreachable = AsyncMock(side_effect=ConnectionError("no redis"))
    monkeypatch.setattr(model, "get_redis_async", unreachable)
    monkeypatch.setattr(model, "_get_session_from_db", AsyncMock(return_value=None))

    assert await model.get_saved_chat_session("thread") is None

    unreachable.assert_awaited_once()
    assert caplog.text.count("Redis unavailable for session lock") == 1
