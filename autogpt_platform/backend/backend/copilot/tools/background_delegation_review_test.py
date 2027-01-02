"""Review regressions for background delegation polling and copy."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.copilot.background_task import BackgroundChildResult
from backend.copilot.gate.held import HeldCall, _result_row
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.sdk.session_waiter import SessionResult

from ._test_data import mock_session
from .delegate_to_expert import DelegateToExpertTool
from .get_sub_session_result import GetSubSessionResultTool
from .models import ApprovalRequiredResponse, SubSessionStatusResponse
from .sub_session_test import _session


def _running_sub() -> MagicMock:
    sub = mock_session(
        user_id="alice",
        organization_id=None,
        team_id=None,
        expert_id=None,
        messages=[],
    )
    sub.metadata.delegated_by_session_id = None
    return sub


@pytest.mark.asyncio
async def test_only_the_launching_chat_is_told_it_will_be_woken(monkeypatch):
    sub = _running_sub()

    async def fake_get(_sid):
        return sub

    async def no_active_session(_sid):
        return None

    recorded = BackgroundChildResult(parent_session_id="launch-chat")
    monkeypatch.setattr(
        "backend.copilot.tools.get_sub_session_result.get_chat_session",
        fake_get,
    )
    monkeypatch.setattr(
        "backend.copilot.tools.get_sub_session_result.stream_registry.get_session",
        no_active_session,
    )
    monkeypatch.setattr(
        "backend.copilot.tools.get_sub_session_result.background_task_db",
        lambda: MagicMock(background_child_result=AsyncMock(return_value=recorded)),
    )
    monkeypatch.setattr(
        "backend.copilot.tools.get_sub_session_result.wait_for_session_result",
        AsyncMock(return_value=("running", SessionResult())),
    )

    launcher = await GetSubSessionResultTool()._execute(
        user_id="alice",
        session=_session("alice", session_id="launch-chat"),
        sub_session_id="child-1",
        wait_if_running=0,
    )
    other = await GetSubSessionResultTool()._execute(
        user_id="alice",
        session=_session("alice", session_id="other-chat"),
        sub_session_id="child-1",
        wait_if_running=0,
    )

    assert "this chat is woken" in (launcher.message or "")
    assert "Nothing wakes this chat" not in (launcher.message or "")
    assert "Nothing wakes this chat" in (other.message or "")
    assert "this chat is woken" not in (other.message or "")


@pytest.mark.asyncio
async def test_a_busy_resumed_thread_is_a_refusal(monkeypatch):
    from backend.copilot.tools.delegate_to_expert import start_background_delegation

    target = MagicMock()
    target.name = "Bea"
    monkeypatch.setattr(
        "backend.copilot.tools.delegate_to_expert.start_background_subtask",
        AsyncMock(side_effect=ValueError("The subtask already has work in progress.")),
    )
    monkeypatch.setattr(
        "backend.copilot.tools.delegate_to_expert._caller_name",
        AsyncMock(return_value="Ari"),
    )
    monkeypatch.setattr(
        "backend.copilot.tools.delegate_to_expert.is_card_retry",
        lambda *_args, **_kwargs: False,
    )

    result = await start_background_delegation(
        user_id="alice",
        session=_session("alice"),
        target=target,
        prompt="more",
    )

    assert "already has work in progress" in (result.message or "")
    assert "fresh thread" in (result.message or "")


@pytest.mark.asyncio
async def test_a_named_background_task_is_read_instead_of_the_latest(monkeypatch):
    sub = _running_sub()
    seen: list[tuple[str, str, str | None]] = []

    async def fake_get(_sid):
        return sub

    async def no_active_session(_sid):
        return None

    async def read(session_id, user_id, task_id=None):
        seen.append((session_id, user_id, task_id))
        if task_id == "task-a":
            return BackgroundChildResult(
                outcome="completed",
                response_text="Answer A",
                parent_session_id="launch-chat",
            )
        return None

    monkeypatch.setattr(
        "backend.copilot.tools.get_sub_session_result.get_chat_session",
        fake_get,
    )
    monkeypatch.setattr(
        "backend.copilot.tools.get_sub_session_result.stream_registry.get_session",
        no_active_session,
    )
    monkeypatch.setattr(
        "backend.copilot.tools.get_sub_session_result.background_task_db",
        lambda: MagicMock(background_child_result=read),
    )
    monkeypatch.setattr(
        "backend.copilot.tools.get_sub_session_result._sub_workspace_files",
        AsyncMock(return_value=None),
    )

    found = await GetSubSessionResultTool()._execute(
        user_id="alice",
        session=_session("alice", session_id="launch-chat"),
        sub_session_id="child-1",
        wait_if_running=0,
        background_task_id="task-a",
    )
    missing = await GetSubSessionResultTool()._execute(
        user_id="alice",
        session=_session("alice", session_id="launch-chat"),
        sub_session_id="child-1",
        wait_if_running=0,
        background_task_id="task-missing",
    )

    assert seen == [
        ("child-1", "alice", "task-a"),
        ("child-1", "alice", "task-missing"),
    ]
    assert found.status == "completed"
    assert "Answer A" in (found.response or found.message or "")
    assert "not found" in (missing.message or "")


@pytest.mark.asyncio
async def test_a_fresh_thread_is_removed_when_the_post_create_read_fails(monkeypatch):
    from backend.copilot.tools.delegate_to_expert import start_background_delegation

    discarded: list[str] = []

    async def open_thread(*_args, **_kwargs):
        return "fresh-thread"

    async def missing_read(_thread_id, _user_id=None):
        return None

    async def discard(thread_id, user_id):
        discarded.append(thread_id)

    async def launch(*_args, **kwargs):
        await kwargs["open_delegated_child"]()
        raise AssertionError("launch should not continue")

    target = MagicMock()
    target.name = "Bea"
    target.id = "expert-b"
    monkeypatch.setattr(
        "backend.copilot.tools.delegate_to_expert.open_delegation_thread",
        open_thread,
    )
    monkeypatch.setattr(
        "backend.copilot.tools.delegate_to_expert.get_chat_session",
        missing_read,
    )
    monkeypatch.setattr(
        "backend.copilot.tools.delegate_to_expert._discard_thread",
        discard,
    )
    monkeypatch.setattr(
        "backend.copilot.tools.delegate_to_expert.start_background_subtask",
        launch,
    )
    monkeypatch.setattr(
        "backend.copilot.tools.delegate_to_expert._caller_name",
        AsyncMock(return_value="Ari"),
    )
    monkeypatch.setattr(
        "backend.copilot.tools.delegate_to_expert.is_card_retry",
        lambda *_args, **_kwargs: False,
    )

    result = await start_background_delegation(
        user_id="alice",
        session=_session("alice"),
        target=target,
        prompt="do the thing",
    )
    assert "could not be opened" in (result.message or "")
    assert discarded == ["fresh-thread"]


@pytest.mark.asyncio
async def test_a_resumed_thread_stays_when_the_post_create_read_fails(monkeypatch):
    from backend.copilot.tools.delegate_to_expert import start_background_delegation

    discarded: list[str] = []

    async def missing_read(_thread_id, _user_id=None):
        return None

    async def discard(thread_id, user_id):
        discarded.append(thread_id)

    async def launch(*_args, **kwargs):
        await kwargs["open_delegated_child"]()
        raise AssertionError("launch should not continue")

    target = MagicMock()
    target.name = "Bea"
    target.id = "expert-b"
    monkeypatch.setattr(
        "backend.copilot.tools.delegate_to_expert._resolve_session",
        AsyncMock(return_value="kept-thread"),
    )
    monkeypatch.setattr(
        "backend.copilot.tools.delegate_to_expert.get_chat_session",
        missing_read,
    )
    monkeypatch.setattr(
        "backend.copilot.tools.delegate_to_expert._discard_thread",
        discard,
    )
    monkeypatch.setattr(
        "backend.copilot.tools.delegate_to_expert.start_background_subtask",
        launch,
    )
    monkeypatch.setattr(
        "backend.copilot.tools.delegate_to_expert._caller_name",
        AsyncMock(return_value="Ari"),
    )

    result = await start_background_delegation(
        user_id="alice",
        session=_session("alice"),
        target=target,
        prompt="more",
        delegated_session_id="kept-thread",
    )
    assert "could not be opened" in (result.message or "")
    assert discarded == []


def test_delegate_background_copy_asks_only_when_the_user_asked():
    tool = DelegateToExpertTool()
    assert "only if the user asked" in tool.description
    assert "woken" in tool.description
    assert (
        "Only if the user asks"
        in tool.parameters["properties"]["background"]["description"]
    )
    wait = GetSubSessionResultTool().parameters["properties"]["wait_if_running"][
        "description"
    ]
    assert "wait_for_result" not in wait


def _reused_teammate_thread() -> ChatSession:
    """A teammate's thread with a task from this chat, then a message of the user's."""
    thread = ChatSession.new(
        "alice", dry_run=False, expert_id="expert-b", session_id="child-1"
    )
    thread.metadata.delegated_by_session_id = "launch-chat"
    thread.messages = [
        ChatMessage(
            role="user",
            content="Research it",
            sequence=0,
            metadata={"from_session_id": "launch-chat"},
        ),
        ChatMessage(role="user", content="And something else", sequence=1),
        ChatMessage(role="assistant", content="Answer to the user", sequence=2),
    ]
    return thread


def _patch_teammate_poll(monkeypatch, read: AsyncMock) -> None:
    module = "backend.copilot.tools.get_sub_session_result"
    for name, stub in (
        ("get_chat_session", AsyncMock(return_value=_reused_teammate_thread())),
        ("stream_registry.get_session", AsyncMock(return_value=None)),
        ("reaches_chat", AsyncMock(return_value=True)),
        ("still_reaches", AsyncMock(return_value=True)),
        ("_delegated_expert_info", AsyncMock(return_value=None)),
        ("_sub_workspace_files", AsyncMock(return_value=None)),
        ("files_of_the_task", AsyncMock(return_value=None)),
        ("background_task_db", lambda: MagicMock(background_child_result=read)),
    ):
        monkeypatch.setattr(f"{module}.{name}", stub)
    # A task that isn't in the loaded rows is looked for in the saved copy.
    monkeypatch.setattr(
        "backend.copilot.tools.delegated_answer.get_saved_chat_session",
        AsyncMock(return_value=None),
    )


@pytest.mark.parametrize("outcome", ["completed", "cancelled"])
@pytest.mark.asyncio
async def test_a_settled_background_record_answers_after_the_thread_moved_on(
    monkeypatch, outcome
):
    """The record says how the task ended, so later rows in the teammate's
    thread don't turn it into an unreadable task."""
    record = BackgroundChildResult(
        outcome=outcome,
        response_text="Recorded answer" if outcome == "completed" else "",
        parent_session_id="launch-chat",
    )
    _patch_teammate_poll(monkeypatch, AsyncMock(return_value=record))

    polled = await GetSubSessionResultTool()._execute(
        user_id="alice",
        session=_session("alice", session_id="launch-chat"),
        sub_session_id="child-1",
        wait_if_running=0,
    )

    assert isinstance(polled, SubSessionStatusResponse)
    assert "went on" not in (polled.message or "")
    if outcome == "completed":
        assert polled.status == "completed"
        assert polled.response == "Recorded answer"
    else:
        assert "cancelled" in (polled.message or "")


@pytest.mark.asyncio
async def test_a_task_asked_for_by_name_is_not_read_from_a_background_record(
    monkeypatch,
):
    """``task_id`` names a turn of the thread; a background task that ran there
    later must not be handed back in its place."""
    read = AsyncMock(
        return_value=BackgroundChildResult(
            outcome="completed", response_text="A later background answer"
        )
    )
    _patch_teammate_poll(monkeypatch, read)

    polled = await GetSubSessionResultTool()._execute(
        user_id="alice",
        session=_session("alice", session_id="launch-chat"),
        sub_session_id="child-1",
        task_id="an-earlier-task",
        wait_if_running=0,
    )

    read.assert_not_awaited()
    assert "A later background answer" not in polled.model_dump_json()


@pytest.mark.parametrize("card_state", ["waiting", "answered", "none"])
@pytest.mark.asyncio
async def test_a_task_that_stopped_on_an_approval_card_says_so(monkeypatch, card_state):
    """The record reads ``completed``, and what follows an approval neither
    joins it nor wakes this chat."""
    card = ApprovalRequiredResponse(
        message="Waiting for approval.",
        review_id="card-1",
        tool_name="send_email",
        reason="Sends an email.",
    ).model_dump_json()
    rows = [
        ChatMessage(role="tool", content='{"type": "error"}', tool_call_id="a"),
        ChatMessage(role="tool", content="plain text", tool_call_id="b"),
    ]
    if card_state != "none":
        rows.append(ChatMessage(role="tool", content=card, tool_call_id="c"))
    if card_state == "answered":
        sent = _result_row(
            HeldCall(
                review_id="card-1",
                tool_name="send_email",
                tool_call_id="sdk-1",
                args={},
            ),
            "Sent",
            "approved",
        )
        rows.append(
            ChatMessage(role="user", content=sent.content, metadata=sent.metadata)
        )
    record = BackgroundChildResult(
        outcome="completed",
        response_text="Before the email.",
        turn_results=rows,
        parent_session_id="launch-chat",
    )
    _patch_teammate_poll(monkeypatch, AsyncMock(return_value=record))

    polled = await GetSubSessionResultTool()._execute(
        user_id="alice",
        session=_session("alice", session_id="launch-chat"),
        sub_session_id="child-1",
        wait_if_running=0,
    )

    assert isinstance(polled, SubSessionStatusResponse)
    assert (polled.response or "").startswith("Before the email.")
    noted = "approval in that chat" in (polled.response or "")
    assert noted is (card_state == "waiting")
