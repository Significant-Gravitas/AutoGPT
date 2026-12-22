"""Review regressions for background delegation polling and copy."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.copilot.background_task import BackgroundChildResult
from backend.copilot.sdk.session_waiter import SessionResult

from .delegate_to_expert import DelegateToExpertTool
from .get_sub_session_result import GetSubSessionResultTool
from .sub_session_test import _session


def _running_sub() -> MagicMock:
    sub = MagicMock(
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

    assert "wakes this chat" in (launcher.message or "")
    assert "Nothing wakes this chat" not in (launcher.message or "")
    assert "Nothing wakes this chat" in (other.message or "")
    assert "wakes this chat" not in (other.message or "").replace(
        "Nothing wakes this chat", ""
    )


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
