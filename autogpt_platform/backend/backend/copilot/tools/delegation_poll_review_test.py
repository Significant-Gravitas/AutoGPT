"""Review regressions for polling a background child."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.copilot.background_task import BackgroundChildResult
from backend.copilot.sdk.session_waiter import SessionResult

from ._test_data import mock_session
from .get_sub_session_result import GetSubSessionResultTool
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
@pytest.mark.parametrize("woken", [True, False])
async def test_include_progress_leaves_the_next_step_to_the_wake_guidance(
    monkeypatch, woken: bool
):
    """The launching chat may end its turn, so it isn't told to call again."""
    sub = _running_sub()
    recorded = BackgroundChildResult(parent_session_id="launch-chat")
    monkeypatch.setattr(
        "backend.copilot.tools.get_sub_session_result.background_task_db",
        lambda: MagicMock(background_child_result=AsyncMock(return_value=recorded)),
    )

    async def fake_get(_sid):
        return sub

    async def no_active_session(_sid):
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
        "backend.copilot.tools.get_sub_session_result.wait_for_session_result",
        AsyncMock(return_value=("running", SessionResult())),
    )
    monkeypatch.setattr(
        "backend.copilot.tools.get_sub_session_result._build_progress_snapshot",
        AsyncMock(return_value=None),
    )

    response = await GetSubSessionResultTool()._execute(
        user_id="alice",
        session=_session("alice", session_id="launch-chat" if woken else "other-chat"),
        sub_session_id="child-1",
        wait_if_running=0,
        include_progress=True,
    )

    message = response.message or ""
    assert ("this chat is woken" in message) == woken
    assert ("Nothing wakes this chat" in message) == (not woken)
    assert ("keep polling" in message) == (not woken)
    assert "Call again" not in message


def test_wait_if_running_schema_does_not_advertise_the_alias():
    description = GetSubSessionResultTool().parameters["properties"]["wait_if_running"][
        "description"
    ]
    assert "wait_for_result" not in description
