"""The workflow actions the baseline engine offers the provider on a turn."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.copilot.baseline import service
from backend.copilot.baseline.service_cancellation_test import baseline_io
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.permissions import CopilotPermissions

__all__ = ["baseline_io"]

BUILD_ACTIONS = {"create", "edit", "validate", "fix"}


@pytest.mark.asyncio
@pytest.mark.parametrize("use_local", [False, True], ids=["sdk", "no-sdk"])
async def test_build_actions_are_offered_where_start_building_opens_them_in_turn(
    monkeypatch: pytest.MonkeyPatch, baseline_io: list[ChatSession], use_local: bool
) -> None:
    """With the SDK, start_building ends the turn, so the build actions wait for
    the next one; without it, the guide loads mid-turn and they run at once."""
    offered = await _offered_actions(monkeypatch, use_local=use_local)

    assert "start_building" in offered
    assert offered & BUILD_ACTIONS == (BUILD_ACTIONS if use_local else set())


@pytest.mark.asyncio
async def test_an_action_the_permissions_deny_is_not_offered(
    monkeypatch: pytest.MonkeyPatch, baseline_io: list[ChatSession]
) -> None:
    offered = await _offered_actions(
        monkeypatch,
        use_local=False,
        permissions=CopilotPermissions(tools=["run_agent"], tools_exclude=True),
    )

    assert "find" in offered and "run" not in offered


async def _offered_actions(
    monkeypatch: pytest.MonkeyPatch,
    *,
    use_local: bool,
    permissions: CopilotPermissions | None = None,
) -> set[str]:
    monkeypatch.setattr(
        service, "config", service.config.model_copy(update={"use_local": use_local})
    )
    session = ChatSession.new("user-1", dry_run=False)
    session.title = "Weekly report"
    session.messages.append(ChatMessage(role="user", content="Build me a workflow"))
    stream = MagicMock()
    stream.__aiter__.return_value = []
    stream.close = AsyncMock()
    provider = AsyncMock(return_value=stream)
    monkeypatch.setattr(service, "call_provider_stream", provider)

    async with asyncio.timeout(10):
        async for _ in service.stream_chat_completion_baseline(
            session.session_id,
            user_id="user-1",
            session=session,
            is_user_message=False,
            permissions=permissions,
        ):
            pass

    assert provider.await_args is not None
    [workflow] = [
        tool
        for tool in provider.await_args.kwargs["tools"]
        if tool["function"]["name"] == "workflow"
    ]
    return set(workflow["function"]["parameters"]["properties"]["action"]["enum"])
