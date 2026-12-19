"""A whitelist that grants the building guide can load it on the baseline engine."""

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.copilot.baseline import service
from backend.copilot.baseline.service_cancellation_test import baseline_io
from backend.copilot.context import set_execution_context
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.permissions import CopilotPermissions
from backend.copilot.tools import execute_tool

__all__ = ["baseline_io"]


@pytest.mark.asyncio
async def test_a_whitelist_without_building_mode_still_loads_the_guide(
    monkeypatch: pytest.MonkeyPatch, baseline_io: list[ChatSession]
) -> None:
    """``create_agent`` refuses until the guide is read, and with building mode
    left off the list, the guide is the only way to read it."""
    session = ChatSession.new("user-1", dry_run=False)
    session.title = "Weekly report"
    session.messages = [
        ChatMessage(role="user", content="What can you build for me?"),
        ChatMessage(role="assistant", content="Workflows that run on their own."),
    ]
    whitelist = CopilotPermissions(
        tools=["get_agent_building_guide", "create_agent", "find_library_agent"],
        tools_exclude=False,
    )
    contexts: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def record(*args: Any, **kwargs: Any) -> None:
        contexts.append((args, kwargs))
        set_execution_context(*args, **kwargs)

    stream = MagicMock()
    stream.__aiter__.return_value = []
    stream.close = AsyncMock()
    monkeypatch.setattr(service, "call_provider_stream", AsyncMock(return_value=stream))
    for name in (
        "download_transcript",
        "clear_pending_question",
        "capture_chat_turn",
        "_refresh_follow_up_warm_context",
    ):
        monkeypatch.setattr(service, name, AsyncMock(return_value=None))
    monkeypatch.setattr(
        service, "build_skills_update_notice", AsyncMock(return_value="")
    )
    monkeypatch.setattr(service, "set_execution_context", record)

    async with asyncio.timeout(10):
        async for _ in service.stream_chat_completion_baseline(
            session.session_id,
            message="Build me a workflow that emails me a weekly report.",
            user_id=session.user_id,
            session=session,
            is_user_message=True,
            permissions=whitelist,
        ):
            pass

    found = next((c for c in reversed(contexts) if "hidden_tools" in c[1]), None)
    assert found is not None, "no execution context carried hidden_tools"
    args, kwargs = found
    set_execution_context(*args, **kwargs)
    result = await execute_tool(
        "run_capability",
        {"id": "tool:get_agent_building_guide"},
        session.user_id,
        session,
        "call-guide",
        disabled_groups=(),
        disabled_tools=(),
    )

    assert result.success, result.output
    assert "## Agent Generation Guide" in str(result.output)
