"""The same gated call twice in one parallel batch on the Claude Agent SDK
engine, against the real Postgres and Redis.

The model sends two identical calls in one message. The dispatcher is marked
read-only, so the CLI runs both at once through the in-process MCP server, and
both park under one review id (it is hashed from the chat, the user, the tool
and the arguments) at the same moment.
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, PropertyMock

import pytest
import pytest_asyncio
from mcp.shared.memory import create_connected_server_and_client_session
from prisma.models import PendingHumanReview

from backend.copilot.capabilities.registry import reset_registry
from backend.copilot.gate import held
from backend.copilot.model import (
    ChatMessage,
    ChatSession,
    get_chat_session,
    update_session_autopilot_mode,
    upsert_chat_session,
)
from backend.copilot.sdk.tool_adapter import (
    create_copilot_mcp_server,
    set_execution_context,
)
from backend.copilot.tools.chat_platform import PostToChatPlatformTool
from backend.copilot.tree import root_envelope
from backend.data.db_accessors import review_db
from backend.data.expert_task_fixtures import task_user
from backend.data.human_review_db_test import both_read_before_either_writes

pytestmark = pytest.mark.asyncio(loop_scope="session")

_SENT_ARGS = {
    "id": "tool:post_to_chat_platform",
    "input": {"platform": "discord", "target": "dm", "content": "Ship it"},
}
_CALL_IDS = ("toolu_01ShipItFirst", "toolu_01ShipItSecond")
_ALREADY_WAITING = "This exact call is already waiting for the user's approval."


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def the_gate(mocker):
    """Approvals on (the gate asks in ask_first), and a chat platform this
    deployment can post to, so the dispatcher finds the tool by its id."""
    mocker.patch(
        "backend.copilot.gate.is_feature_enabled", AsyncMock(return_value=True)
    )
    mocker.patch.object(
        PostToChatPlatformTool,
        "is_available",
        new_callable=PropertyMock,
        return_value=True,
    )
    reset_registry()
    yield
    reset_registry()


async def test_the_same_call_twice_at_once_opens_one_card_and_says_it_waits(
    user_id, mocker, caplog
):
    """Both calls read no card and both create it, so the second create fails
    on the card's id. The call that loses the race is told this exact call is
    already waiting, as it is when the two come a moment apart, never that
    the approval could not be recorded; one card and one held call stay, and
    nothing is logged as an error."""
    session = await _ask_first_chat(user_id)
    both_read_before_either_writes(mocker)

    with caplog.at_level(logging.ERROR):
        replies = await asyncio.wait_for(_both_at_once(user_id, session), timeout=30)

    assert sorted(_ALREADY_WAITING in reply for reply in replies) == [False, True]
    assert all(reply.startswith("Held for the user's approval") for reply in replies)
    [row] = await PendingHumanReview.prisma().find_many(
        where={"chatSessionId": session.session_id}
    )
    cards = await review_db().get_reviews_by_node_exec_ids([row.nodeExecId], user_id)
    [call] = (await held._held(session.session_id)).values()
    assert call.review_id == row.nodeExecId
    assert call.tool_call_id == cards[row.nodeExecId].payload["tool_call_id"]
    assert call.tool_call_id in _CALL_IDS
    [losing] = [reply for reply in replies if _ALREADY_WAITING in reply]
    assert _names_the_card_call(losing, call.tool_call_id)
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR] == []


async def test_the_same_call_a_moment_later_is_told_which_call_the_result_names(
    user_id,
):
    """The second call finds the first one's card waiting. Its result will
    name the first call, so the reply says so, never "this call"."""
    session = await _ask_first_chat(user_id)

    first = await _one_call(user_id, session, _CALL_IDS[0])
    second = await _one_call(user_id, session, _CALL_IDS[1])

    assert _ALREADY_WAITING not in first and "naming this call" in first
    assert _ALREADY_WAITING in second
    assert _names_the_card_call(second, _CALL_IDS[0])


def _names_the_card_call(reply: str, card_call_id: str) -> bool:
    return f"naming call {card_call_id}" in reply and "naming this call" not in reply


async def _ask_first_chat(user_id: str) -> ChatSession:
    session = await upsert_chat_session(ChatSession.new(user_id=user_id, dry_run=False))
    await update_session_autopilot_mode(session.session_id, user_id, "ask_first")
    reloaded = await get_chat_session(session.session_id, user_id)
    assert reloaded is not None
    reloaded.messages.append(ChatMessage(role="user", content="Post 'Ship it'"))
    return await upsert_chat_session(reloaded)


async def _one_call(user_id: str, session: ChatSession, call_id: str) -> str:
    """One call through the in-process MCP server; what it tells the model."""
    set_execution_context(
        user_id,
        session,
        envelope=root_envelope("turn-1", session_id=session.session_id),
    )
    try:
        server = create_copilot_mcp_server()["instance"]
        async with create_connected_server_and_client_session(server) as client:
            result = await client.call_tool(
                "run_capability", _SENT_ARGS, meta={"claudecode/toolUseId": call_id}
            )
    finally:
        set_execution_context(None, None)
    return json.loads(result.content[0].text)["message"]


async def _both_at_once(user_id: str, session: ChatSession) -> list[str]:
    """The two calls through the in-process MCP server at once, each named in
    its request's ``_meta`` as the CLI names it. What each tells the model."""
    set_execution_context(
        user_id,
        session,
        envelope=root_envelope("turn-1", session_id=session.session_id),
    )
    try:
        server = create_copilot_mcp_server()["instance"]
        async with create_connected_server_and_client_session(server) as client:
            results = await asyncio.gather(
                *(
                    client.call_tool(
                        "run_capability",
                        _SENT_ARGS,
                        meta={"claudecode/toolUseId": call_id},
                    )
                    for call_id in _CALL_IDS
                )
            )
    finally:
        set_execution_context(None, None)
    return [json.loads(result.content[0].text)["message"] for result in results]
