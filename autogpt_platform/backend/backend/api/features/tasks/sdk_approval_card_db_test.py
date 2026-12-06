"""An approval card parked on the Claude Agent SDK engine becomes its task's
ask, end to end, against the real Postgres and Redis.

The call goes the way the engine sends it: the CLI's PreToolUse hook, the
in-process MCP server, the tool's handler and the gate in ``BaseTool``. The
rows are saved through the engine's response adapter and the session upsert,
then the real keeper runs. Home, Otto's email, the chat's alert and the chat's
task list all have to name the same call as the card; the frontend reads the
task list and the card from ``sdkApprovalCard.json``, which this test keeps in
step with the API (``UPDATE_SDK_CARD_FIXTURE=1`` writes it).
"""

import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, PropertyMock

import pytest
from claude_agent_sdk import AssistantMessage, ToolResultBlock, ToolUseBlock
from claude_agent_sdk import UserMessage as SDKUserMessage
from mcp.shared.memory import create_connected_server_and_client_session
from prisma.enums import AlertConditionStatus, ExpertTaskStatus, ReviewStatus
from prisma.models import AlertCondition, PendingHumanReview

from backend.copilot.capabilities.registry import reset_registry
from backend.copilot.constants import COPILOT_NODE_EXEC_ID_SEPARATOR
from backend.copilot.gate import held
from backend.copilot.model import (
    ChatMessage,
    ChatSession,
    get_chat_session,
    update_session_autopilot_mode,
    upsert_chat_session,
)
from backend.copilot.pending_message_helpers import persist_pending_as_user_rows
from backend.copilot.sdk.response_adapter import SDKResponseAdapter
from backend.copilot.sdk.security_hooks import create_security_hooks
from backend.copilot.sdk.service import _dispatch_response, _StreamAccumulator
from backend.copilot.sdk.tool_adapter import (
    MCP_TOOL_PREFIX,
    create_copilot_mcp_server,
    get_copilot_tool_names,
    set_execution_context,
)
from backend.copilot.sdk.tool_display import SDKToolDisplayBridge
from backend.copilot.tasks import keeper
from backend.copilot.tasks.keeper import TurnEnd, keep_tasks_after_turn
from backend.copilot.tasks.keeper_asks_fixtures import emailed
from backend.copilot.tools.base import BaseTool
from backend.copilot.tools.chat_platform import PostToChatPlatformTool
from backend.copilot.tools.models import ResponseType, ToolResponseBase
from backend.copilot.tree import root_envelope
from backend.data import expert_tasks
from backend.data.db_accessors import review_db
from backend.notifications import review_alerts

pytestmark = pytest.mark.asyncio(loop_scope="session")

_TOOL = "post_to_chat_platform"
# The model's own id for the call, as the CLI hands it to the hooks and the
# saved rows carry it.
_CALL_ID = "toolu_01SdkCardShipIt"
_ARGS = {"platform": "discord", "target": "dm", "content": "Ship it"}
# The tool is deferred, so on this engine the model reaches it by id through
# the dispatcher; the saved rows name the tool itself.
_SENT = f"{MCP_TOOL_PREFIX}run_capability"
_SENT_ARGS = {"id": f"tool:{_TOOL}", "input": _ARGS}
# The digest a review id ends in is made from the chat's id; the fixture keeps
# the gate's node in front of it, which the chat's queue reads a card by.
_DIGEST = "digest"
FIXTURE = (
    Path(__file__).parents[5]
    / "frontend/src/app/(platform)/copilot/components/ChatTasks/__tests__"
    / "sdkApprovalCard.json"
)


class _Sent(BaseTool):
    """Stands in for the post once it is approved: the call worked."""

    @property
    def name(self) -> str:
        return _TOOL

    @property
    def description(self) -> str:
        return "posts"

    @property
    def parameters(self) -> dict:
        return {"type": "object", "properties": {}}

    async def _execute(self, user_id, session, **kwargs) -> ToolResponseBase:
        return ToolResponseBase(
            type=ResponseType.EXECUTION_STARTED, message="posted Ship it"
        )


@pytest.fixture(autouse=True)
def the_engine_and_the_gate(mocker, tasks_on):
    """Approvals on (the gate asks in ask_first), tasks on for the keeper,
    the chat's alert and the API, and a chat platform this deployment can
    post to, so the dispatcher finds the tool by its id."""
    mocker.patch(
        "backend.copilot.gate.is_feature_enabled", AsyncMock(return_value=True)
    )
    mocker.patch.object(keeper, "tasks_enabled", return_value=True)
    mocker.patch.object(review_alerts, "tasks_enabled", return_value=True)
    mocker.patch.object(
        PostToChatPlatformTool,
        "is_available",
        new_callable=PropertyMock,
        return_value=True,
    )
    reset_registry()
    yield
    reset_registry()


async def test_an_sdk_card_is_its_tasks_ask_everywhere(user_id, client_for):
    session = await _ask_first_chat(user_id)
    started = datetime.now(UTC)

    result = await _call_through_the_engine(user_id, session)
    await _save_as_the_engine_does(session, result)
    review = await _the_card(user_id, session.session_id)

    await review_alerts.sync_awaiting_review(
        user_id, chat_session_id=session.session_id
    )
    await keep_tasks_after_turn(_turn(user_id, session.session_id, started))

    [task] = await expert_tasks.list_chat_tasks(session.session_id, user_id)
    assert task.status == ExpertTaskStatus.NEEDS_YOU
    assert task.waiting_on == "Your OK on 1 action"
    assert await _alert_status(user_id, session.session_id) == (
        AlertConditionStatus.RESOLVED
    )
    async with client_for(user_id) as client:
        listed = (await client.get(f"/api/tasks/chat/{session.session_id}")).json()
        feed = (await client.get("/api/tasks/home")).json()
    [view] = listed["tasks"]
    [card] = feed["cards"]
    assert card["kind"] == "approvals"
    assert [part["tool_call_id"] for part in card["approvals"]] == [_CALL_ID]
    assert card["approvals"][0]["review"]["node_exec_id"] == review.node_exec_id
    assert not [
        item for item in feed["attention"] if review.node_exec_id in json.dumps(item)
    ]
    assert await emailed(user_id) == ["Your OK to post a message"]
    _matches_the_fixture(review.model_dump(mode="json"), view)


async def test_an_approved_sdk_card_answers_its_task(user_id, mocker):
    session = await _ask_first_chat(user_id)
    started = datetime.now(UTC)
    result = await _call_through_the_engine(user_id, session)
    await _save_as_the_engine_does(session, result)
    review = await _the_card(user_id, session.session_id)
    await keep_tasks_after_turn(_turn(user_id, session.session_id, started))
    # The wake an answer starts names the task its held call is linked to.
    [call] = (await held._held(session.session_id)).values()
    woken = await expert_tasks.find_task_by_link(
        user_id, "approval", call.review_id, call.tool_call_id
    )
    assert woken is not None and woken.session_id == session.session_id

    await PendingHumanReview.prisma().update(
        where={"nodeExecId": review.node_exec_id},
        data={"status": ReviewStatus.APPROVED, "reviewedAt": datetime.now(UTC)},
    )
    mocker.patch("backend.copilot.tools.get_tool", return_value=_Sent())
    answered = datetime.now(UTC)
    delivered = []
    reloaded = await _reload(session)
    async for _status in held.resolve_answered(user_id, reloaded, delivered.append):
        pass
    assert await persist_pending_as_user_rows(
        await _reload(session), None, delivered, log_prefix="test"
    )
    await keep_tasks_after_turn(
        _turn(user_id, session.session_id, answered, turn_id="turn-2")
    )

    [task] = await expert_tasks.list_chat_tasks(session.session_id, user_id)
    [link] = await expert_tasks.list_task_links(task.id, user_id)
    assert (link.tool_call_id, link.state) == (_CALL_ID, "approved")
    assert task.status != ExpertTaskStatus.NEEDS_YOU
    assert task.result is not None and task.result.sent == 1
    [row] = delivered
    assert row.metadata["held_call"]["tool_call_id"] == _CALL_ID


async def _ask_first_chat(user_id: str) -> ChatSession:
    session = await upsert_chat_session(ChatSession.new(user_id=user_id, dry_run=False))
    await update_session_autopilot_mode(session.session_id, user_id, "ask_first")
    session = await _reload(session)
    session.messages.append(
        ChatMessage(role="user", content="Post 'Ship it' to my Discord DMs")
    )
    return await upsert_chat_session(session)


async def _reload(session: ChatSession) -> ChatSession:
    reloaded = await get_chat_session(session.session_id, session.user_id)
    assert reloaded is not None
    return reloaded


async def _call_through_the_engine(user_id: str, session: ChatSession) -> str:
    """The model's call, as the engine runs it: the CLI asks the PreToolUse
    hook, then calls the in-process MCP server with the input the hook
    returned (the model's own when it returned none), naming the call in the
    request's ``_meta`` as the bundled CLI does. The tool's result text."""
    bridge = SDKToolDisplayBridge()
    set_execution_context(
        user_id,
        session,
        envelope=root_envelope("turn-1", session_id=session.session_id),
    )
    try:
        hooks = create_security_hooks(
            user_id,
            tool_display_bridge=bridge,
            allowed_tools=get_copilot_tool_names(),
        )
        pre_tool_use = hooks["PreToolUse"][0].hooks[0]
        decision = await pre_tool_use(
            {
                "hook_event_name": "PreToolUse",
                "tool_name": _SENT,
                "tool_input": _SENT_ARGS,
                "session_id": session.session_id,
                "transcript_path": "",
                "cwd": "",
                "tool_use_id": _CALL_ID,
            },
            _CALL_ID,
            {"signal": None},
        )
        sent = decision.get("hookSpecificOutput", {}).get("updatedInput", _SENT_ARGS)
        server = create_copilot_mcp_server(tool_display_bridge=bridge)
        async with create_connected_server_and_client_session(
            server["instance"]
        ) as client:
            result = await client.call_tool(
                _SENT.removeprefix(MCP_TOOL_PREFIX),
                sent,
                meta={"claudecode/toolUseId": _CALL_ID},
            )
    finally:
        set_execution_context(None, None)
    [content] = result.content
    assert json.loads(content.text)["type"] == "approval_required"
    return content.text


async def _save_as_the_engine_does(session: ChatSession, result: str) -> None:
    """The CLI's messages through the engine's response adapter and dispatch,
    then saved by the session upsert, as a turn saves them."""
    adapter = SDKResponseAdapter(session_id=session.session_id)
    responses = adapter.convert_message(
        AssistantMessage(
            content=[ToolUseBlock(id=_CALL_ID, name=_SENT, input=_SENT_ARGS)],
            model="test",
        )
    )
    responses += adapter.convert_message(
        SDKUserMessage(
            content=[
                ToolResultBlock(
                    tool_use_id=_CALL_ID,
                    content=[{"type": "text", "text": result}],
                    is_error=False,
                )
            ]
        )
    )
    acc = _StreamAccumulator(
        assistant_response=ChatMessage(role="assistant", content=""),
        accumulated_tool_calls=[],
    )
    ctx = MagicMock(session=session)
    for response in responses:
        _dispatch_response(response, acc, ctx, MagicMock(), False, "[test]")
    await upsert_chat_session(session)


async def _the_card(user_id: str, session_id: str):
    [row] = await PendingHumanReview.prisma().find_many(
        where={"chatSessionId": session_id}
    )
    reviews = await review_db().get_reviews_by_node_exec_ids([row.nodeExecId], user_id)
    review = reviews[row.nodeExecId]
    assert review.status == ReviewStatus.WAITING
    return review


def _turn(
    user_id: str, session_id: str, started: datetime, turn_id: str = "turn-1"
) -> TurnEnd:
    return TurnEnd(
        user_id=user_id,
        session_id=session_id,
        turn_id=turn_id,
        started_at=started,
        ended_at=datetime.now(UTC),
        outcome="completed",
    )


async def _alert_status(user_id: str, chat_id: str) -> AlertConditionStatus | None:
    row = await AlertCondition.prisma().find_unique(
        where={
            "userId_causeKey": {
                "userId": user_id,
                "causeKey": f"awaiting_review:chat:{chat_id}",
            }
        }
    )
    return row.status if row else None


def _matches_the_fixture(review: dict[str, Any], view: dict[str, Any]) -> None:
    """What the frontend reads to put the card on the task's card: the card
    as the chat's queue lists it and the task as the chat's task list gives
    it, with the ids a run makes up replaced."""
    review_id = review["node_exec_id"]
    node, separator, _digest = review_id.rpartition(COPILOT_NODE_EXEC_ID_SEPARATOR)
    stable = f"{node}{separator}{_DIGEST}"
    found = {
        "review": {
            "node_exec_id": stable,
            "payload": {
                "tool": review["payload"]["tool"],
                "tool_call_id": review["payload"]["tool_call_id"],
            },
        },
        "task": {
            "status": view["status"],
            "waiting_on": view["waiting_on"],
            "approvals": [
                approval | {"review_id": stable}
                for approval in view["approvals"]
                if approval["review_id"] == review_id
            ],
        },
    }
    if os.environ.get("UPDATE_SDK_CARD_FIXTURE"):
        FIXTURE.write_text(json.dumps(found, indent=2) + "\n")
    assert json.loads(FIXTURE.read_text()) == found
