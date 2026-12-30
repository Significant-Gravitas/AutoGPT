"""Held calls against Postgres and Redis: the queue, and what an answer runs.

The call under test is a stub under ``post_to_chat_platform``'s name, so the
gate treats it as the outward action it is (Auto asks) while the test sees
exactly what the approval ran it with.
"""

import asyncio
import json
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from prisma.enums import ReviewStatus
from prisma.models import ChatSession as PrismaChatSession
from prisma.models import PendingHumanReview, User

from backend.copilot import stream_registry
from backend.copilot.context import set_execution_context
from backend.copilot.gate import chat_rules, check_action, held
from backend.copilot.gate import review as review_store
from backend.copilot.gate.classifier import Judgement
from backend.copilot.model import (
    CHAT_STATUS_IDLE,
    CHAT_STATUS_QUEUED,
    CHAT_STATUS_RUNNING,
    AutopilotMode,
    ChatMessage,
    ChatSession,
    append_and_save_message,
    clear_pending_question,
    create_chat_session,
    get_chat_session,
    update_session_autopilot_mode,
    upsert_chat_session,
)
from backend.copilot.pending_message_helpers import persist_pending_as_user_rows
from backend.copilot.pending_messages import PendingMessage
from backend.copilot.permissions import CopilotPermissions
from backend.copilot.tools.ask_question import AskQuestionTool
from backend.copilot.tools.base import BaseTool
from backend.copilot.tools.models import ResponseType, ToolResponseBase
from backend.copilot.tree import TurnEnvelope, get_tree_ledger, root_envelope
from backend.copilot.turn_queue import UNRECORDED_WAKE, WAKE_LATER
from backend.data.db_accessors import chat_db, review_db
from backend.data.redis_client import get_redis_async

_TOOL = "post_to_chat_platform"


class _Post(BaseTool):
    def __init__(self) -> None:
        self.runs: list[dict[str, Any]] = []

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
        self.runs.append(kwargs)
        return ToolResponseBase(
            type=ResponseType.ERROR, message=f"posted {kwargs.get('text')}"
        )


class _Sent(_Post):
    """Posts and says so: a call that worked."""

    async def _execute(self, user_id, session, **kwargs) -> ToolResponseBase:
        self.runs.append(kwargs)
        return ToolResponseBase(
            type=ResponseType.EXECUTION_STARTED, message=f"posted {kwargs.get('text')}"
        )


class _SignIn(_Post):
    """Approved, but asks for a sign-in first: nothing went out."""

    async def _execute(self, user_id, session, **kwargs) -> ToolResponseBase:
        self.runs.append(kwargs)
        return ToolResponseBase(type=ResponseType.NEED_LOGIN, message="sign in first")


class _Setup(_Post):
    """Approved, but needs an account connected first: nothing went out."""

    async def _execute(self, user_id, session, **kwargs) -> ToolResponseBase:
        self.runs.append(kwargs)
        return ToolResponseBase(
            type=ResponseType.SETUP_REQUIREMENTS, message="connect an account first"
        )


@pytest.fixture
def gate_on():
    with patch("backend.copilot.gate.get_flag_variant", AsyncMock(return_value=True)):
        yield


@pytest.fixture
def post_tool():
    tool = _Post()
    with patch("backend.copilot.tools.get_tool", return_value=tool):
        yield tool


async def _new_session(
    user_id: str, mode: AutopilotMode = "auto", delegated_by: str | None = None
) -> ChatSession:
    session = await upsert_chat_session(
        ChatSession.new(
            user_id=user_id,
            dry_run=False,
            # A delegation from the user's chat inherits its origin.
            delegated_by_session_id=delegated_by,
        )
    )
    await update_session_autopilot_mode(session.session_id, user_id, mode)
    reloaded = await get_chat_session(session.session_id, user_id)
    assert reloaded is not None
    return reloaded


async def _hold(
    session: ChatSession,
    user_id: str,
    text: str,
    envelope: TurnEnvelope | None = None,
) -> str:
    async def in_a_turn():
        # The gate runs inside a turn, whose envelope the call's wake starts under.
        set_execution_context(
            user_id, session, envelope=envelope or _turn_envelope(session)
        )
        return await check_action(
            _TOOL, {"text": text}, user_id, session, tool_call_id="call-1"
        )

    decision = await asyncio.create_task(in_a_turn())
    assert not decision.allowed and decision.review_id
    return decision.review_id


def _turn_envelope(session: ChatSession) -> TurnEnvelope:
    return root_envelope(f"turn-{session.session_id}", session_id=session.session_id)


async def _answer(review_id: str, status: ReviewStatus, age=timedelta(0)) -> None:
    await PendingHumanReview.prisma().update(
        where={"nodeExecId": review_id},
        data={"status": status, "reviewedAt": datetime.now(UTC) - age},
    )


async def _row(review_id: str, user_id: str):
    rows = await review_db().get_reviews_by_node_exec_ids([review_id], user_id)
    return rows.get(review_id)


async def _lose_held_call(session_id: str, review_id: str) -> None:
    """The held call gone from Redis, which only its card can rebuild."""
    [call] = [
        c for c in (await held._held(session_id)).values() if c.review_id == review_id
    ]
    assert await held._claim(session_id, call)


async def _resolved(
    user_id: str, session: ChatSession, **kwargs: Any
) -> list[PendingMessage]:
    delivered: list[PendingMessage] = []
    async for _status in held.resolve_answered(
        user_id, session, delivered.append, **kwargs
    ):
        pass
    return delivered


@pytest.mark.asyncio(loop_scope="session")
async def test_two_held_calls_in_one_turn_both_wait(
    setup_test_user, test_user_id, gate_on
):
    session = await _new_session(test_user_id)

    first = await _hold(session, test_user_id, "one")
    second = await _hold(session, test_user_id, "two")

    waiting = await review_db().get_pending_reviews_for_chat_session(
        session.session_id, test_user_id
    )
    assert [r.node_exec_id for r in waiting] == [first, second]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_retry_of_a_waiting_call_keeps_the_first_call(
    setup_test_user, test_user_id, gate_on
):
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "again")

    retry = await check_action(
        _TOOL, {"text": "again"}, test_user_id, session, tool_call_id="call-2"
    )
    await _answer(review_id, ReviewStatus.APPROVED)

    assert not retry.allowed and retry.review_id == review_id
    [call] = await held.answered(test_user_id, session.session_id)
    assert call.tool_call_id == "call-1"


@pytest.mark.asyncio(loop_scope="session")
async def test_a_failed_wake_is_not_repeated_for_the_same_cards(
    setup_test_user, test_user_id, gate_on
):
    """Even after an error reply, which lets an identical user row through."""
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "wake once")
    await _answer(review_id, ReviewStatus.APPROVED)
    dispatch = AsyncMock(side_effect=RuntimeError("queue down"))

    with patch("backend.copilot.executor.utils.dispatch_turn", dispatch):
        await held.wake(test_user_id, session.session_id)
        await append_and_save_message(
            session.session_id, ChatMessage(role="assistant", content="error")
        )
        await held.wake(test_user_id, session.session_id)

    reloaded = await get_chat_session(session.session_id, test_user_id)
    assert reloaded is not None
    wakes = [m for m in reloaded.messages if m.content == held.WAKE_MESSAGE]
    assert len(wakes) == 1
    assert dispatch.await_count == 1


@pytest.mark.asyncio(loop_scope="session")
async def test_a_wake_in_a_chat_a_reset_removed_starts_nothing(
    setup_test_user, test_user_id, gate_on
):
    """Resetting the expert archives its chats; an answer that still reaches
    one must not run its call there."""
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "after the reset")
    await _answer(review_id, ReviewStatus.APPROVED)
    await PrismaChatSession.prisma().update(
        where={"id": session.session_id}, data={"archivedAt": datetime.now(UTC)}
    )
    dispatch = AsyncMock()

    with patch("backend.copilot.executor.utils.dispatch_turn", dispatch):
        assert await held.wake(test_user_id, session.session_id) is True

    dispatch.assert_not_awaited()
    reloaded = await get_chat_session(session.session_id, test_user_id)
    assert reloaded is not None
    assert all(m.content != held.WAKE_MESSAGE for m in reloaded.messages)


@pytest.mark.asyncio(loop_scope="session")
async def test_an_approval_runs_the_call_with_its_stored_arguments(
    setup_test_user, test_user_id, gate_on, post_tool
):
    """Long enough that the card shows a clipped copy: the run gets the whole."""
    session = await _new_session(test_user_id)
    text = "hello team " + "x" * 30_000
    review_id = await _hold(session, test_user_id, text)
    await _answer(review_id, ReviewStatus.APPROVED)

    delivered = await _resolved(test_user_id, session)

    assert post_tool.runs == [{"text": text}]
    assert len(delivered) == 1
    assert "posted hello team" in delivered[0].content
    assert 'tool_call_id="call-1"' in delivered[0].content
    assert delivered[0].metadata["held_call"]["outcome"] == "approved"
    assert await _row(review_id, test_user_id) is None


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "tool, succeeded",
    [(_Sent, True), (_Post, False), (_SignIn, False), (_Setup, False)],
    ids=["worked", "error", "sign-in needed", "setup needed"],
)
async def test_a_result_row_says_whether_the_approved_call_worked(
    setup_test_user, test_user_id, gate_on, tool, succeeded
):
    """An error response, or one asking for a sign-in first, is still an
    approved run; the row says it did not work, so the task never counts it
    as sent."""
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "hello")
    await _answer(review_id, ReviewStatus.APPROVED)

    with patch("backend.copilot.tools.get_tool", return_value=tool()):
        [delivered] = await _resolved(test_user_id, session)

    held_call = delivered.metadata["held_call"]
    assert held_call["outcome"] == "approved"
    assert held_call["succeeded"] is succeeded


@pytest.mark.asyncio(loop_scope="session")
async def test_a_call_that_never_ran_says_nothing_of_success(
    setup_test_user, test_user_id, gate_on, post_tool
):
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "declined")
    await _answer(review_id, ReviewStatus.REJECTED)

    [delivered] = await _resolved(test_user_id, session)

    assert delivered.metadata["held_call"]["outcome"] == "rejected"
    assert "succeeded" not in delivered.metadata["held_call"]
    assert post_tool.runs == []


@pytest.mark.asyncio(loop_scope="session")
async def test_the_result_row_carries_the_arguments_as_the_card_showed_them(
    setup_test_user, test_user_id, gate_on, post_tool
):
    """The card is consumed by then, so the chain row shows these instead."""
    session = await _new_session(test_user_id)
    secret = "sk-live-not-for-the-chain-row-0123456789"
    args = {"content": "hello team", "api_key": secret}
    decision = await check_action(
        _TOOL, args, test_user_id, session, tool_call_id="call-1"
    )
    assert decision.review_id
    await _answer(decision.review_id, ReviewStatus.APPROVED)

    [delivered] = await _resolved(test_user_id, session)

    assert post_tool.runs == [args]
    shown = delivered.metadata["held_call"]
    assert shown["arguments"] == {"content": "hello team", "api_key": "[redacted]"}
    # Only what the card showed: the tool's allowlist.
    assert shown["shown"] == ["content"]
    assert [f["key"] for f in shown["fields"]] == ["content"]
    assert secret not in json.dumps(delivered.metadata)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_card_that_shows_part_of_a_call_still_rebuilds_all_of_it(
    setup_test_user, test_user_id, gate_on, post_tool
):
    """A card shows only its tool's allowlist, but stores every argument: a
    held call lost from Redis is rebuilt from them, and only a copy that
    hashes back to the review id may run."""
    session = await _new_session(test_user_id)
    args = {"content": "hello team", "mode": "thread", "thread_name": "Standup"}
    decision = await check_action(
        _TOOL, args, test_user_id, session, tool_call_id="call-1"
    )
    assert decision.review_id
    review_id = decision.review_id
    row = await _row(review_id, test_user_id)
    assert row is not None and isinstance(row.payload, dict)
    assert row.payload["shown"] == ["thread_name", "content"]

    rebuilt = held._from_row(test_user_id, session.session_id, row)

    assert rebuilt.args == args
    assert not rebuilt.lost


@pytest.mark.asyncio(loop_scope="session")
async def test_a_wake_starts_under_the_envelope_its_call_was_held_under(
    setup_test_user, test_user_id, gate_on
):
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "under its own turn")
    await _answer(review_id, ReviewStatus.APPROVED)
    dispatch = AsyncMock()

    with patch("backend.copilot.executor.utils.dispatch_turn", dispatch):
        await held.wake(test_user_id, session.session_id)

    assert dispatch.await_args.kwargs["envelope"] == _turn_envelope(session)


@pytest.mark.parametrize(
    "delegated_by, starts", [("parent-session", False), (None, True)]
)
@pytest.mark.asyncio(loop_scope="session")
async def test_a_wake_in_a_sub_session_leaves_the_users_last_slot(
    server, gate_on, delegated_by: str | None, starts: bool
):
    """Four already run: a wake in a session another one opened is its sub-work,
    so it waits in the queue as it would had it been queued; in the user's own
    chat it takes the fifth slot."""
    user_id = str(uuid.uuid4())
    await User.prisma().create(
        data={"id": user_id, "email": f"held-{user_id}@example.com"}
    )
    try:
        for _ in range(4):
            running = await create_chat_session(user_id, dry_run=False)
            assert await chat_db().update_chat_session_status(
                session_id=running.session_id,
                expect_status=CHAT_STATUS_IDLE,
                status=CHAT_STATUS_RUNNING,
                user_id=user_id,
            )
        session = await _new_session(user_id, delegated_by=delegated_by)
        review_id = await _hold(session, user_id, "one slot short")
        await _answer(review_id, ReviewStatus.APPROVED)
        dispatch = AsyncMock()

        with patch("backend.copilot.executor.utils.dispatch_turn", dispatch):
            await held.wake(user_id, session.session_id)

        assert dispatch.await_count == (1 if starts else 0)
        status = await chat_db().get_chat_session_status(session.session_id)
        assert status == (CHAT_STATUS_IDLE if starts else CHAT_STATUS_QUEUED)
    finally:
        await User.prisma().delete(where={"id": user_id})


@pytest.mark.asyncio(loop_scope="session")
async def test_a_call_rebuilt_without_usage_origin_asks_for_resend_in_own_chat(
    setup_test_user, test_user_id, gate_on, post_tool
):
    """The card alone cannot establish which allowance bought the work."""
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "lost in Redis")
    await _lose_held_call(session.session_id, review_id)
    await _answer(review_id, ReviewStatus.APPROVED)
    rows = await review_db().get_reviews_by_node_exec_ids([review_id], test_user_id)
    today = CopilotPermissions(tools=["web_fetch"], tools_exclude=True)
    dispatch = AsyncMock()

    with (
        patch("backend.copilot.executor.utils.dispatch_turn", dispatch),
        patch(
            "backend.copilot.session_permissions.resolve_session_permissions",
            return_value=today,
        ),
    ):
        await held.wake(test_user_id, session.session_id, rows.values())

    dispatch.assert_not_awaited()
    reloaded = await get_chat_session(session.session_id, test_user_id)
    assert reloaded is not None
    assert any("send the request again" in (m.content or "") for m in reloaded.messages)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_call_rebuilt_from_its_card_in_a_sub_session_is_not_woken(
    setup_test_user, test_user_id, gate_on, post_tool
):
    """Nothing on the row bounds what the call was held under there; the next
    turn carries the answer."""
    session = await _new_session(test_user_id, delegated_by="parent-session")
    review_id = await _hold(session, test_user_id, "lost in Redis")
    await _lose_held_call(session.session_id, review_id)
    await _answer(review_id, ReviewStatus.APPROVED)
    rows = await review_db().get_reviews_by_node_exec_ids([review_id], test_user_id)
    dispatch = AsyncMock()

    with patch("backend.copilot.executor.utils.dispatch_turn", dispatch):
        await held.wake(test_user_id, session.session_id, rows.values())
        await held.wake(test_user_id, session.session_id, rows.values())

    dispatch.assert_not_awaited()
    reloaded = await get_chat_session(session.session_id, test_user_id)
    assert reloaded is not None
    refusals = [m for m in reloaded.messages if m.content == UNRECORDED_WAKE]
    assert len(refusals) == 1
    assert len(await _resolved(test_user_id, reloaded)) == 1


@pytest.mark.asyncio(loop_scope="session")
async def test_a_wake_whose_tree_closed_is_not_started(
    setup_test_user, test_user_id, gate_on
):
    """A sub-session's call answered after its tree expired: the reason goes in
    the chat and the answer waits for the next turn."""
    session = await _new_session(test_user_id)
    sub_turn = TurnEnvelope(tree_id=f"tree-{session.session_id}", depth=1)
    ledger = await get_tree_ledger()
    await ledger.open(sub_turn.tree_id, ceiling_microdollars=1_000_000, max_nodes=10)
    review_id = await _hold(session, test_user_id, "after expiry", envelope=sub_turn)
    await _answer(review_id, ReviewStatus.APPROVED)
    await (await get_redis_async()).delete(ledger.key(sub_turn.tree_id))
    enqueued = AsyncMock()

    with patch("backend.copilot.executor.utils.enqueue_copilot_turn", enqueued):
        await held.wake(test_user_id, session.session_id)

    enqueued.assert_not_awaited()
    reloaded = await get_chat_session(session.session_id, test_user_id)
    assert reloaded is not None
    assert reloaded.messages[-1].content.startswith("This task's tree has closed")
    assert reloaded.messages[-1].content.endswith(WAKE_LATER)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_tool_revoked_while_a_call_was_held_stays_revoked(
    setup_test_user, test_user_id, gate_on
):
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "before the revoke")
    await _answer(review_id, ReviewStatus.APPROVED)
    revoked = CopilotPermissions(tools=["web_fetch"], tools_exclude=True)
    enqueued = AsyncMock()

    with (
        patch(
            "backend.copilot.session_permissions.resolve_session_permissions",
            return_value=revoked,
        ),
        patch("backend.copilot.executor.utils.enqueue_copilot_turn", enqueued),
    ):
        await held.wake(test_user_id, session.session_id)
    woken = enqueued.await_args.kwargs
    # The woken turn holds one of the shared test user's slots until it ends.
    await stream_registry.mark_session_completed(
        session.session_id, turn_id=woken["turn_id"]
    )

    assert not woken["envelope"].permits("web_fetch")
    assert woken["envelope"].tree_id == _turn_envelope(session).tree_id


async def _approve_after_losing_the_held_call(
    session: ChatSession, user_id: str, review_id: str
) -> None:
    """Redis lost the entry (eviction, flush) while the card sat in Postgres."""
    await _lose_held_call(session.session_id, review_id)
    await _answer(review_id, ReviewStatus.APPROVED)
    rows = await review_db().get_reviews_by_node_exec_ids([review_id], user_id)
    with patch("backend.copilot.executor.utils.dispatch_turn", AsyncMock()):
        await held.wake(user_id, session.session_id, rows.values())


@pytest.mark.asyncio(loop_scope="session")
async def test_a_call_whose_card_could_not_open_leaves_nothing_held(
    setup_test_user, test_user_id, gate_on
):
    session = await _new_session(test_user_id)

    with patch.object(review_store, "open_review", AsyncMock(return_value=None)):
        decision = await check_action(
            _TOOL, {"text": "no card"}, test_user_id, session, tool_call_id="c1"
        )

    assert not decision.allowed and decision.review_id is None
    redis = await get_redis_async()
    assert await redis.hgetall(held._key(session.session_id)) == {}


@pytest.mark.asyncio(loop_scope="session")
async def test_a_held_calls_arguments_are_never_stored_in_the_clear(
    setup_test_user, test_user_id, gate_on, post_tool
):
    """They can hold a credential, and live in Redis until the card is answered."""
    session = await _new_session(test_user_id)
    secret = "sk-live-not-for-redis-0123456789"
    review_id = await _hold(session, test_user_id, f"token {secret}")

    redis = await get_redis_async()
    stored = await redis.hgetall(held._key(session.session_id))
    assert stored and all(secret not in str(v) for v in stored.values())

    await _answer(review_id, ReviewStatus.APPROVED)
    await _resolved(test_user_id, session)
    assert post_tool.runs == [{"text": f"token {secret}"}]


@pytest.mark.asyncio(loop_scope="session")
async def test_an_approval_whose_usage_origin_was_lost_does_not_run_from_the_card(
    setup_test_user, test_user_id, gate_on, post_tool
):
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "from the card")
    await _approve_after_losing_the_held_call(session, test_user_id, review_id)

    [delivered] = await _resolved(test_user_id, session)

    assert post_tool.runs == []
    assert "send the request again" in delivered.content
    # The card kept the call's id, so the chain row still finds its result.
    assert delivered.metadata["held_call"]["tool_call_id"] == "call-1"
    assert await _row(review_id, test_user_id) is None


@pytest.mark.asyncio(loop_scope="session")
async def test_a_call_held_without_its_usage_origin_is_never_announced_as_running(
    setup_test_user, test_user_id, gate_on, post_tool
):
    """Held before calls carried an origin, it asks for a resend and runs nothing."""
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "held before origins")
    await _answer(review_id, ReviewStatus.APPROVED)
    [call] = await held.answered(test_user_id, session.session_id)
    assert await held._claim(session.session_id, call)
    assert await held.remember(
        session.session_id, call.model_copy(update={"cost_context": None})
    )
    delivered: list[PendingMessage] = []

    heard = [
        update.message
        async for update in held.resolve_answered(
            test_user_id, session, delivered.append
        )
    ]

    assert heard == []
    assert post_tool.runs == []
    [result] = delivered
    assert "send the request again" in result.content


@pytest.mark.asyncio(loop_scope="session")
async def test_a_lost_held_call_the_card_cannot_rebuild_asks_for_a_resend(
    setup_test_user, test_user_id, gate_on, post_tool
):
    """The card holds a clipped copy, which must never run in the call's place."""
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "clipped " + "x" * 30_000)
    await _approve_after_losing_the_held_call(session, test_user_id, review_id)

    [delivered] = await _resolved(test_user_id, session)

    assert post_tool.runs == []
    assert "send the request again" in delivered.content
    assert delivered.metadata["held_call"]["outcome"] == "closed"
    assert await _row(review_id, test_user_id) is None


@pytest.mark.asyncio(loop_scope="session")
async def test_a_large_late_result_arrives_as_the_direct_result_would(
    setup_test_user, test_user_id, gate_on, post_tool
):
    """Longer than a typed follow-up may be: the engine caps it, nothing else."""
    session = await _new_session(test_user_id)
    text = "y" * 50_000
    with patch("backend.copilot.gate.get_flag_variant", AsyncMock(return_value=False)):
        direct = await post_tool.execute(test_user_id, session, "call-1", text=text)
    review_id = await _hold(session, test_user_id, text)
    await _answer(review_id, ReviewStatus.APPROVED)

    [delivered] = await _resolved(test_user_id, session)

    assert delivered.content == (
        f'<held_call_result tool="{_TOOL}" tool_call_id="call-1" '
        f'review_id="{review_id}">\n{direct.output}\n</held_call_result>'
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_failure_after_the_claim_keeps_the_call_for_the_next_turn(
    setup_test_user, test_user_id, gate_on, post_tool
):
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "flaky")
    await _answer(review_id, ReviewStatus.APPROVED)

    with patch.object(held, "_run", AsyncMock(side_effect=RuntimeError("db"))):
        assert await _resolved(test_user_id, session) == []
    assert [
        c.review_id for c in await held.answered(test_user_id, session.session_id)
    ] == [review_id]

    [delivered] = await _resolved(test_user_id, session)
    assert "posted flaky" in delivered.content


@pytest.mark.asyncio(loop_scope="session")
async def test_a_turn_closed_at_the_status_keeps_the_call_for_the_next_turn(
    setup_test_user, test_user_id, gate_on, post_tool
):
    """A stream closed or cancelled while the status goes out runs nothing."""
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "closed")
    await _answer(review_id, ReviewStatus.APPROVED)
    delivered: list[PendingMessage] = []

    turn = held.resolve_answered(test_user_id, session, delivered.append)
    await anext(turn)
    await turn.aclose()

    assert post_tool.runs == [] and delivered == []
    [result] = await _resolved(test_user_id, session)
    assert post_tool.runs == [{"text": "closed"}]
    assert result.metadata["held_call"]["outcome"] == "approved"


@pytest.mark.parametrize(
    "status, expect",
    [(ReviewStatus.APPROVED, "posted keep"), (ReviewStatus.REJECTED, "declined")],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_a_failed_cap_still_delivers_the_real_outcome(
    setup_test_user, test_user_id, gate_on, post_tool, status, expect
):
    """A refusal stays a refusal, and a run is reported with its result."""
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "keep")
    await _answer(review_id, status)

    def broken_cap(_text: str) -> str:
        raise RuntimeError("cap failed")

    [delivered] = await _resolved(test_user_id, session, cap=broken_cap)

    assert expect in delivered.content
    assert "may have run" not in delivered.content
    assert post_tool.runs == (
        [{"text": "keep"}] if status == ReviewStatus.APPROVED else []
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_failure_after_the_approval_was_spent_says_it_may_have_run(
    setup_test_user, test_user_id, gate_on, post_tool
):
    """Re-storing it would report "no longer open" for a call that reached the gate.
    The fold spends the card and the call runs, then raises."""
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "spent")
    await _answer(review_id, ReviewStatus.APPROVED)

    with patch.object(held, "_tool_outcome", side_effect=RuntimeError("lost")):
        [delivered] = await _resolved(test_user_id, session)

    assert post_tool.runs == [{"text": "spent"}]
    assert await _row(review_id, test_user_id) is None
    assert "may have run" in delivered.content
    assert delivered.metadata["held_call"]["outcome"] == "unknown"
    assert await held.answered(test_user_id, session.session_id) == []


@pytest.mark.asyncio(loop_scope="session")
async def test_an_approval_run_with_the_flag_off_is_still_spent(
    setup_test_user, test_user_id, gate_on, post_tool
):
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "flag off")
    await _answer(review_id, ReviewStatus.APPROVED)

    with patch("backend.copilot.gate.get_flag_variant", AsyncMock(return_value=False)):
        await _resolved(test_user_id, session)

    assert post_tool.runs == [{"text": "flag off"}]
    assert await _row(review_id, test_user_id) is None


@pytest.mark.asyncio(loop_scope="session")
async def test_a_row_approved_and_resolved_four_times_at_once_runs_once(
    setup_test_user, test_user_id, gate_on, post_tool
):
    """Four turns that all listed the answered card before any of them ran it."""
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "once")
    await _answer(review_id, ReviewStatus.APPROVED)
    listed = await held.answered(test_user_id, session.session_id)

    with patch.object(held, "answered", AsyncMock(return_value=listed)):
        results = await asyncio.gather(
            *(_resolved(test_user_id, session) for _ in range(4))
        )

    assert len(post_tool.runs) == 1
    assert sum(len(r) for r in results) == 1


@pytest.mark.asyncio(loop_scope="session")
async def test_a_stale_approval_delivers_a_refusal_not_a_run(
    setup_test_user, test_user_id, gate_on, post_tool
):
    """Unsupervised by the time it resolves: a stale approval must still not run."""
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "late")
    await _answer(review_id, ReviewStatus.APPROVED, age=timedelta(hours=2))
    await update_session_autopilot_mode(
        session.session_id, test_user_id, "unsupervised"
    )
    session = await get_chat_session(session.session_id, test_user_id)
    assert session is not None

    delivered = await _resolved(test_user_id, session)

    assert post_tool.runs == []
    assert "expired" in delivered[0].content
    assert delivered[0].metadata["held_call"]["outcome"] == "expired"
    assert await _row(review_id, test_user_id) is None


@pytest.mark.asyncio(loop_scope="session")
async def test_a_rejection_never_runs_and_the_tool_asks_from_then_on(
    setup_test_user, test_user_id, gate_on, post_tool
):
    """Even with the flag switched off since: the gate would then allow anything."""
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "no")
    await _answer(review_id, ReviewStatus.REJECTED)

    with patch("backend.copilot.gate.get_flag_variant", AsyncMock(return_value=False)):
        delivered = await _resolved(test_user_id, session)

    assert post_tool.runs == []
    assert "declined" in delivered[0].content
    assert delivered[0].metadata["held_call"]["outcome"] == "rejected"
    assert await chat_rules.rule_for(
        session.session_id, _TOOL, test_user_id, None
    ) == chat_rules.RuleHit(rule="ask")


@pytest.mark.asyncio(loop_scope="session")
async def test_a_held_call_returns_the_stub_and_no_partial_result(
    setup_test_user, test_user_id, gate_on, post_tool
):
    """What a dependent call could read while its input is held: no result at all."""
    session = await _new_session(test_user_id)

    output = await post_tool.execute(test_user_id, session, "call-draft", text="draft")

    body = json.loads(str(output.output))
    assert body["type"] == "approval_required"
    assert body["review_id"]
    assert "posted" not in str(output.output)
    assert post_tool.runs == []


@pytest.mark.parametrize(
    "status, heard",
    [
        (ReviewStatus.APPROVED, ["Running the action you approved: Post a message"]),
        (ReviewStatus.REJECTED, []),
    ],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_the_chat_hears_an_approved_action_before_it_runs(
    setup_test_user, test_user_id, gate_on, post_tool, status, heard
):
    """Nothing else streams while it runs; a declined card runs nothing to name."""
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "heard first")
    await _answer(review_id, status)
    delivered: list[PendingMessage] = []
    seen = []

    async for update in held.resolve_answered(test_user_id, session, delivered.append):
        seen.append((update.message, list(post_tool.runs), list(delivered)))

    assert seen == [(message, [], []) for message in heard]
    assert len(delivered) == 1


@pytest.mark.asyncio(loop_scope="session")
async def test_an_approval_whose_tool_is_gone_runs_nothing_and_says_so(
    setup_test_user, test_user_id, gate_on
):
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "gone")
    await _answer(review_id, ReviewStatus.APPROVED)
    delivered: list[PendingMessage] = []

    with patch("backend.copilot.tools.get_tool", return_value=None):
        heard = [
            update
            async for update in held.resolve_answered(
                test_user_id, session, delivered.append
            )
        ]

    assert heard == []
    [result] = delivered
    assert "no longer exists" in result.content
    assert await _row(review_id, test_user_id) is None


@pytest.mark.asyncio(loop_scope="session")
async def test_an_answer_on_an_idle_chat_starts_its_turn(
    setup_test_user, test_user_id, gate_on
):
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "wake")
    dispatch = AsyncMock()
    with patch("backend.copilot.executor.utils.dispatch_turn", dispatch):
        await held.wake(test_user_id, session.session_id)
        dispatch.assert_not_awaited()

        await _answer(review_id, ReviewStatus.APPROVED)
        await held.wake(test_user_id, session.session_id)

    dispatch.assert_awaited_once()
    assert dispatch.await_args.kwargs["message"] == held.WAKE_MESSAGE


@pytest.mark.asyncio(loop_scope="session")
async def test_a_wake_is_saved_as_dev_saves_it(setup_test_user, test_user_id, gate_on):
    """A wake's row names no author, as dev saves it. It runs only in the
    user's own chat, and its turn tells the task keeper which row it answers
    (``TurnEnd.own_row_id``), so the keeper reads it as the creator's."""
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "wake")
    await _answer(review_id, ReviewStatus.APPROVED)

    with patch("backend.copilot.executor.utils.dispatch_turn", AsyncMock()):
        await held.wake(test_user_id, session.session_id)

    woken = await get_chat_session(session.session_id, test_user_id)
    assert woken is not None
    [wake_row] = [m for m in woken.messages if m.content == held.WAKE_MESSAGE]
    assert wake_row.author_user_id is None


@pytest.mark.asyncio(loop_scope="session")
async def test_an_answer_to_a_call_proposed_again_wakes_its_own_turn(
    setup_test_user, test_user_id, gate_on, post_tool
):
    """The same call, proposed again once its first approval was spent, opens
    a card under the same review id. Its answer is a new one, so it wakes a
    turn of its own rather than being taken for the first answer's wake."""
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "twice")
    dispatch = AsyncMock()
    with patch("backend.copilot.executor.utils.dispatch_turn", dispatch):
        await _answer(review_id, ReviewStatus.APPROVED)
        await held.wake(test_user_id, session.session_id)
        [ran] = await _resolved(test_user_id, session)
        assert ran.metadata["held_call"]["outcome"] == "approved"
        # The woken turn's reply, so only the wake's own id can collapse the next.
        await append_and_save_message(
            session.session_id, ChatMessage(role="assistant", content="Posted.")
        )

        assert await _hold(session, test_user_id, "twice") == review_id
        await _answer(review_id, ReviewStatus.APPROVED)
        await held.wake(test_user_id, session.session_id)

    assert dispatch.await_count == 2


@pytest.mark.asyncio(loop_scope="session")
async def test_an_open_question_keeps_the_answered_cards_for_its_answer(
    setup_test_user, test_user_id, gate_on
):
    """A turn started now would run over the question and swallow its answer."""
    session = await _new_session(test_user_id)
    review_id = await _hold(session, test_user_id, "after the question")
    await _answer(review_id, ReviewStatus.APPROVED)
    await AskQuestionTool().execute(
        test_user_id, session, "call-q", questions=[{"question": "Which repo?"}]
    )
    dispatch = AsyncMock()

    with patch("backend.copilot.executor.utils.dispatch_turn", dispatch):
        await held.wake(test_user_id, session.session_id)
        dispatch.assert_not_awaited()
        [waiting] = await held.answered(test_user_id, session.session_id)
        assert waiting.review_id == review_id

        await clear_pending_question(session)
        await held.wake(test_user_id, session.session_id)

    dispatch.assert_awaited_once()


@pytest.mark.asyncio(loop_scope="session")
async def test_the_chain_row_and_the_card_name_the_call_alike(
    setup_test_user, test_user_id, gate_on, post_tool
):
    """The tool output labels the chain row; the row's payload heads the card."""
    session = await _new_session(test_user_id, "ask_first")

    result = await post_tool.execute(test_user_id, session, "call-9", text="hi")

    output = json.loads(result.output)
    row = await _row(output["review_id"], test_user_id)
    assert row is not None
    assert output["type"] == "approval_required"
    assert (output["ask"], output["object"]) == ("Post a message", None)
    assert row.payload["headline"]["ask"] == output["ask"]


@pytest.mark.asyncio(loop_scope="session")
async def test_an_approval_turn_is_judged_against_the_users_request(
    setup_test_user, test_user_id, gate_on, post_tool
):
    """Not against the wake or result rows the answered card wrote as the user."""
    session = await _new_session(test_user_id)
    request = "Post a hello to the team, then set up the weekly GitHub trigger"
    await append_and_save_message(
        session.session_id, ChatMessage(role="user", content=request)
    )
    review_id = await _hold(session, test_user_id, "hello")
    await _answer(review_id, ReviewStatus.APPROVED)
    with patch("backend.copilot.executor.utils.dispatch_turn", AsyncMock()):
        await held.wake(test_user_id, session.session_id)
    woken = await get_chat_session(session.session_id, test_user_id)
    assert woken is not None
    delivered = await _resolved(test_user_id, woken)
    assert await persist_pending_as_user_rows(woken, None, delivered, log_prefix="test")
    reloaded = await get_chat_session(session.session_id, test_user_id)
    assert reloaded is not None
    users = [m.content for m in reloaded.messages if m.role == "user"]
    assert users[-2] == held.WAKE_MESSAGE
    assert users[-1].startswith("<held_call_result")

    supervisor = AsyncMock(return_value=Judgement(allowed=True, reason="asked"))
    with patch("backend.copilot.gate.supervise", supervisor):
        await check_action("bash_exec", {"command": "ls"}, test_user_id, reloaded)

    assert supervisor.await_args.kwargs["user_messages"] == [request]


@pytest.mark.asyncio(loop_scope="session")
async def test_answers_on_an_idle_chat_start_one_turn_at_the_last_card(
    setup_test_user, test_user_id, gate_on, post_tool
):
    session = await _new_session(test_user_id)
    cards = [await _hold(session, test_user_id, text) for text in ("a", "b", "c")]
    dispatch = AsyncMock()

    with patch("backend.copilot.executor.utils.dispatch_turn", dispatch):
        for card in cards[:2]:
            await _answer(card, ReviewStatus.APPROVED)
            assert not await held.wake(
                test_user_id, session.session_id, until_last=True
            )
        dispatch.assert_not_awaited()

        await _answer(cards[2], ReviewStatus.APPROVED)
        assert await held.wake(test_user_id, session.session_id, until_last=True)

    dispatch.assert_awaited_once()
    assert dispatch.await_args.kwargs["message"] == held.WAKE_MESSAGE
    delivered = await _resolved(test_user_id, session)
    assert len(delivered) == 3
    assert sorted(run["text"] for run in post_tool.runs) == ["a", "b", "c"]


@pytest.mark.asyncio(loop_scope="session")
async def test_continue_starts_the_turn_and_leaves_the_rest_waiting(
    setup_test_user, test_user_id, gate_on, post_tool
):
    session = await _new_session(test_user_id)
    answered, waiting = [
        await _hold(session, test_user_id, text) for text in ("now", "later")
    ]
    await _answer(answered, ReviewStatus.APPROVED)
    dispatch = AsyncMock()

    with patch("backend.copilot.executor.utils.dispatch_turn", dispatch):
        assert not await held.wake(test_user_id, session.session_id, until_last=True)
        await held.wake(test_user_id, session.session_id)

    dispatch.assert_awaited_once()
    assert dispatch.await_args.kwargs["message"] == (
        f"{held.WAKE_MESSAGE} 1 more still waits for my answer."
    )
    delivered = await _resolved(test_user_id, session)
    assert [r.metadata["held_call"]["review_id"] for r in delivered] == [answered]
    row = await _row(waiting, test_user_id)
    assert row is not None and row.status == ReviewStatus.WAITING
    assert post_tool.runs == [{"text": "now"}]


@pytest.mark.asyncio(loop_scope="session")
async def test_an_answer_during_a_running_turn_is_left_to_that_turns_end(
    setup_test_user, test_user_id, gate_on
):
    """The page follows the turn that end starts, so the answer is not held."""
    session = await _new_session(test_user_id)
    answered, _ = [await _hold(session, test_user_id, t) for t in ("mid", "rest")]
    await _answer(answered, ReviewStatus.APPROVED)
    assert await chat_db().update_chat_session_status(
        session_id=session.session_id,
        expect_status=CHAT_STATUS_IDLE,
        status=CHAT_STATUS_RUNNING,
        user_id=test_user_id,
    )
    dispatch = AsyncMock()

    with patch("backend.copilot.executor.utils.dispatch_turn", dispatch):
        try:
            assert await held.wake(test_user_id, session.session_id, until_last=True)
            dispatch.assert_not_awaited()
        finally:
            await chat_db().update_chat_session_status(
                session_id=session.session_id,
                expect_status=CHAT_STATUS_RUNNING,
                status=CHAT_STATUS_IDLE,
                user_id=test_user_id,
            )
        # The running turn's end.
        await held.wake(test_user_id, session.session_id)

    dispatch.assert_awaited_once()
    assert dispatch.await_args.kwargs["message"].endswith(
        "1 more still waits for my answer."
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_wake_lost_after_the_last_answer_starts_on_the_next_one(
    setup_test_user, test_user_id, gate_on
):
    """No timer or marker holds the batch: whatever wakes the same answered
    cards next (a retried answer, a turn's end) still starts their turn."""
    session = await _new_session(test_user_id)
    cards = [await _hold(session, test_user_id, t) for t in ("first", "last")]
    for card in cards:
        await _answer(card, ReviewStatus.APPROVED)
    dispatch = AsyncMock()

    with patch("backend.copilot.executor.utils.dispatch_turn", dispatch):
        with patch.object(
            chat_db(), "get_chat_session_metadata", side_effect=RuntimeError("died")
        ):
            await held.wake(test_user_id, session.session_id, until_last=True)
        dispatch.assert_not_awaited()

        await held.wake(test_user_id, session.session_id, until_last=True)
        await held.wake(test_user_id, session.session_id, until_last=True)

    dispatch.assert_awaited_once()
