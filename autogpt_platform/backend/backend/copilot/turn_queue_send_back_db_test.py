"""Sending a queued Advanced turn back, against the database: the reason and
the end of the turn are saved together or not at all, and only for the message
the decision was about, whichever of the closer and a newer turn goes first."""

import asyncio
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from prisma.models import User

from backend.copilot import db as chat_store
from backend.copilot import turn_queue
from backend.copilot.background_task import BackgroundStage, task_metadata
from backend.copilot.executor import utils as executor_utils
from backend.copilot.model import (
    CHAT_STATUS_IDLE,
    CHAT_STATUS_QUEUED,
    CHAT_STATUS_RUNNING,
    ChatSession,
    create_chat_session,
    get_chat_session,
    update_session_llm_route,
)
from backend.copilot.tree import TurnEnvelope
from backend.copilot.turn_queue import NO_LONGER_IN_THE_ORG, TEAM_LACKS_ADVANCED
from backend.data.db_accessors import chat_db
from backend.util.entitlements import EntitlementVerdict
from backend.util.test import SpinTestServer
from backend.util.testing import cancel_left_running

pytestmark = pytest.mark.asyncio(loop_scope="session")

TEAM_LACKS_IT = EntitlementVerdict(granted=False, by_org_plan=True)


class Rig(SimpleNamespace):
    user_id: str
    session: ChatSession
    dispatched: AsyncMock


@pytest_asyncio.fixture(loop_scope="session")
async def rig(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Rig]:
    """A chat with a queued Advanced message, whose team's plan lacks Advanced."""
    user_id = str(uuid.uuid4())
    await User.prisma().create(
        data={"id": user_id, "email": f"send-back-{user_id}@example.com"}
    )
    dispatched = AsyncMock()
    for name, stub in (
        ("turn_refusal", AsyncMock(return_value=turn_queue.TurnCheck(refusal=None))),
        ("advanced_tier_verdict", AsyncMock(return_value=TEAM_LACKS_IT)),
    ):
        monkeypatch.setattr(turn_queue, name, stub)
    monkeypatch.setattr("backend.copilot.executor.utils.dispatch_turn", dispatched)
    try:
        session = await create_chat_session(user_id, dry_run=False)
        rig = Rig(user_id=user_id, session=session, dispatched=dispatched)
        await _queue(rig, "the first message")
        yield rig
    finally:
        await User.prisma().delete(where={"id": user_id})


async def test_the_turn_ends_with_its_reason(rig: Rig):
    assert not await turn_queue.dispatch_next_for_user(rig.user_id)

    assert await _status(rig) == CHAT_STATUS_IDLE
    assert await _thread(rig) == ["the first message", TEAM_LACKS_ADVANCED]


async def test_a_reason_that_cant_be_saved_leaves_the_message_waiting(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
):
    """The save fails after the session was flipped, inside the same
    transaction, so the flip must be undone with it."""

    def cannot_save(_content: str) -> str:
        raise RuntimeError("the save failed")

    with monkeypatch.context() as broken:
        broken.setattr(chat_store, "sanitize_string", cannot_save)
        assert not await turn_queue.dispatch_next_for_user(rig.user_id)
    assert await _status(rig) == CHAT_STATUS_QUEUED
    assert await _thread(rig) == ["the first message"]

    await turn_queue.dispatch_next_for_user(rig.user_id)

    assert await _status(rig) == CHAT_STATUS_IDLE
    assert await _thread(rig) == ["the first message", TEAM_LACKS_ADVANCED]


async def test_a_pass_cancelled_midway_leaves_the_message_waiting(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
):
    """The closer is stopped inside its transaction, once it holds the row."""
    holding = asyncio.Event()
    real = chat_store.db.query_raw_with_schema

    async def then_stall(query: str, *args, **kwargs):
        rows = await real(query, *args, **kwargs)
        if "FOR UPDATE" in query:
            holding.set()
            await asyncio.Event().wait()
        return rows

    with monkeypatch.context() as stalled:
        stalled.setattr(chat_store.db, "query_raw_with_schema", then_stall)
        a_pass = asyncio.create_task(turn_queue.dispatch_next_for_user(rig.user_id))
        try:
            await asyncio.wait_for(holding.wait(), 30)
            a_pass.cancel()
            await asyncio.wait({a_pass}, timeout=10)
        finally:
            await cancel_left_running(a_pass)

    assert a_pass.cancelled()
    assert await _status(rig) == CHAT_STATUS_QUEUED
    assert await _thread(rig) == ["the first message"]


@pytest.mark.parametrize(
    "model, starts", [("standard", True), (None, True), ("advanced", False)]
)
async def test_a_chat_queued_again_without_a_user_message_is_judged_by_that_turn(
    rig: Rig, model: str | None, starts: bool
):
    """After the Advanced message was sent back, the chat is queued again for a
    turn with no user message, as the chat route queues one at the running cap.
    The turn starts or goes back for what it asks itself, and the pass ends."""
    await _one_pass(rig)
    assert await _status(rig) == CHAT_STATUS_IDLE

    await _queue(rig, "carry on", model=model, is_user_message=False)
    promoted = await _one_pass(rig)

    assert promoted is starts
    if starts:
        rig.dispatched.assert_awaited_once()
        assert rig.dispatched.await_args.kwargs["message"] == "carry on"
        assert rig.dispatched.await_args.kwargs["model"] == model
        assert rig.dispatched.await_args.kwargs["is_user_message"] is False
        return
    rig.dispatched.assert_not_awaited()
    assert await _status(rig) == CHAT_STATUS_IDLE
    assert (await _thread(rig))[-2:] == ["carry on", TEAM_LACKS_ADVANCED]


async def test_a_late_resend_does_not_answer_for_the_turn_queued_since(rig: Rig):
    judged = await chat_db().get_queued_chat_message(rig.session.session_id)
    assert judged is not None and judged.id is not None
    close = partial(
        chat_db().close_queued_chat_turn,
        session_id=rig.session.session_id,
        message_id=judged.id,
        route="platform",
        closing_id=str(uuid.uuid4()),
        content=TEAM_LACKS_ADVANCED,
        metadata={},
    )

    assert await close()
    assert await close()
    await _queue(rig, "carry on", is_user_message=False)

    assert not await close()
    assert await _status(rig) == CHAT_STATUS_QUEUED


async def test_a_pass_ends_though_its_steps_report_progress_and_make_none(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
):
    closer = AsyncMock(return_value=True)
    monkeypatch.setattr(turn_queue, "_send_back_advanced", closer)

    assert await _one_pass(rig) is False

    assert closer.await_count == turn_queue._TRIES_PER_CHAT
    assert await _status(rig) == CHAT_STATUS_QUEUED


async def test_someone_who_left_the_organization_is_told_that_instead(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
):
    left = EntitlementVerdict(granted=False, by_org_plan=True, no_access=True)
    monkeypatch.setattr(
        turn_queue, "advanced_tier_verdict", AsyncMock(return_value=left)
    )

    await _one_pass(rig)

    assert await _status(rig) == CHAT_STATUS_IDLE
    assert await _thread(rig) == ["the first message", NO_LONGER_IN_THE_ORG]


async def test_without_the_chats_lock_the_message_keeps_waiting(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
):
    @asynccontextmanager
    async def held_elsewhere(_session_id: str):
        yield False

    with monkeypatch.context() as contended:
        contended.setattr(turn_queue, "_get_session_lock", held_elsewhere)
        assert not await turn_queue.dispatch_next_for_user(rig.user_id)

    assert await _status(rig) == CHAT_STATUS_QUEUED
    assert await _thread(rig) == ["the first message"]


async def test_a_subtask_carries_no_tier_so_it_starts_whatever_the_plan(rig: Rig):
    """Work Otto started from an Advanced chat is queued without a model."""
    await _cancel(rig)
    envelope = TurnEnvelope(tree_id=str(uuid.uuid4()), depth=1)
    with patch.object(
        executor_utils, "_admitted_turn_envelope", AsyncMock(return_value=envelope)
    ):
        await executor_utils.queue_spawned_turn(
            session_id=rig.session.session_id,
            user_id=rig.user_id,
            message="a subtask",
            tool_call_id="sub:parent",
            tool_name="run_sub_session",
            organization_id=rig.session.organization_id,
            team_id=rig.session.team_id,
            llm_auth_provider="platform",
            llm_credential_id=None,
            permissions=None,
            spawn=None,
            message_metadata=None,
        )

    assert await turn_queue.dispatch_next_for_user(rig.user_id)

    rig.dispatched.assert_awaited_once()
    assert rig.dispatched.await_args.kwargs["model"] is None
    assert TEAM_LACKS_ADVANCED not in await _thread(rig)


async def test_a_message_that_replaced_the_judged_one_gets_its_own_decision(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
):
    """Between the decision and the closing, the member cancels, the team gets
    Advanced back, and they send another Advanced message."""

    async def replaced() -> None:
        await _cancel(rig)
        await _queue(rig, "the second message")

    results = _meanwhile(monkeypatch, replaced)

    assert not await turn_queue.dispatch_next_for_user(rig.user_id)

    assert results == [False]
    assert await _status(rig) == CHAT_STATUS_QUEUED
    assert await _thread(rig) == ["the first message", "the second message"]


async def test_a_turn_moved_to_the_members_chatgpt_connection_is_not_sent_back(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
):
    """The team's plan has no say there: the next pass decides afresh."""

    async def moved() -> None:
        assert await update_session_llm_route(
            rig.session.session_id, rig.user_id, "codex", "cred-1"
        )

    results = _meanwhile(monkeypatch, moved)

    assert not await turn_queue.dispatch_next_for_user(rig.user_id)
    assert results == [False]
    assert await _status(rig) == CHAT_STATUS_QUEUED
    assert await _thread(rig) == ["the first message"]

    assert await turn_queue.dispatch_next_for_user(rig.user_id)
    assert results == [False]
    assert rig.dispatched.await_args.kwargs["llm_auth_provider"] == "codex"
    assert rig.dispatched.await_args.kwargs["model"] == "advanced"


async def test_only_the_checked_message_is_started(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
):
    """Between the check of a Balanced message and the claim of its chat, the
    member cancels it and sends an Advanced one, which the team's plan doesn't
    allow: that one gets its own check."""
    await _cancel(rig)
    await _queue(rig, "a balanced message", model="standard")
    real = turn_queue.claim_queued_session
    claims: list[str] = []

    async def claim_late(session, *, sub_work: bool):
        if not claims:
            await _cancel(rig)
            await _queue(rig, "an advanced message")
        claims.append(await real(session, sub_work=sub_work))
        return claims[-1]

    monkeypatch.setattr(turn_queue, "claim_queued_session", claim_late)

    await turn_queue.dispatch_next_for_user(rig.user_id)

    assert claims == ["admitted"]
    rig.dispatched.assert_not_awaited()
    assert await _status(rig) == CHAT_STATUS_IDLE
    assert (await _thread(rig))[-2:] == ["an advanced message", TEAM_LACKS_ADVANCED]


async def test_a_slow_closer_leaves_a_turn_that_started_alone(
    rig: Rig, monkeypatch: pytest.MonkeyPatch
):
    async def started() -> None:
        assert await chat_db().update_chat_session_status(
            session_id=rig.session.session_id,
            expect_status=CHAT_STATUS_QUEUED,
            status=CHAT_STATUS_RUNNING,
        )

    results = _meanwhile(monkeypatch, started)

    await turn_queue.dispatch_next_for_user(rig.user_id)

    assert results == [False]
    assert await _status(rig) == CHAT_STATUS_RUNNING
    assert await _thread(rig) == ["the first message"]


async def test_a_message_sent_after_the_closing_is_left_queued(rig: Rig):
    """The other order: the closer is done first, and a second closer with the
    old decision, or a resend of the first, changes nothing more."""
    judged = await chat_db().get_queued_chat_message(rig.session.session_id)
    assert judged is not None
    await turn_queue.dispatch_next_for_user(rig.user_id)
    await _queue(rig, "the second message")

    head = await get_chat_session(rig.session.session_id, rig.user_id)
    assert head is not None
    await turn_queue._send_back_advanced(head, judged, TEAM_LACKS_ADVANCED)

    assert await _status(rig) == CHAT_STATUS_QUEUED
    assert await _thread(rig) == [
        "the first message",
        TEAM_LACKS_ADVANCED,
        "the second message",
    ]


@pytest.mark.parametrize("stage", ["child", "followup"])
async def test_background_work_is_stored_without_a_tier(stage: BackgroundStage):
    """The rows of a background subtask, and of the turn that picks its result
    up, are written past ``enqueue_turn``."""
    envelope = TurnEnvelope(tree_id=str(uuid.uuid4()), depth=1)
    assert "model" not in task_metadata(MagicMock(), stage, envelope)


def _meanwhile(
    monkeypatch: pytest.MonkeyPatch, happens: Callable[[], Awaitable[None]]
) -> list[bool]:
    """Runs *happens* after the decision and before the closer acts on it, and
    collects what the closer answered."""
    real = turn_queue._send_back_advanced
    results: list[bool] = []

    async def late(head, pending, reason: str) -> bool:
        if not results:
            await happens()
        results.append(await real(head, pending, reason))
        return results[-1]

    monkeypatch.setattr(turn_queue, "_send_back_advanced", late)
    return results


async def _one_pass(rig: Rig) -> bool:
    """A pass over the queue, which must end: a time limit's cancel reaches a
    loop that never does, as each turn of it awaits the database."""
    return await asyncio.wait_for(turn_queue.dispatch_next_for_user(rig.user_id), 30)


async def _cancel(rig: Rig) -> None:
    assert await turn_queue.cancel_queued_turn(
        user_id=rig.user_id, session_id=rig.session.session_id
    )


async def _queue(
    rig: Rig,
    text: str,
    model: str | None = "advanced",
    is_user_message: bool = True,
) -> None:
    await turn_queue.try_enqueue_turn(
        user_id=rig.user_id,
        inflight_cap=15,
        session_id=rig.session.session_id,
        organization_id=rig.session.organization_id,
        team_id=rig.session.team_id,
        message=text,
        model=model,
        is_user_message=is_user_message,
    )
    assert await _status(rig) == CHAT_STATUS_QUEUED


async def _status(rig: Rig) -> str | None:
    return await chat_db().get_chat_session_status(rig.session.session_id)


async def _thread(rig: Rig) -> list[str | None]:
    chat = await get_chat_session(rig.session.session_id, rig.user_id)
    assert chat is not None
    return [message.content for message in chat.messages]
