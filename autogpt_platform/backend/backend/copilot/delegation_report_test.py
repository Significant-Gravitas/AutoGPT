"""The report a delegated Expert's turn end leaves for the session that delegated it.

Driven through the executor's turn end (``mark_session_completed``) against a
live Redis, so the claim, the waiter marker and both lists run for real; only
the Postgres reads (the child session, the Expert's name, its open reviews) and
the content judge are stood in for.
"""

import asyncio
import threading
import time
import uuid
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.copilot import (
    delegation_report,
    expert_reach,
    pending_message_reconciliation,
    result_waiters,
    stream_registry,
)
from backend.copilot.background_task import BACKGROUND_TASK_KEY, BackgroundChildResult
from backend.copilot.constants import COPILOT_SYSTEM_PREFIX, STREAM_INCOMPLETE_MARKER
from backend.copilot.continuation import KEEP_GOING_NOTE, RESUMED_AT_RESET_NOTE
from backend.copilot.executor import manager
from backend.copilot.gate import _typed_messages, held
from backend.copilot.gate.content import ContentVerdict
from backend.copilot.gate.review import turn_of
from backend.copilot.markers import this_turn
from backend.copilot.model import ChatMessage, ChatSession, PendingQuestion
from backend.copilot.pending_message_helpers import (
    combine_pending_with_current,
    drain_pending_safe,
    drained_rows_entry,
    stop_follow_ups,
)
from backend.copilot.pending_message_recovery import restore_pending_messages
from backend.copilot.pending_messages import (
    MAX_PENDING_MESSAGES,
    MAX_PENDING_REPORTS,
    REPORT_CLOSE_TAG,
    REPORT_OPEN_TAG,
    PendingMessage,
    PendingReport,
    _persist_queue_key,
    _reports_key,
    clear_pending_messages_unsafe,
    drain_and_format_for_injection,
    drain_pending_for_persist,
    drain_pending_messages,
    drain_pending_reports,
    format_pending_as_user_message,
    peek_pending_count,
    push_pending_message,
    push_pending_report,
    report_block,
)
from backend.copilot.response_model import (
    StreamBaseResponse,
    StreamToolInputAvailable,
)
from backend.copilot.result_waiters import awaiting_result, is_result_awaited
from backend.copilot.sdk import session_waiter
from backend.copilot.sdk.session_waiter import wait_for_session_result
from backend.copilot.service import persist_current_user_message
from backend.copilot.tools.expert_delegation import DELEGATED_TASK_KEY, is_card_retry
from backend.copilot.turn_ending import note_broke_off
from backend.copilot.turn_pause import TurnPause, append_pause_marker
from backend.data import redis_client
from backend.data.redis_client import get_redis_async
from backend.util.testing import is_tcp_port_reachable

pytestmark = pytest.mark.skipif(
    not is_tcp_port_reachable(redis_client.HOST, redis_client.PORT),
    reason="no local Redis reachable; the pending lists need one to run",
)

USER = "user-delegation-report"
SAFETY_NET_ERROR = "Copilot executor shut down before this turn finished."


@pytest.fixture
def ids():
    return SimpleNamespace(
        otto=f"otto-{uuid.uuid4().hex}",
        bit=f"bit-{uuid.uuid4().hex}",
        helper=f"helper-{uuid.uuid4().hex}",
        # The turn's stream is keyed by its id; a shared one replays old ends.
        turn=f"turn-{uuid.uuid4().hex}",
    )


@pytest.fixture
async def world(monkeypatch, ids):
    sessions: dict[str, ChatSession] = {}
    open_reviews: dict[str, list[object]] = {}
    background: set[str] = set()
    pushes: list[str] = []

    # Chats people were added to since the copy in ``sessions`` was cached.
    joined: set[str] = set()

    async def get_chat_session(session_id: str, user_id: str, *, participants=False):
        session = sessions.get(session_id)
        if session is None:
            return None
        may_read = session.user_id == user_id or (
            participants and session.is_multiplayer
        )
        return session if may_read else None

    async def get_stored_metadata(session_id: str):
        session = sessions.get(session_id)
        if session is None or session_id not in joined:
            return session
        return session.model_copy(update={"is_multiplayer": True})

    async def get_expert(user_id: str, expert_id: str, **_):
        return SimpleNamespace(name="Bit") if expert_id else None

    async def get_pending_reviews_for_chat_session(session_id: str, user_id: str):
        return open_reviews.get(session_id, [])

    async def background_child_result(session_id: str, user_id: str):
        return BackgroundChildResult() if session_id in background else None

    async def recording_push(session_id, message):
        pushes.append(session_id)
        return await push_pending_report(session_id, message)

    push_pending_report = delegation_report.push_pending_report
    monkeypatch.setattr(delegation_report, "get_chat_session", get_chat_session)
    monkeypatch.setattr(
        delegation_report, "get_chat_session_metadata", get_chat_session
    )
    monkeypatch.setattr(
        delegation_report,
        "experts_db",
        lambda: SimpleNamespace(get_expert=get_expert),
    )
    monkeypatch.setattr(
        delegation_report,
        "review_db",
        lambda: SimpleNamespace(
            get_pending_reviews_for_chat_session=get_pending_reviews_for_chat_session
        ),
    )
    monkeypatch.setattr(
        delegation_report,
        "background_task_db",
        lambda: SimpleNamespace(background_child_result=background_child_result),
    )
    monkeypatch.setattr(
        expert_reach,
        "chat_db",
        lambda: SimpleNamespace(get_chat_session_metadata=get_stored_metadata),
    )
    monkeypatch.setattr(session_waiter, "get_chat_session", get_chat_session)
    monkeypatch.setattr(delegation_report, "push_pending_report", recording_push)
    # The turn end's other steps reach the database; this file is about the report.
    monkeypatch.setattr(stream_registry, "release_turn_slot", AsyncMock())
    monkeypatch.setattr(stream_registry, "dispatch_next_for_user", AsyncMock())
    monkeypatch.setattr(
        stream_registry,
        "chat_db",
        lambda: SimpleNamespace(set_turn_duration=AsyncMock()),
    )
    monkeypatch.setattr(held, "wake", AsyncMock())

    yield SimpleNamespace(
        sessions=sessions,
        open_reviews=open_reviews,
        background=background,
        joined=joined,
        pushes=pushes,
    )

    redis = await get_redis_async()
    for session_id in (ids.otto, ids.bit, ids.helper):
        await clear_pending_messages_unsafe(session_id)
        await redis.delete(
            _reports_key(session_id),
            _persist_queue_key(session_id),
            stream_registry.get_session_meta_key(session_id),
        )


# A subtask carries the Expert that ran it, and reports as a subtask.
@pytest.mark.parametrize("subtask, sender", [(False, "Bit"), (True, "Subtask")])
async def test_a_delegated_turn_end_leaves_one_report_the_delegators_next_turn_reads(
    world, ids, subtask, sender
):
    add_session(world, ids.bit, delegated_by=ids.otto, subtask=subtask)

    await end_turn(ids.bit, ids.turn)

    (report,) = await next_turn(ids.otto)
    assert (
        headline(report) == f"{sender} finished: Opened the draft PR and CI is green."
    )
    assert "not the user's words" in report.content
    assert report.report == PendingReport(
        from_session_id=ids.bit, from_name=sender, title=f"{sender} finished"
    )


async def test_a_report_waits_a_day_beside_the_hour_long_buffer(world, ids):
    add_session(world, ids.bit, delegated_by=ids.otto)

    await end_turn(ids.bit, ids.turn)

    redis = await get_redis_async()
    assert await redis.ttl(_reports_key(ids.otto)) > 3600
    assert await peek_pending_count(ids.otto) == 0


async def test_stop_and_the_follow_up_cap_leave_a_waiting_report_alone(world, ids):
    add_session(world, ids.bit, delegated_by=ids.otto)
    await end_turn(ids.bit, ids.turn)
    await stream_registry.create_session(
        ids.otto, USER, "", "", turn_id=f"turn-{uuid.uuid4().hex}"
    )

    for n in range(MAX_PENDING_MESSAGES):
        await push_pending_message(ids.otto, PendingMessage(content=f"Also {n}."))
    stopped = await stop_follow_ups(ids.otto)

    assert len(stopped) == MAX_PENDING_MESSAGES
    assert all(message.report is None for message in stopped)
    (report,) = await next_turn(ids.otto)
    assert report.report is not None


async def test_no_report_while_the_delegator_waits_on_the_result(world, ids):
    add_session(world, ids.bit, delegated_by=ids.otto)
    await stream_registry.create_session(ids.bit, USER, "", "", turn_id=ids.turn)
    waiter = asyncio.create_task(
        wait_for_session_result(session_id=ids.bit, user_id=USER, timeout=10)
    )
    await until_awaited(ids.bit)

    await stream_registry.mark_session_completed(ids.bit, turn_id=ids.turn)
    outcome, _ = await waiter
    # The executor's safety net ends every turn a second time, as an error.
    await stream_registry.mark_session_completed(
        ids.bit, error_message=SAFETY_NET_ERROR, turn_id=ids.turn
    )
    await reports_sent()

    assert outcome == "completed"
    assert await next_turn(ids.otto) == []


# The turn's last chunks can miss the listener, so a completed one is read back.
@pytest.mark.parametrize(
    "status, answer",
    [("failed", ""), ("completed", "Opened the draft PR and CI is green.")],
)
async def test_a_wait_that_runs_out_after_the_turn_ended_returns_its_outcome(
    world, ids, status, answer
):
    add_session(world, ids.bit, delegated_by=ids.otto)
    await stream_registry.create_session(ids.bit, USER, "", "", turn_id=ids.turn)
    waiter = asyncio.create_task(
        wait_for_session_result(session_id=ids.bit, user_id=USER, timeout=5)
    )
    await until_awaited(ids.bit)
    redis = await get_redis_async()
    # The status flips before the finish is published, and the wait ends between.
    await redis.hset(stream_registry.get_session_meta_key(ids.bit), "status", status)

    outcome, result = await waiter

    assert (outcome, result.response_text) == (status, answer)


async def test_a_wait_that_missed_a_refused_turns_pause_still_says_refused(world, ids):
    add_session(world, ids.bit, delegated_by=ids.otto, reply="An earlier answer.")
    session = world.sessions[ids.bit]
    session.messages.append(asked("Now the docs.", ids.otto))
    append_pause_marker(session, TurnPause(reason="daily", started=False))

    outcome, result = await wait_past_the_end(ids)

    assert (outcome, result.response_text) == ("refused", "")
    assert result.refusal.startswith("Not started: out of today's budget.")


async def test_a_wait_that_missed_the_finish_keeps_the_calls_it_saw(world, ids):
    add_session(world, ids.bit, delegated_by=ids.otto)

    _, result = await wait_past_the_end(
        ids, StreamToolInputAvailable(toolCallId="c1", toolName="open_pr", input={})
    )

    assert result.response_text == "Opened the draft PR and CI is green."
    assert [call.tool_name for call in result.tool_calls] == ["open_pr"]


# A background subtask's end wakes its parent with a follow-up turn of its own.
@pytest.mark.parametrize(
    "delegated, handed_off, background",
    [(False, False, False), (True, True, False), (True, False, True)],
    ids=["nobody delegated", "handed off to the expert", "a background subtask"],
)
async def test_no_report_where_none_is_owed(
    world, ids, delegated, handed_off, background
):
    add_session(
        world,
        ids.bit,
        delegated_by=ids.otto if delegated else None,
        handed_off=handed_off,
    )
    if background:
        world.background.add(ids.bit)
        # What its start writes on the task, which names no sender.
        world.sessions[ids.bit].messages[0].metadata = {BACKGROUND_TASK_KEY: "task-1"}

    await end_turn(ids.bit, ids.turn)

    assert world.pushes == []


@pytest.mark.parametrize("resumed_by_delegator", [True, False])
async def test_a_later_turn_of_a_background_subtask_reports_when_its_parent_asked(
    world, ids, resumed_by_delegator
):
    add_session(world, ids.bit, delegated_by=ids.otto, subtask=True)
    world.background.add(ids.bit)
    session = world.sessions[ids.bit]
    session.messages[0].metadata = {BACKGROUND_TASK_KEY: "task-1"}
    session.messages += [
        asked("Now the docs.", ids.otto if resumed_by_delegator else None),
        ChatMessage(role="assistant", content="Updated the docs."),
    ]

    await end_turn(ids.bit, ids.turn)

    reports = await next_turn(ids.otto)
    if not resumed_by_delegator:
        assert reports == []
        return
    (report,) = reports
    assert headline(report) == "Subtask finished: Updated the docs."
    # That tool reads a background subtask's recorded first result only.
    assert "tool:get_sub_session_result has the full result" not in report.content
    assert "tool:run_sub_session" in report.content


def test_a_turn_closed_from_a_loop_of_its_own_still_reports(world, ids, monkeypatch):
    add_session(world, ids.bit, delegated_by=ids.otto)
    send = delegation_report.send_report
    sent: list[str] = []

    async def slow_send(user_id, draft):
        await asyncio.sleep(0.2)
        await send(user_id, draft)
        sent.append(draft.session_id)

    monkeypatch.setattr(delegation_report, "send_report", slow_send)

    async def reject():
        await stream_registry.create_session(ids.bit, USER, "", "", turn_id=ids.turn)
        await manager._close_turn(ids.bit, ids.turn)

    # As ``_close_rejected_turn`` runs it: the loop is gone once this returns.
    thread = threading.Thread(target=lambda: asyncio.run(reject()))
    thread.start()
    thread.join(timeout=30)

    assert sent == [ids.bit]


@pytest.mark.parametrize(
    "review_open, question, error, expected, title",
    [
        (
            True,
            None,
            None,
            "Bit is waiting on your approval.",
            "Bit is waiting on your approval",
        ),
        (
            False,
            "Which repo?",
            None,
            "Bit is waiting on your answer: Which repo?",
            "Bit is waiting on your answer",
        ),
        (
            False,
            None,
            "Tool call failed",
            "Bit stopped on an error.",
            "Bit stopped on an error",
        ),
    ],
    ids=["approval", "question", "error"],
)
async def test_a_turn_that_did_not_finish_says_why(
    world, ids, review_open, question, error, expected, title
):
    add_session(world, ids.bit, delegated_by=ids.otto)
    if review_open:
        world.open_reviews[ids.bit] = [object()]
    if question:
        world.sessions[ids.bit].metadata.pending_question = PendingQuestion(
            text=question, asked_at=datetime.now(UTC)
        )

    await end_turn(ids.bit, ids.turn, error=error)

    (report,) = await next_turn(ids.otto)
    assert headline(report) == expected
    assert report.report is not None and report.report.title == title


async def test_a_report_drained_mid_turn_is_not_shown_as_the_users_words(world, ids):
    add_session(world, ids.bit, delegated_by=ids.otto)
    await push_pending_message(ids.otto, PendingMessage(content="Also check the docs."))
    await end_turn(ids.bit, ids.turn)

    block = await drain_and_format_for_injection(ids.otto, log_prefix="[test]")

    users_words, _, rest = block.partition("</user_follow_up>")
    assert "Also check the docs." in users_words
    assert "Bit finished" not in users_words
    assert rest.strip().startswith(REPORT_OPEN_TAG)
    assert "Bit finished" in rest and "not the user's words" in rest


async def test_a_failed_reports_drain_costs_the_user_none_of_their_follow_ups(
    world, ids
):
    await push_pending_message(ids.otto, PendingMessage(content="Also check the docs."))
    redis = await get_redis_async()
    # A string where the list should be: a real Redis error on the pop.
    await redis.set(_reports_key(ids.otto), "not a list")

    block = await drain_and_format_for_injection(ids.otto, log_prefix="[test]")

    assert "Also check the docs." in block


async def test_a_report_at_turn_start_reaches_the_model_in_its_own_block(world, ids):
    add_session(world, ids.bit, delegated_by=ids.otto)
    await end_turn(ids.bit, ids.turn)

    (report,) = await next_turn(ids.otto)
    turn_text = combine_pending_with_current(
        [report], "And the changelog?", request_arrival_at=time.time()
    )
    model_message = format_pending_as_user_message(report)

    assert turn_text == f"{report.content}\n\nAnd the changelog?"
    assert model_message["content"] == report.content
    assert report.content.endswith(REPORT_CLOSE_TAG)


async def test_a_report_becomes_a_report_row_stored_and_live(world, ids, monkeypatch):
    add_session(world, ids.bit, delegated_by=ids.otto)
    await end_turn(ids.bit, ids.turn)
    (report,) = await next_turn(ids.otto)
    stored = AsyncMock(return_value=[])
    monkeypatch.setattr(
        pending_message_reconciliation,
        "chat_db",
        lambda: SimpleNamespace(get_chat_messages_by_ids=stored),
    )

    (row,) = await pending_message_reconciliation.reconcile_pending_rows(
        world.sessions[ids.bit], [report], lambda pm: pm.content
    )
    (live,) = drained_rows_entry([report]).messages

    assert report.report is not None
    expected = {"report": report.report.model_dump()}
    assert (row.content, row.metadata) == (report.content, expected)
    assert (live.content, live.metadata) == (report.content, expected)


async def test_a_report_row_is_not_what_the_user_typed():
    report = PendingMessage(
        content="<report_from_another_chat>…</report_from_another_chat>",
        report=PendingReport(
            from_session_id="s", from_name="Bit", title="Bit finished"
        ),
    )
    session = ChatSession.new(USER, dry_run=False)
    session.messages = [
        ChatMessage(role="user", content="Open a draft PR."),
        ChatMessage(
            role="user", content=report.content, metadata=report.row_metadata()
        ),
    ]

    assert _typed_messages(session) == ["Open a draft PR."]


async def test_a_restored_report_goes_back_to_the_reports_list(world, ids):
    add_session(world, ids.bit, delegated_by=ids.otto)
    await end_turn(ids.bit, ids.turn)
    (report,) = await next_turn(ids.otto)
    follow_up = PendingMessage(content="And the docs.")

    await restore_pending_messages(ids.otto, [follow_up, report])

    assert [m.id for m in await drain_pending_messages(ids.otto)] == [follow_up.id]
    assert [m.id for m in await drain_pending_reports(ids.otto)] == [report.id]


@pytest.mark.parametrize(
    "started, expected",
    [
        (True, "Bit paused. Paused: this task is out of today's budget."),
        (False, "Bit paused. Not started: out of today's budget."),
    ],
    ids=["ran-then-paused", "refused-before-it-ran"],
)
async def test_a_turn_that_ended_on_a_budget_pause_says_it_paused(
    world, ids, started, expected
):
    add_session(world, ids.bit, delegated_by=ids.otto)
    session = world.sessions[ids.bit]
    if not started:
        session.messages.append(asked("Now the docs.", ids.otto))
    append_pause_marker(
        session, TurnPause(reason="daily", started=started, checkpoint_saved=started)
    )

    await end_turn(ids.bit, ids.turn)

    (report,) = await next_turn(ids.otto)
    assert headline(report) == expected


@pytest.mark.parametrize(
    "kickoff",
    [KEEP_GOING_NOTE, RESUMED_AT_RESET_NOTE],
    ids=["keep-going", "resumed-at-reset"],
)
async def test_a_turn_resumed_after_a_pause_reports_its_own_end(world, ids, kickoff):
    add_session(world, ids.bit, delegated_by=ids.otto, reply="Drafting the PR.")
    session = world.sessions[ids.bit]
    append_pause_marker(session, TurnPause(reason="daily"))
    session.messages += [
        ChatMessage(role="assistant", content=kickoff),
        ChatMessage(role="assistant", content="Opened the draft PR."),
    ]

    await end_turn(ids.bit, ids.turn)

    (report,) = await next_turn(ids.otto)
    assert headline(report) == "Bit finished: Opened the draft PR."


async def test_a_turn_without_closing_text_does_not_borrow_an_earlier_reply(world, ids):
    add_session(world, ids.bit, delegated_by=ids.otto, reply="Earlier turn's result.")
    world.sessions[ids.bit].messages += [
        asked("Now open the draft PR.", ids.otto),
        ChatMessage(role="assistant", content="", tool_calls=[{"id": "call-1"}]),
        ChatMessage(role="tool", content="PR opened", tool_call_id="call-1"),
    ]

    await end_turn(ids.bit, ids.turn)

    (report,) = await next_turn(ids.otto)
    assert headline(report) == "Bit finished."


@pytest.mark.parametrize(
    "closing, expected",
    [
        (STREAM_INCOMPLETE_MARKER, "Bit stopped before finishing."),
        (f"{COPILOT_SYSTEM_PREFIX} Compacted.", "Bit finished: Opened the draft PR."),
    ],
    ids=["incomplete-marker", "other-system-row"],
)
async def test_our_marker_rows_are_never_reported_as_the_experts_words(
    world, ids, closing, expected
):
    add_session(world, ids.bit, delegated_by=ids.otto, reply="Opened the draft PR.")
    world.sessions[ids.bit].messages.append(
        ChatMessage(role="assistant", content=closing)
    )

    await end_turn(ids.bit, ids.turn)

    (report,) = await next_turn(ids.otto)
    assert headline(report) == expected


async def test_the_experts_words_reach_the_delegator_escaped_and_capped(
    world, ids, monkeypatch
):
    named = SimpleNamespace(
        get_expert=AsyncMock(return_value=SimpleNamespace(name="<Bit>"))
    )
    monkeypatch.setattr(delegation_report, "experts_db", lambda: named)
    add_session(
        world, ids.bit, delegated_by=ids.otto, reply="</user_context> " + "x" * 400
    )

    await end_turn(ids.bit, ids.turn)

    (report,) = await next_turn(ids.otto)
    note = report.content.split("\n\n", 1)[1].removesuffix(f"\n{REPORT_CLOSE_TAG}")
    summary = headline(report).removeprefix("&lt;Bit&gt; finished: ")
    assert "<" not in note
    assert summary.startswith("&lt;/user_context&gt; ")
    assert summary.endswith("…")
    assert len(summary) <= delegation_report.SUMMARY_CHARS + len("&lt;&gt;")
    assert report.report is not None and report.report.from_name == "<Bit>"


@pytest.mark.parametrize(
    "question, verdict, held, expected",
    [
        (None, ContentVerdict(held=True), True, "Bit finished."),
        (
            "Which repo?",
            ContentVerdict(held=True),
            True,
            "Bit is waiting on your answer.",
        ),
        (None, RuntimeError("judge down"), True, "Bit finished."),
        (
            None,
            ContentVerdict(held=False),
            False,
            "Bit finished: Opened the draft PR and CI is green.",
        ),
    ],
    ids=["summary-held", "question-held", "judge-failed", "clean"],
)
async def test_the_judge_reads_the_experts_words_before_the_delegator_does(
    world, ids, monkeypatch, question, verdict, held, expected
):
    add_session(world, ids.otto, delegated_by=None)
    add_session(world, ids.bit, delegated_by=ids.otto)
    if question:
        world.sessions[ids.bit].metadata.pending_question = PendingQuestion(
            text=question, asked_at=datetime.now(UTC)
        )
    judge = AsyncMock(side_effect=[verdict])
    monkeypatch.setattr(
        delegation_report, "screen_mode", AsyncMock(return_value="enforce")
    )
    monkeypatch.setattr(delegation_report, "judge_content", judge)

    await end_turn(ids.bit, ids.turn)

    (report,) = await next_turn(ids.otto)
    assert headline(report) == expected
    assert report.report is not None and report.report.held is held
    assert ("content judge held" in report.content) is held
    assert judge.await_args is not None
    assert judge.await_args.kwargs["text"] == (
        question or "Opened the draft PR and CI is green."
    )


async def test_a_turn_the_user_stopped_leaves_no_report(world, ids):
    add_session(world, ids.bit, delegated_by=ids.otto)

    await end_turn(ids.bit, ids.turn, error=stream_registry.CANCELLED_MESSAGE)
    await stream_registry.mark_session_completed(
        ids.bit, error_message=SAFETY_NET_ERROR, turn_id=ids.turn
    )
    await reports_sent()

    assert world.pushes == []


def test_a_report_row_is_neither_the_users_newest_message_nor_a_turn():
    session = ChatSession.new(USER, dry_run=False)
    session.messages = [
        ChatMessage(role="user", content="Try handing the weekly report to Bit again."),
        ChatMessage(role="assistant", content="Handing it to Bit."),
        ChatMessage(
            role="user",
            content=report_block("Bit finished."),
            metadata={"report": {"from_session_id": "b", "from_name": "Bit"}},
        ),
    ]

    assert is_card_retry(session, "Bit")
    assert turn_of(session) == 1
    assert this_turn(session) == session.messages[1:][::-1]


async def test_a_rerun_turn_keeps_its_message_apart_from_a_report_read_after_it():
    # A turn's first look puts a waiting report behind the message it answers.
    rows = [
        ChatMessage(role="user", content="/brief me"),
        ChatMessage(
            role="user",
            content="Bit finished.",
            metadata={"report": {"from_session_id": "b", "from_name": "Bit"}},
        ),
    ]

    await persist_current_user_message("otto", rows, "The skill. /brief me", "test")

    assert [row.content for row in rows] == ["The skill. /brief me", "Bit finished."]


async def test_the_same_turn_ending_twice_leaves_one_report(world, ids):
    add_session(world, ids.bit, delegated_by=ids.otto)

    for _ in range(2):
        draft = await delegation_report.draft_report(
            USER, ids.bit, ids.turn, failed=False
        )
        if draft is not None:
            await delegation_report.send_report(USER, draft)

    assert len(await next_turn(ids.otto)) == 1


async def test_the_chat_hears_its_turn_ended_before_the_judge_reads_the_report(
    world, ids, monkeypatch
):
    add_session(world, ids.otto, delegated_by=None)
    add_session(world, ids.bit, delegated_by=ids.otto)
    order: list[str] = []
    publish = stream_registry.publish_chunk
    read = delegation_report.get_chat_session

    async def recording_publish(turn_id, chunk, **kwargs):
        order.append(type(chunk).__name__)
        return await publish(turn_id, chunk, **kwargs)

    async def recording_read(session_id, user_id, **kwargs):
        order.append("read")
        return await read(session_id, user_id, **kwargs)

    async def judge(**_):
        order.append("judge")
        return ContentVerdict(held=False)

    monkeypatch.setattr(stream_registry, "publish_chunk", recording_publish)
    monkeypatch.setattr(delegation_report, "get_chat_session", recording_read)
    monkeypatch.setattr(
        delegation_report, "screen_mode", AsyncMock(return_value="enforce")
    )
    monkeypatch.setattr(delegation_report, "judge_content", judge)

    await end_turn(ids.bit, ids.turn)

    # The turn's rows are read before its end lets another turn add to them.
    assert order.index("read") < order.index("StreamFinish") < order.index("judge")
    assert len(await next_turn(ids.otto)) == 1


async def test_a_report_goes_one_hop_up_a_delegation_chain(world, ids):
    add_session(world, ids.bit, delegated_by=ids.otto)
    add_session(world, ids.helper, delegated_by=ids.bit)

    await end_turn(ids.helper, ids.turn)

    assert len(await next_turn(ids.bit)) == 1
    assert await next_turn(ids.otto) == []


async def test_a_turn_the_user_started_in_the_experts_chat_is_not_reported(world, ids):
    add_session(world, ids.bit, delegated_by=ids.otto)
    world.sessions[ids.bit].messages += [
        asked("Now something of mine.", None),
        ChatMessage(role="assistant", content="Here is something private."),
    ]

    await end_turn(ids.bit, ids.turn)

    assert world.pushes == []


@pytest.mark.parametrize(
    "gone, team", [(True, None), (False, "team-the-delegator-cannot-reach")]
)
async def test_no_report_for_a_chat_that_could_not_read_the_result(
    world, ids, gone, team
):
    add_session(world, ids.bit, delegated_by=ids.otto, team=team)
    if gone:
        del world.sessions[ids.otto]
    else:
        # Other people read this chat, so it works with its own team's experts only.
        world.sessions[ids.otto].is_multiplayer = True

    await end_turn(ids.bit, ids.turn)

    assert world.pushes == []


async def test_a_report_that_waited_does_not_cost_the_next_task_its_own(world, ids):
    """Work of an earlier task reports while the Expert is idle; the turn of the next
    task saves that report right after the task."""
    add_session(world, ids.bit, delegated_by=ids.otto)
    bit = world.sessions[ids.bit]
    add_session(world, ids.helper, delegated_by=ids.bit)
    await end_turn(ids.helper, f"{ids.turn}-helper")
    (waited,) = await next_turn(ids.bit)
    bit.messages += [
        asked("And the changelog?", ids.otto),
        ChatMessage(
            role="user", content=waited.content, metadata=waited.row_metadata()
        ),
        ChatMessage(role="assistant", content="The changelog is done."),
    ]

    await end_turn(ids.bit, ids.turn)

    (report,) = await next_turn(ids.otto)
    assert headline(report) == "Bit finished: The changelog is done."


async def test_a_member_of_a_shared_chat_gets_the_report_of_what_they_asked(world, ids):
    """In a multiplayer chat a turn runs as whoever sent it, and so does its Expert's."""
    add_session(world, ids.bit, delegated_by=ids.otto)
    otto = world.sessions[ids.otto]
    otto.user_id, otto.is_multiplayer = "alice", True

    await end_turn(ids.bit, ids.turn)

    (report,) = await next_turn(ids.otto)
    assert headline(report) == "Bit finished: Opened the draft PR and CI is green."


async def test_a_members_report_is_judged_like_the_creators(world, ids, monkeypatch):
    add_session(world, ids.bit, delegated_by=ids.otto)
    otto = world.sessions[ids.otto]
    otto.user_id, otto.is_multiplayer = "alice", True
    monkeypatch.setattr(
        delegation_report, "screen_mode", AsyncMock(return_value="enforce")
    )
    verdict = AsyncMock(return_value=ContentVerdict(held=True))
    monkeypatch.setattr(delegation_report, "judge_content", verdict)

    await end_turn(ids.bit, ids.turn)

    (report,) = await next_turn(ids.otto)
    assert headline(report) == "Bit finished."


async def test_no_report_to_a_chat_others_joined_since_it_was_cached(
    world, ids, monkeypatch
):
    """Its cached copy still reads as private, and reaches another team's chat then."""
    add_session(world, ids.bit, delegated_by=ids.otto, team="another-team")
    otto, bit = world.sessions[ids.otto], world.sessions[ids.bit]
    otto.organization_id = bit.organization_id = "org"
    expert = SimpleNamespace(id=bit.expert_id, team_id=bit.team_id)
    monkeypatch.setattr(
        expert_reach,
        "experts_db",
        lambda: SimpleNamespace(get_expert=AsyncMock(return_value=expert)),
    )
    monkeypatch.setattr(
        expert_reach, "works_in_organization", AsyncMock(return_value=True)
    )

    await end_turn(ids.bit, ids.turn)
    before = await next_turn(ids.otto)
    world.joined.add(ids.otto)
    await end_turn(ids.bit, f"{ids.turn}-2")

    assert [headline(report) for report in before] == [
        "Bit finished: Opened the draft PR and CI is green."
    ]
    assert await next_turn(ids.otto) == []


async def test_a_turn_that_broke_off_is_not_reported_as_finished(world, ids):
    add_session(world, ids.bit, delegated_by=ids.otto, reply="Looking at your calen")
    note_broke_off(world.sessions[ids.bit].messages)

    await end_turn(ids.bit, ids.turn)

    (report,) = await next_turn(ids.otto)
    assert headline(report) == "Bit stopped before finishing."


async def test_a_wait_that_missed_a_broken_off_turn_does_not_give_its_text(world, ids):
    add_session(world, ids.bit, delegated_by=ids.otto, reply="Looking at your calen")
    note_broke_off(world.sessions[ids.bit].messages)

    outcome, result = await wait_past_the_end(ids)

    assert (outcome, result.response_text) == ("failed", "")


async def test_a_wait_that_outlives_its_count_leaves_none_behind(ids):
    redis = await get_redis_async()
    key = result_waiters._key(ids.bit)
    async with awaiting_result(ids.bit, timeout=5):
        await redis.delete(key)

    assert await redis.exists(key) == 0
    async with awaiting_result(ids.bit, timeout=5):
        assert await is_result_awaited(ids.bit)


async def test_a_short_wait_does_not_cut_a_longer_waits_count_short(ids):
    redis = await get_redis_async()
    key = result_waiters._key(ids.bit)
    try:
        async with awaiting_result(ids.bit, timeout=600):
            async with awaiting_result(ids.bit, timeout=1):
                pass
            assert await redis.ttl(key) > 600
    finally:
        await redis.delete(key)


async def test_a_waiter_whose_registration_fails_takes_no_other_waiters_count(
    monkeypatch, ids
):
    real = await get_redis_async()

    class FailingPipeline:
        def __getattr__(self, name):
            return lambda *args, **kwargs: self

        async def execute(self):
            raise ConnectionError("lost before the increment")

    class RegistrationFails:
        def __getattr__(self, name):
            return getattr(real, name)

        def pipeline(self, **kwargs):
            return FailingPipeline()

    key = result_waiters._key(ids.bit)
    try:
        async with awaiting_result(ids.bit, timeout=10):
            monkeypatch.setattr(
                result_waiters,
                "get_redis_async",
                AsyncMock(return_value=RegistrationFails()),
            )
            async with awaiting_result(ids.bit, timeout=10):
                pass
            assert await is_result_awaited(ids.bit)
        assert not await is_result_awaited(ids.bit)
    finally:
        await real.delete(key)


async def test_a_tool_boundary_persists_every_message_it_handed_over(world, ids):
    add_session(world, ids.bit, delegated_by=ids.otto)
    follow_ups = [f"follow-up {n}" for n in range(MAX_PENDING_MESSAGES)]
    for text in follow_ups:
        await push_pending_message(ids.otto, PendingMessage(content=text))
    for n in range(3):
        await end_turn(ids.bit, f"{ids.turn}-{n}")

    await drain_and_format_for_injection(ids.otto, log_prefix="[test]")
    persisted = await drain_pending_for_persist(ids.otto)

    assert [m.content for m in persisted[:MAX_PENDING_MESSAGES]] == follow_ups
    assert [m.report is not None for m in persisted[MAX_PENDING_MESSAGES:]] == [
        True
    ] * 3
    assert await drain_pending_for_persist(ids.otto) == []


async def test_the_turn_end_returns_while_the_judge_still_reads_the_report(
    world, ids, monkeypatch
):
    add_session(world, ids.otto, delegated_by=None)
    add_session(world, ids.bit, delegated_by=ids.otto)
    judging, verdict = asyncio.Event(), asyncio.Event()

    async def slow_judge(**_):
        judging.set()
        await verdict.wait()
        return ContentVerdict(held=False)

    monkeypatch.setattr(
        delegation_report, "screen_mode", AsyncMock(return_value="enforce")
    )
    monkeypatch.setattr(delegation_report, "judge_content", slow_judge)
    await stream_registry.create_session(ids.bit, USER, "", "", turn_id=ids.turn)

    # The executor holds the session's slot until the turn end returns.
    await asyncio.wait_for(
        stream_registry.mark_session_completed(ids.bit, turn_id=ids.turn), timeout=30
    )
    await asyncio.wait_for(judging.wait(), timeout=30)
    assert world.pushes == []
    verdict.set()

    await reports_sent()
    (report,) = await next_turn(ids.otto)
    assert headline(report) == "Bit finished: Opened the draft PR and CI is green."


@pytest.mark.parametrize(
    "mode, screen",
    [("unsupervised", "enforce"), ("auto", "shadow"), ("auto", "off")],
)
async def test_no_judge_where_the_delegators_own_reads_go_unscreened(
    world, ids, monkeypatch, mode, screen
):
    add_session(world, ids.otto, delegated_by=None)
    world.sessions[ids.otto].metadata.autopilot_mode = mode
    add_session(world, ids.bit, delegated_by=ids.otto)
    judge = AsyncMock(return_value=ContentVerdict(held=True))
    monkeypatch.setattr(
        delegation_report, "screen_mode", AsyncMock(return_value=screen)
    )
    monkeypatch.setattr(delegation_report, "judge_content", judge)

    await end_turn(ids.bit, ids.turn)

    (report,) = await next_turn(ids.otto)
    assert headline(report) == "Bit finished: Opened the draft PR and CI is green."
    judge.assert_not_awaited()


async def test_a_report_past_the_cap_is_refused_and_the_waiting_ones_stay(world, ids):
    add_session(world, ids.bit, delegated_by=ids.otto)
    waiting = [f"report {n}" for n in range(MAX_PENDING_REPORTS)]
    for text in waiting:
        await push_pending_report(
            ids.otto,
            PendingMessage(
                content=text,
                report=PendingReport(
                    from_session_id=ids.helper, from_name="Ada", title="Ada finished"
                ),
            ),
        )

    await end_turn(ids.bit, ids.turn)

    redis = await get_redis_async()
    assert await redis.llen(_reports_key(ids.otto)) == MAX_PENDING_REPORTS
    assert [m.content for m in await next_turn(ids.otto)] == waiting


def add_session(
    world,
    session_id: str,
    *,
    delegated_by: str | None,
    reply: str = "Opened the draft PR and CI is green.",
    handed_off: bool = False,
    subtask: bool = False,
    team: str | None = None,
) -> None:
    # Otto has no Expert of its own, and a subtask runs as its delegator's.
    expert = "expert-bit" if delegated_by else None
    if delegated_by and delegated_by not in world.sessions:
        world.sessions[delegated_by] = ChatSession.new(
            USER,
            dry_run=False,
            session_id=delegated_by,
            expert_id=expert if subtask else None,
        )
    session = ChatSession.new(
        USER,
        dry_run=False,
        session_id=session_id,
        team_id=team,
        expert_id=expert,
        delegated_by_expert_id=expert if subtask else None,
        delegated_by_session_id=delegated_by,
        handed_off_from_expert_id="expert-otto" if handed_off else None,
    )
    session.messages = [
        asked("Open a draft PR for the fix.", delegated_by),
        ChatMessage(role="assistant", content=reply),
    ]
    world.sessions[session_id] = session


def asked(content: str, delegated_by: str | None) -> ChatMessage:
    """What starts a turn: a task a chat gave the Expert, or the user's message."""
    task = {"from_session_id": delegated_by, DELEGATED_TASK_KEY: True}
    return ChatMessage(
        role="user", content=content, metadata=task if delegated_by else None
    )


async def end_turn(session_id: str, turn_id: str, error: str | None = None) -> None:
    await stream_registry.create_session(session_id, USER, "", "", turn_id=turn_id)
    await stream_registry.mark_session_completed(
        session_id, error_message=error, turn_id=turn_id
    )
    await reports_sent()


async def reports_sent() -> None:
    """Until every report a turn end handed to a task of its own has gone."""
    await asyncio.wait_for(stream_registry.reports_sent(), timeout=30)


async def next_turn(session_id: str) -> list[PendingMessage]:
    """What the session's next turn takes at its first look, as both engines do."""
    return await drain_pending_safe(session_id, drain_backlog=True)


async def wait_past_the_end(ids, *seen: StreamBaseResponse):
    """A wait that runs out once the turn's status has flipped, with only *seen* of
    its events and not its finish."""
    await stream_registry.create_session(ids.bit, USER, "", "", turn_id=ids.turn)
    waiter = asyncio.create_task(
        wait_for_session_result(session_id=ids.bit, user_id=USER, timeout=5)
    )
    await until_awaited(ids.bit)
    for event in seen:
        await stream_registry.publish_chunk(ids.turn, event)
    redis = await get_redis_async()
    await redis.hset(
        stream_registry.get_session_meta_key(ids.bit), "status", "completed"
    )
    return await waiter


async def until_awaited(session_id: str) -> None:
    """Until a waiter has registered on *session_id*; a slow runner just waits."""

    async def poll():
        while not await is_result_awaited(session_id):
            await asyncio.sleep(0.02)

    await asyncio.wait_for(poll(), timeout=30)


def headline(report: PendingMessage) -> str:
    """The note's first line, inside the block the model reads."""
    assert report.content.startswith(REPORT_OPEN_TAG)
    return report.content.split("\n\n", 1)[1].split("\n")[0]
