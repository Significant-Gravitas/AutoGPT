"""Approvals answered for a task, end to end against Postgres and Redis: one
request answering ten cards, two answers to one card racing, a grouped answer
racing a single one, and an answer given while a turn runs."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from prisma import Prisma
from prisma.enums import ExpertTaskStatus, ReviewStatus
from prisma.models import PendingHumanReview

from backend.api.features.graph_executions.review.model import ReviewItem
from backend.api.features.graph_executions.review.service import process_reviews
from backend.copilot.gate import held
from backend.copilot.gate.held_db_test import (
    _hold,
    _new_session,
    _Post,
    _resolved,
    _row,
    _Sent,
)
from backend.copilot.model import CHAT_STATUS_IDLE, CHAT_STATUS_RUNNING, ChatMessage
from backend.copilot.pending_messages import PendingMessage
from backend.copilot.tasks.approvals import result_line
from backend.copilot.tasks.facts import TaskFacts, row_facts
from backend.copilot.tasks.level1 import derive
from backend.data.db import transaction
from backend.data.db_accessors import chat_db
from backend.data.human_review import process_all_reviews_for_execution
from backend.util.testing import cancel_left_running

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.fixture
def gate_on(mocker):
    mocker.patch("backend.copilot.gate.get_flag_variant", return_value=True)


async def test_ten_answers_in_one_request_start_one_turn_and_add_up(
    setup_test_user, test_user_id, gate_on
):
    """Send all ten with two unticked: one turn runs the eight, tells the
    Expert not to retry the two, and the card reads "8 posted, 2 not posted"."""
    session = await _new_session(test_user_id)
    cards = [await _hold(session, test_user_id, f"invoice {n}") for n in range(10)]
    dispatch = AsyncMock()

    with patch("backend.copilot.executor.utils.dispatch_turn", dispatch):
        outcome = await process_reviews(
            test_user_id,
            [
                ReviewItem(node_exec_id=card, approved=n < 8)
                for n, card in enumerate(cards)
            ],
        )
    sender = _Sent()
    with patch("backend.copilot.tools.get_tool", return_value=sender):
        delivered = await _resolved(test_user_id, session)

    assert (outcome.approved_count, outcome.rejected_count) == (8, 2)
    dispatch.assert_awaited_once()
    assert len(sender.runs) == 8
    declined = [r for r in delivered if _outcome(r) == "rejected"]
    assert len(declined) == 2
    assert all("Do not retry it" in row.content for row in declined)
    assert result_line(_decided(delivered).result) == "8 posted, 2 not posted"


async def test_the_same_answer_from_chat_and_home_runs_the_action_once(
    setup_test_user, test_user_id, gate_on
):
    session = await _new_session(test_user_id)
    card = await _hold(session, test_user_id, "twice")
    dispatch = AsyncMock()

    with patch("backend.copilot.executor.utils.dispatch_turn", dispatch):
        for _surface in ("chat", "home"):
            outcome = await process_reviews(
                test_user_id, [ReviewItem(node_exec_id=card, approved=True)]
            )
            assert outcome.approved_count == 1
    poster = _Post()
    with patch("backend.copilot.tools.get_tool", return_value=poster):
        delivered = await _resolved(test_user_id, session)

    dispatch.assert_awaited_once()
    assert len(poster.runs) == 1 and len(delivered) == 1


async def test_a_later_answer_that_disagrees_is_refused_and_the_first_stands(
    setup_test_user, test_user_id, gate_on
):
    """The page that lost sees the card leave as "Answered elsewhere"."""
    session = await _new_session(test_user_id)
    card = await _hold(session, test_user_id, "chat first")
    with patch("backend.copilot.executor.utils.dispatch_turn", AsyncMock()):
        await process_reviews(
            test_user_id, [ReviewItem(node_exec_id=card, approved=True)]
        )

        with pytest.raises(ValueError, match="already processed"):
            await process_reviews(
                test_user_id, [ReviewItem(node_exec_id=card, approved=False)]
            )

    row = await _row(card, test_user_id)
    assert row is not None and row.status == ReviewStatus.APPROVED


async def test_two_answers_racing_on_one_card_let_exactly_one_win(
    setup_test_user, test_user_id, gate_on
):
    """Both answers read the card as waiting before either writes; only one
    decision may land, and the other is refused rather than overwriting it."""
    session = await _new_session(test_user_id)
    card = await _hold(session, test_user_id, "race")
    barrier = asyncio.Barrier(2)

    with patch("backend.data.human_review.PendingHumanReview", _ReadTogether(barrier)):
        results = await asyncio.gather(
            *(
                process_all_reviews_for_execution(
                    test_user_id, {card: (decision, None, None)}
                )
                for decision in (ReviewStatus.APPROVED, ReviewStatus.REJECTED)
            ),
            return_exceptions=True,
        )

    refused = [r for r in results if isinstance(r, ValueError)]
    assert len(refused) == 1
    [won] = [r for r in results if not isinstance(r, BaseException)]
    row = await _row(card, test_user_id)
    assert row is not None and row.status == won[card].status


async def test_a_grouped_answer_that_loses_one_card_lands_none_of_it(
    setup_test_user, test_user_id, gate_on
):
    """Home approves three cards while the chat declines the first: Home has
    read all three as waiting when the chat's answer lands, just before Home
    takes the chat's lock. The chat's answer stands and Home's is refused
    whole, so the other two still wait instead of landing with no turn to
    carry them. Sent again, they start one turn with all three answers."""
    session = await _new_session(test_user_id)
    shared, *rest = [await _hold(session, test_user_id, f"card {n}") for n in range(3)]
    order = _ChatAnswersFirst()
    dispatch = AsyncMock()

    with patch("backend.copilot.executor.utils.dispatch_turn", dispatch):
        with patch("backend.data.human_review.transaction", order.transaction):
            home = asyncio.create_task(
                _answer_from(
                    "home",
                    test_user_id,
                    [
                        ReviewItem(node_exec_id=c, approved=True)
                        for c in (shared, *rest)
                    ],
                )
            )
            try:
                await asyncio.wait_for(order.home_at_lock.wait(), timeout=10)
                chat = asyncio.create_task(
                    _answer_from(
                        "chat",
                        test_user_id,
                        [ReviewItem(node_exec_id=shared, approved=False)],
                        wait_for_other_cards=True,
                    )
                )
                assert (await asyncio.wait_for(chat, timeout=10)).rejected_count == 1
                order.chat_done.set()
                with pytest.raises(ValueError, match="already processed"):
                    await asyncio.wait_for(home, timeout=10)
            finally:
                await cancel_left_running(home)

        assert await _statuses(test_user_id, shared, *rest) == [
            ReviewStatus.REJECTED,
            ReviewStatus.WAITING,
            ReviewStatus.WAITING,
        ]
        dispatch.assert_not_awaited()

        again = await process_reviews(
            test_user_id, [ReviewItem(node_exec_id=c, approved=True) for c in rest]
        )
    sender = _Sent()
    with patch("backend.copilot.tools.get_tool", return_value=sender):
        delivered = await _resolved(test_user_id, session)

    assert again.approved_count == 2
    dispatch.assert_awaited_once()
    assert len(sender.runs) == 2
    assert sorted(_outcome(r) for r in delivered) == [
        "approved",
        "approved",
        "rejected",
    ]


async def test_an_answer_while_the_expert_works_runs_when_its_turn_ends(
    setup_test_user, test_user_id, gate_on
):
    """Answered on Home mid-turn: nothing starts over the running turn, and
    that turn's end starts exactly one turn to run the answer."""
    session = await _new_session(test_user_id)
    card = await _hold(session, test_user_id, "mid-turn")
    assert await chat_db().update_chat_session_status(
        session_id=session.session_id,
        expect_status=CHAT_STATUS_IDLE,
        status=CHAT_STATUS_RUNNING,
        user_id=test_user_id,
    )
    dispatch = AsyncMock()

    with patch("backend.copilot.executor.utils.dispatch_turn", dispatch):
        try:
            outcome = await process_reviews(
                test_user_id, [ReviewItem(node_exec_id=card, approved=True)]
            )
            dispatch.assert_not_awaited()
        finally:
            await chat_db().update_chat_session_status(
                session_id=session.session_id,
                expect_status=CHAT_STATUS_RUNNING,
                status=CHAT_STATUS_IDLE,
                user_id=test_user_id,
            )
        # The running turn's end, then a second wake that finds nothing new.
        await held.wake(test_user_id, session.session_id)
        await held.wake(test_user_id, session.session_id)

    assert outcome.approved_count == 1
    dispatch.assert_awaited_once()


_SURFACE: ContextVar[str] = ContextVar("surface", default="")


async def _answer_from(surface: str, user_id: str, items, **kwargs):
    _SURFACE.set(surface)
    return await process_reviews(user_id, items, **kwargs)


async def _statuses(user_id: str, *cards: str) -> list[ReviewStatus | None]:
    rows = [await _row(card, user_id) for card in cards]
    return [row.status if row else None for row in rows]


class _ChatAnswersFirst:
    """The answers' ``transaction``, holding Home at the door of the chat's
    lock: Home has made every read it makes outside the lock, and goes in
    once the chat's answer has landed whole. Holding Home inside the lock
    instead would hold the chat out with it, since every answer takes the
    lock before it reads."""

    def __init__(self) -> None:
        self.home_at_lock = asyncio.Event()
        self.chat_done = asyncio.Event()

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[Prisma]:
        if _SURFACE.get() == "home":
            self.home_at_lock.set()
            await asyncio.wait_for(self.chat_done.wait(), timeout=10)
        async with transaction() as tx:
            yield tx


class _ReadTogether:
    """``PendingHumanReview`` whose first read in each task waits for the
    other task's, so both answers see the card before either writes."""

    def __init__(self, barrier: asyncio.Barrier) -> None:
        self._barrier = barrier
        self._waited: set[int] = set()

    def prisma(self, client: Any = None) -> "_Actions":
        return _Actions(self, client)

    async def wait_once(self) -> None:
        task = id(asyncio.current_task())
        if task in self._waited:
            return
        self._waited.add(task)
        await asyncio.wait_for(self._barrier.wait(), timeout=10)


class _Actions:
    def __init__(self, model: _ReadTogether, client: Any) -> None:
        self._model = model
        self._real = PendingHumanReview.prisma(client)

    async def find_many(self, **kwargs: Any) -> Any:
        rows = await self._real.find_many(**kwargs)
        await self._model.wait_once()
        return rows

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


def _outcome(row: PendingMessage) -> str:
    return (row.metadata or {})["held_call"]["outcome"]


def _decided(delivered: list[PendingMessage]):
    rows = [
        ChatMessage(role="user", content=r.content, metadata=r.metadata, sequence=n)
        for n, r in enumerate(delivered, start=1)
    ]
    facts = TaskFacts(
        outcome="completed",
        paused=False,
        archived=False,
        question_open=False,
        waiting_approvals=0,
        scheduled=False,
        status=ExpertTaskStatus.NEEDS_YOU,
        steps=[],
        result=None,
        waiting_on="Your OK on 10 actions",
        rows=row_facts(rows, after_sequence=0),
    )
    decision = derive(facts)
    assert decision is not None
    return decision
