"""Approvals answered for a task, end to end against Postgres and Redis: one
request answering ten cards, and two answers to one card racing."""

import asyncio
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from prisma.enums import ExpertTaskStatus, ReviewStatus
from prisma.models import PendingHumanReview

from backend.api.features.graph_executions.review.model import ReviewItem
from backend.api.features.graph_executions.review.service import process_reviews
from backend.copilot.gate.held_db_test import (
    _hold,
    _new_session,
    _Post,
    _resolved,
    _row,
    _Sent,
)
from backend.copilot.model import ChatMessage
from backend.copilot.pending_messages import PendingMessage
from backend.copilot.tasks.approvals import result_line
from backend.copilot.tasks.facts import TaskFacts, row_facts
from backend.copilot.tasks.level1 import derive
from backend.data.human_review import process_all_reviews_for_execution

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.fixture
def gate_on(mocker):
    mocker.patch("backend.copilot.gate.is_feature_enabled", return_value=True)


async def test_ten_answers_in_one_request_start_one_turn_and_add_up(
    setup_test_user, test_user_id, gate_on
):
    """Send all ten with two unticked: one turn runs the eight, tells the
    Expert not to retry the two, and the card reads "8 sent, 2 not sent"."""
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
    assert result_line(_decided(delivered).result) == "8 sent, 2 not sent"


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


class _ReadTogether:
    """``PendingHumanReview`` whose first read in each task waits for the
    other task's, so both answers see the card before either writes."""

    def __init__(self, barrier: asyncio.Barrier) -> None:
        self._barrier = barrier
        self._waited: set[int] = set()

    def prisma(self) -> "_Actions":
        return _Actions(self)

    async def wait_once(self) -> None:
        task = id(asyncio.current_task())
        if task in self._waited:
            return
        self._waited.add(task)
        await asyncio.wait_for(self._barrier.wait(), timeout=10)


class _Actions:
    def __init__(self, model: _ReadTogether) -> None:
        self._model = model
        self._real = PendingHumanReview.prisma()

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
