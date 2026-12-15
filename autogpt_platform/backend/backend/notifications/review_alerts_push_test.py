"""The phone push of a review alert follows the alert's own count. With tasks
on for the person, a chat's alert leaves out the approvals that a task needing
the person asks for, and so does its push: the badge counts the approvals
left, and the newest of those is the one claimed. A workflow's alert, and a
chat's with tasks off, ring as they always did."""

import asyncio
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest
from prisma.enums import ExpertTaskStatus

from backend.notifications import review_alerts
from backend.notifications.review_push_fixtures import first_by, read_transaction

T0 = datetime(2026, 12, 1, tzinfo=UTC)


@pytest.fixture
def alerts(mocker) -> MagicMock:
    db = MagicMock(
        get_alert_condition=AsyncMock(return_value=None),
        resolve_alert_condition=AsyncMock(),
        raise_alert_condition=AsyncMock(),
    )
    mocker.patch.object(review_alerts, "alerts_db", db)
    return db


@pytest.fixture
def push(mocker) -> AsyncMock:
    return mocker.patch.object(review_alerts, "push_review_waiting", AsyncMock())


def _queue(mocker, *, tasks_on: bool, asked_for: Iterable[str] = ()) -> AsyncMock:
    """Cards A then B wait; a task that needs the person holds *asked_for*.
    The queue is counted and its ends read; only a chat with tasks on loads
    the rows themselves."""
    cards = [
        MagicMock(createdAt=T0 + timedelta(minutes=n), nodeExecId=card)
        for n, card in enumerate("AB")
    ]
    mocker.patch.object(review_alerts, "transaction", read_transaction)
    mocker.patch.object(
        review_alerts.PendingHumanReview,
        "prisma",
        return_value=MagicMock(
            spec_set=["count", "find_many"],
            count=AsyncMock(return_value=len(cards)),
            find_many=AsyncMock(return_value=cards),
        ),
    )

    async def find_first(*, where, order):
        return first_by(cards, order)

    mocker.patch.object(
        review_alerts._QueueEnd,
        "prisma",
        return_value=MagicMock(spec_set=["find_first"], find_first=find_first),
    )
    mocker.patch.object(
        review_alerts, "tasks_enabled", AsyncMock(return_value=tasks_on)
    )
    needs_you = MagicMock(status=ExpertTaskStatus.NEEDS_YOU)
    held = set(asked_for)

    async def task_of(user_id, kind, ref_id, call_id, *, parked_at):
        return needs_you if ref_id in held else None

    find = AsyncMock(side_effect=task_of)
    mocker.patch.object(
        review_alerts, "expert_tasks_db", return_value=MagicMock(find_task_by_link=find)
    )
    mocker.patch.object(review_alerts, "tool_call_id", return_value="")
    return find


async def _rung(push: AsyncMock) -> tuple[int, int, str]:
    """The badge count, the count before and the review id claimed."""
    await asyncio.sleep(0)
    _, _, cause, previous, newest = push.call_args.args
    return cause.count, previous, newest


async def test_with_tasks_off_the_push_counts_every_waiting_card(mocker, alerts, push):
    _queue(mocker, tasks_on=False, asked_for={"B"})

    await review_alerts.sync_awaiting_review("u1", chat_session_id="s1")

    assert await _rung(push) == (2, 0, "B")


async def test_with_tasks_on_the_push_leaves_out_a_card_a_task_asks_for(
    mocker, alerts, push
):
    _queue(mocker, tasks_on=True, asked_for={"B"})

    await review_alerts.sync_awaiting_review("u1", chat_session_id="s1")

    assert alerts.raise_alert_condition.await_args.kwargs["data"]["count"] == 1
    assert await _rung(push) == (1, 0, "A")


async def test_with_tasks_on_a_card_no_task_asks_for_rings(mocker, alerts, push):
    _queue(mocker, tasks_on=True, asked_for={"A"})

    await review_alerts.sync_awaiting_review("u1", chat_session_id="s1")

    assert await _rung(push) == (1, 0, "B")


async def test_with_tasks_on_nothing_rings_when_tasks_ask_for_every_card(
    mocker, alerts, push
):
    _queue(mocker, tasks_on=True, asked_for={"A", "B"})

    await review_alerts.sync_awaiting_review("u1", chat_session_id="s1")

    push.assert_not_called()
    alerts.raise_alert_condition.assert_not_awaited()
    resolved = [c.args[1] for c in alerts.resolve_alert_condition.await_args_list]
    assert resolved[-1] == "awaiting_review:chat:s1"


async def test_a_workflows_alert_rings_as_before_with_tasks_on(mocker, alerts, push):
    find = _queue(mocker, tasks_on=True, asked_for={"A", "B"})
    mocker.patch.object(
        review_alerts, "get_graph_metadata", AsyncMock(return_value=None)
    )

    await review_alerts.sync_awaiting_review("u1", graph_id="graph-1234")

    assert await _rung(push) == (2, 0, "B")
    find.assert_not_awaited()


async def test_with_tasks_off_a_chat_queue_is_counted_not_loaded(mocker, alerts, push):
    """As on dev: the rows, payloads and all, are read only to find the
    approvals a task holds, which only tasks on needs."""
    _queue(mocker, tasks_on=False)

    await review_alerts.sync_awaiting_review("u1", chat_session_id="s1")

    assert await _rung(push) == (2, 0, "B")
    review_alerts.PendingHumanReview.prisma().find_many.assert_not_awaited()
