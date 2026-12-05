from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.notifications import review_alerts
from backend.notifications.push.triggers_test import _first_by


@pytest.fixture
def alerts(mocker):
    db = MagicMock(
        get_alert_condition=AsyncMock(return_value=None),
        resolve_alert_condition=AsyncMock(),
        raise_alert_condition=AsyncMock(),
    )
    mocker.patch.object(review_alerts, "alerts_db", db)
    mocker.patch.object(review_alerts, "push_review_waiting", AsyncMock())
    return db


def _waiting(mocker, rows):
    """The waiting reviews as the alert reads them: their number and the queue's
    ends, in the order each read asks for. Never the rows themselves, which hold
    payloads."""
    count = AsyncMock(return_value=len(rows))
    mocker.patch.object(
        review_alerts.PendingHumanReview,
        "prisma",
        return_value=MagicMock(spec_set=["count"], count=count),
    )

    async def find_first(*, where, order):
        return _first_by(rows, order)

    mocker.patch.object(
        review_alerts._QueueEnd,
        "prisma",
        return_value=MagicMock(spec_set=["find_first"], find_first=find_first),
    )
    return count


@pytest.mark.asyncio
async def test_a_chat_alert_counts_old_shape_rows_and_clears_the_old_key(
    mocker, alerts
):
    count = _waiting(mocker, [])

    await review_alerts.sync_awaiting_review("u1", chat_session_id="s1")

    where = count.await_args.kwargs["where"]
    assert {"chatSessionId": "s1"} in where["OR"]
    assert {"graphExecId": "copilot-session-s1"} in where["OR"]
    resolved = [c.args[1] for c in alerts.resolve_alert_condition.await_args_list]
    assert resolved == ["awaiting_review:copilot-session-s1", "awaiting_review:chat:s1"]


@pytest.mark.asyncio
async def test_a_waiting_chat_review_raises_a_chat_alert(mocker, alerts):
    _waiting(mocker, [MagicMock(createdAt=datetime(2026, 9, 24, tzinfo=timezone.utc))])

    await review_alerts.sync_awaiting_review("u1", chat_session_id="s1")

    kwargs = alerts.raise_alert_condition.await_args.kwargs
    assert kwargs["cause_key"] == "awaiting_review:chat:s1"
    assert kwargs["data"]["cta_path"] == "/copilot?sessionId=s1"


@pytest.mark.asyncio
async def test_an_agent_alert_counts_its_waiting_reviews_without_loading_them(
    mocker, alerts
):
    # Ids sort against time, so only the createdAt keys pick the right ends.
    count = _waiting(
        mocker,
        [
            _review("review-b", 8, 20),
            _review("review-a", 9, 40),
            _review("review-c", 8, 5),
        ],
    )
    mocker.patch.object(
        review_alerts, "get_graph_metadata", AsyncMock(return_value=None)
    )

    await review_alerts.sync_awaiting_review("u1", "graph-12345")

    assert count.await_args.kwargs["where"] == {
        "graphId": "graph-12345",
        "userId": "u1",
        "status": review_alerts.ReviewStatus.WAITING,
    }
    kwargs = alerts.raise_alert_condition.await_args.kwargs
    assert kwargs["cause_key"] == "awaiting_review:graph-12345"
    assert kwargs["data"]["count"] == 3
    assert kwargs["data"]["since_label"] == "24 Sep 2026, 08:05 UTC"
    assert review_alerts.push_review_waiting.call_args.args[4] == "review-a"
    # The alert reads the queue's ends through a model that leaves `payload` out.
    assert set(review_alerts._QueueEnd.model_fields) == {"createdAt", "nodeExecId"}


@pytest.mark.asyncio
async def test_a_failed_read_of_the_old_count_still_raises_the_alert(mocker, alerts):
    alerts.get_alert_condition.side_effect = RuntimeError("database hiccup")
    _waiting(mocker, [MagicMock(createdAt=datetime(2026, 9, 24, tzinfo=timezone.utc))])

    await review_alerts.sync_awaiting_review("u1", chat_session_id="s1")

    alerts.raise_alert_condition.assert_awaited_once()
    previous_count = review_alerts.push_review_waiting.call_args.args[3]
    assert previous_count == 0


@pytest.mark.asyncio
async def test_a_review_counted_but_not_yet_read_leaves_the_alert_alone(mocker, alerts):
    # The newest read saw an empty queue; the count, read after it, sees a review.
    count = _waiting(mocker, [])
    count.return_value = 1

    await review_alerts.sync_awaiting_review("u1", "graph-12345")

    alerts.resolve_alert_condition.assert_not_awaited()
    alerts.raise_alert_condition.assert_not_awaited()


def _review(node_exec_id: str, hour: int, minute: int):
    return review_alerts._QueueEnd(
        nodeExecId=node_exec_id,
        createdAt=datetime(2026, 9, 24, hour, minute, tzinfo=timezone.utc),
    )
