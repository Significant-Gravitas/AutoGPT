from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.notifications import review_alerts
from backend.notifications.push.triggers_test import _first_by, _snapshot


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("metadata_org", "metadata_team", "expected_name"),
    [
        ("org-1", "team-1", "Named Agent"),
        ("org-other", "team-other", "Workflow graph-12"),
    ],
)
async def test_review_alert_uses_graph_name_only_for_matching_scope(
    mocker, alerts, metadata_org, metadata_team, expected_name
):
    _waiting(
        mocker,
        [
            review_alerts._QueueEnd(
                nodeExecId="review-1",
                createdAt=datetime(2026, 8, 27, 12, 30, tzinfo=timezone.utc),
                organizationId="org-1",
                teamId="team-1",
                graphVersion=1,
            )
        ],
    )
    # Not in the library: the alert links to the builder.
    mocker.patch.object(
        review_alerts,
        "get_library_agent_id_by_graph_id",
        AsyncMock(return_value=None),
    )
    mocker.patch.object(
        review_alerts,
        "get_graph_metadata",
        AsyncMock(
            return_value=SimpleNamespace(
                name="Named Agent",
                organization_id=metadata_org,
                team_id=metadata_team,
            )
        ),
    )

    await review_alerts.sync_awaiting_review("user-1", "graph-123456", "exec-1")

    raised = alerts.raise_alert_condition.await_args.kwargs
    assert raised["data"]["agent"] == expected_name
    assert raised["organization_id"] == "org-1"
    assert raised["team_id"] == "team-1"


@pytest.mark.asyncio
async def test_reviews_in_two_scopes_raise_no_alert(mocker, alerts):
    """One alert's reviews live in one organization and team: when fewer of
    them count within the first one's, the alert isn't raised."""
    count = _waiting(mocker, [_review("review-a", 8, 5), _review("review-b", 9, 0)])
    count.side_effect = [2, 1]

    await review_alerts.sync_awaiting_review("u1", "graph-12345")

    alerts.raise_alert_condition.assert_not_awaited()


@pytest.fixture
def alerts(mocker):
    db = MagicMock(
        get_alert_condition=AsyncMock(return_value=None),
        resolve_alert_condition=AsyncMock(),
        raise_alert_condition=AsyncMock(),
    )
    mocker.patch.object(review_alerts, "alerts_db", db)
    mocker.patch.object(review_alerts, "transaction", _snapshot)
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
    _waiting(
        mocker,
        [
            MagicMock(
                createdAt=datetime(2026, 9, 24, tzinfo=timezone.utc),
                organizationId="org-1",
                teamId="team-1",
            )
        ],
    )

    await review_alerts.sync_awaiting_review("u1", chat_session_id="s1")

    kwargs = alerts.raise_alert_condition.await_args.kwargs
    assert kwargs["cause_key"] == "awaiting_review:chat:s1"
    # The link opens the chat in its own org and team.
    assert (
        kwargs["data"]["cta_path"]
        == "/copilot?organizationId=org-1&teamId=team-1&sessionId=s1"
    )
    # A chat names no run to hold an org's alert to: the alert is the person's.
    assert (
        kwargs["organization_id"],
        kwargs["team_id"],
        kwargs["source_graph_execution_id"],
    ) == (None, None, None)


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
    mocker.patch.object(
        review_alerts,
        "get_library_agent_id_by_graph_id",
        AsyncMock(return_value=None),
    )

    await review_alerts.sync_awaiting_review("u1", "graph-12345")

    assert count.await_args_list[0].kwargs["where"] == {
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
    assert set(review_alerts._QueueEnd.model_fields) == {
        "createdAt",
        "nodeExecId",
        "organizationId",
        "teamId",
        "graphVersion",
        "graphExecId",
    }


@pytest.mark.asyncio
async def test_a_failed_read_of_the_old_count_still_raises_the_alert(mocker, alerts):
    alerts.get_alert_condition.side_effect = RuntimeError("database hiccup")
    _waiting(mocker, [MagicMock(createdAt=datetime(2026, 9, 24, tzinfo=timezone.utc))])

    await review_alerts.sync_awaiting_review("u1", chat_session_id="s1")

    alerts.raise_alert_condition.assert_awaited_once()
    previous_count = review_alerts.push_review_waiting.call_args.args[3]
    assert previous_count == 0


def _review(node_exec_id: str, hour: int, minute: int):
    return review_alerts._QueueEnd(
        nodeExecId=node_exec_id,
        createdAt=datetime(2026, 9, 24, hour, minute, tzinfo=timezone.utc),
        organizationId="org-1",
    )
