"""Right before an alert email, a chat review alert is re-derived for an
account with tasks on, so an approval its task now holds is not emailed twice."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from prisma.enums import AlertCause, AlertConditionStatus

from backend.data.alerts import AlertConditionDTO
from backend.notifications import task_review_alerts


def _row(cause: AlertCause, key: str) -> AlertConditionDTO:
    return AlertConditionDTO(
        id=key,
        user_id="u1",
        cause=cause,
        cause_key=key,
        data={},
        status=AlertConditionStatus.PENDING,
        created_at=datetime(2026, 12, 4, tzinfo=UTC),
        sent_at=None,
        briefed_at=None,
    )


CHAT_REVIEW = _row(AlertCause.AWAITING_REVIEW, "awaiting_review:chat:s1")
WORKFLOW_REVIEW = _row(AlertCause.AWAITING_REVIEW, "awaiting_review:graph-1")
AUTH = _row(AlertCause.AUTH_EXPIRED, "auth_expired:gmail")


def _patched(tasks_on: bool, reread: list[AlertConditionDTO]):
    db = MagicMock(
        sync_chat_review_alert=AsyncMock(),
        get_pending_alert_conditions=AsyncMock(return_value=reread),
    )
    switch = AsyncMock(return_value=tasks_on)
    return (
        db,
        switch,
        patch.object(
            task_review_alerts, "get_database_manager_async_client", return_value=db
        ),
        patch.object(task_review_alerts, "tasks_enabled", switch),
    )


@pytest.mark.asyncio
async def test_with_tasks_on_chat_review_alerts_are_rederived_and_reread():
    db, _, client, switch = _patched(tasks_on=True, reread=[AUTH])

    with client, switch:
        kept = await task_review_alerts.without_task_held_reviews(
            "u1", [CHAT_REVIEW, AUTH]
        )

    db.sync_chat_review_alert.assert_awaited_once_with("u1", "s1")
    assert kept == [AUTH]


@pytest.mark.asyncio
async def test_with_tasks_off_the_alerts_go_out_as_they_were():
    db, _, client, switch = _patched(tasks_on=False, reread=[])

    with client, switch:
        kept = await task_review_alerts.without_task_held_reviews(
            "u1", [CHAT_REVIEW, AUTH]
        )

    assert kept == [CHAT_REVIEW, AUTH]
    db.sync_chat_review_alert.assert_not_awaited()
    db.get_pending_alert_conditions.assert_not_awaited()


@pytest.mark.asyncio
async def test_without_a_chat_review_alert_the_switch_is_not_even_read():
    db, switch_mock, client, switch = _patched(tasks_on=True, reread=[])

    with client, switch:
        kept = await task_review_alerts.without_task_held_reviews(
            "u1", [WORKFLOW_REVIEW, AUTH]
        )

    assert kept == [WORKFLOW_REVIEW, AUTH]
    switch_mock.assert_not_awaited()
    db.sync_chat_review_alert.assert_not_awaited()
