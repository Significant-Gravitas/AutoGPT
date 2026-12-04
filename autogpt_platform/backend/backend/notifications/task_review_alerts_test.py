"""Right before an alert email or a Briefing, a chat review alert is
re-derived for an account with tasks on, so an approval its task now holds is
not told about twice."""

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


def _patched(tasks_on: bool):
    db = MagicMock(sync_chat_review_alert=AsyncMock())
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
async def test_with_tasks_on_each_chat_review_alert_is_rederived():
    db, _, client, switch = _patched(tasks_on=True)

    with client, switch:
        rederived = await task_review_alerts.rederive_task_held_reviews(
            "u1", [CHAT_REVIEW, AUTH]
        )

    assert rederived is True
    db.sync_chat_review_alert.assert_awaited_once_with("u1", "s1")


@pytest.mark.asyncio
async def test_with_tasks_off_nothing_is_rederived():
    db, _, client, switch = _patched(tasks_on=False)

    with client, switch:
        rederived = await task_review_alerts.rederive_task_held_reviews(
            "u1", [CHAT_REVIEW, AUTH]
        )

    assert rederived is False
    db.sync_chat_review_alert.assert_not_awaited()


@pytest.mark.asyncio
async def test_without_a_chat_review_alert_the_switch_is_not_even_read():
    db, switch_mock, client, switch = _patched(tasks_on=True)

    with client, switch:
        rederived = await task_review_alerts.rederive_task_held_reviews(
            "u1", [WORKFLOW_REVIEW, AUTH]
        )

    assert rederived is False
    switch_mock.assert_not_awaited()
    db.sync_chat_review_alert.assert_not_awaited()
