"""Right before an alert email or a Briefing, a chat review alert is
re-derived for an account with tasks on, so an approval its task now holds is
not told about twice, and one the keeper may still give a task waits."""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from prisma.enums import AlertCause, AlertConditionStatus

from backend.data.alerts import AlertConditionDTO
from backend.notifications import task_review_alerts

RAISED = datetime(2026, 12, 4, tzinfo=UTC)


def _row(
    cause: AlertCause, key: str, created_at: datetime = RAISED
) -> AlertConditionDTO:
    return AlertConditionDTO(
        id=key,
        user_id="u1",
        cause=cause,
        cause_key=key,
        data={},
        status=AlertConditionStatus.PENDING,
        created_at=created_at,
        sent_at=None,
        briefed_at=None,
    )


CHAT_REVIEW = _row(AlertCause.AWAITING_REVIEW, "awaiting_review:chat:s1")
WORKFLOW_REVIEW = _row(AlertCause.AWAITING_REVIEW, "awaiting_review:graph-1")
AUTH = _row(AlertCause.AUTH_EXPIRED, "auth_expired:gmail")


def _patched(tasks_on: bool, held: frozenset[str] = frozenset()):
    db = MagicMock(
        sync_chat_review_alert=AsyncMock(side_effect=lambda user, chat: chat in held)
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
async def test_with_tasks_on_each_chat_review_alert_is_rederived_and_read_again():
    db, _, client, switch = _patched(tasks_on=True)
    read_again = AsyncMock(return_value=[AUTH])

    with client, switch:
        told = await task_review_alerts.without_task_held_reviews(
            "u1", [CHAT_REVIEW, AUTH], read_again
        )

    assert told == [AUTH]
    db.sync_chat_review_alert.assert_awaited_once_with("u1", "s1")
    read_again.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_chat_alert_the_keeper_may_still_empty_is_held_back():
    """Neither told nor resolved: it stays pending for a later pass."""
    other_chat = _row(AlertCause.AWAITING_REVIEW, "awaiting_review:chat:s2")
    _, _, client, switch = _patched(tasks_on=True, held=frozenset({"s1"}))
    read_again = AsyncMock(return_value=[CHAT_REVIEW, other_chat, AUTH])

    with client, switch:
        told = await task_review_alerts.without_task_held_reviews(
            "u1", [CHAT_REVIEW, other_chat, AUTH], read_again
        )

    assert told == [other_chat, AUTH]


@pytest.mark.asyncio
async def test_with_tasks_off_the_conditions_are_told_as_they_came():
    db, _, client, switch = _patched(tasks_on=False)
    read_again = AsyncMock()

    with client, switch:
        told = await task_review_alerts.without_task_held_reviews(
            "u1", [CHAT_REVIEW, AUTH], read_again
        )

    assert told == [CHAT_REVIEW, AUTH]
    db.sync_chat_review_alert.assert_not_awaited()
    read_again.assert_not_awaited()


@pytest.mark.asyncio
async def test_without_a_chat_review_alert_the_switch_is_not_even_read():
    db, switch_mock, client, switch = _patched(tasks_on=True)
    read_again = AsyncMock()

    with client, switch:
        told = await task_review_alerts.without_task_held_reviews(
            "u1", [WORKFLOW_REVIEW, AUTH], read_again
        )

    assert told == [WORKFLOW_REVIEW, AUTH]
    switch_mock.assert_not_awaited()
    db.sync_chat_review_alert.assert_not_awaited()
    read_again.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("one_left_has_waited", [False, True])
async def test_a_held_chat_alert_lets_no_newer_condition_skip_its_debounce(
    one_left_has_waited,
):
    """The held alert keeps the account due on every pass of the alert
    engine. What is left goes out only once one of it has sat out the
    debounce itself, so conditions raised meanwhile still go out together."""
    debounce_ends = RAISED + timedelta(minutes=10)
    fresh = _row(AlertCause.ZERO_BALANCE, "zero_balance:x", debounce_ends)
    left = [AUTH, fresh] if one_left_has_waited else [fresh]
    _, _, client, switch = _patched(tasks_on=True, held=frozenset({"s1"}))
    read_again = AsyncMock(return_value=[CHAT_REVIEW, *left])

    with client, switch:
        told = await task_review_alerts.without_task_held_reviews(
            "u1", [CHAT_REVIEW, *left], read_again, matured_before=debounce_ends
        )

    assert told == (left if one_left_has_waited else [])
