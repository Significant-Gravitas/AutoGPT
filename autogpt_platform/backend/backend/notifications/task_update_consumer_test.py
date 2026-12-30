"""Otto's task email in the consumer: it takes a slot of the product daily
limit like its siblings, an email the limit drops is not retried, and the
sent hook runs only once the email has really gone."""

from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from prisma.enums import NotificationType

from backend.data.notifications import (
    BaseNotificationData,
    NotificationEventModel,
    TaskUpdateData,
    TaskUpdateItem,
)
from backend.notifications import notifications as delivery
from backend.notifications.conftest import make_db_client
from backend.notifications.notifications import NotificationManager

DATA = TaskUpdateData(
    tasks=[
        TaskUpdateItem(
            kind="needs_you",
            title="Quote follow-ups",
            expert="Max",
            url="https://platform.example/copilot?sessionId=c1#task-t1",
        )
    ],
    task_ids=["t1"],
)
EVENT = NotificationEventModel[TaskUpdateData](
    user_id="user-1", type=NotificationType.TASK_UPDATE, data=DATA
)
MESSAGE = EVENT.model_dump_json()


@pytest.fixture(autouse=True)
def notifications_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(delivery.settings.config, "enable_user_notifications", True)


async def _consume(
    *, slot: bool = True, alerts: bool = True, send_error: Exception | None = None
) -> SimpleNamespace:
    manager = NotificationManager.__new__(NotificationManager)
    send = AsyncMock(side_effect=send_error)
    manager.email_sender = MagicMock(send_notification=send)
    db = make_db_client()
    preference = db.get_user_notification_preference.return_value
    db.get_user_notification_preference.return_value = preference.model_copy(
        update={"alerts_enabled": alerts}
    )
    with (
        patch.object(delivery, "get_database_manager_async_client", return_value=db),
        patch.object(delivery, "claim_daily_send", AsyncMock(return_value=slot)) as cap,
        patch.object(delivery, "greeting_name", AsyncMock(return_value="Sam")),
        patch.object(delivery, "generate_unsubscribe_link", return_value="u"),
        patch.object(delivery, "generate_preference_link", return_value="p"),
        patch.object(delivery, "_utc_today", return_value=date(2026, 12, 4)),
        patch.object(
            delivery.task_update_runner, "on_task_email_sent", AsyncMock()
        ) as sent_hook,
    ):
        try:
            handled: bool | Exception = await manager._process_user_notification(
                MESSAGE
            )
        except RuntimeError as error:
            handled = error
    return SimpleNamespace(handled=handled, send=send, cap=cap, sent_hook=sent_hook)


@pytest.mark.asyncio
async def test_a_task_email_takes_a_slot_of_the_daily_limit_then_reports_its_send():
    outcome = await _consume()

    outcome.cap.assert_awaited_once_with("user-1", 3, date(2026, 12, 4), EVENT.id)
    outcome.send.assert_awaited_once()
    assert outcome.send.await_args.kwargs["notification_type"] is (
        NotificationType.TASK_UPDATE
    )
    outcome.sent_hook.assert_awaited_once_with("user-1", DATA)
    assert outcome.handled is True


@pytest.mark.asyncio
async def test_a_task_email_past_the_daily_limit_is_dropped_not_retried():
    outcome = await _consume(slot=False)

    outcome.send.assert_not_awaited()
    outcome.sent_hook.assert_not_awaited()
    assert outcome.handled is True


@pytest.mark.asyncio
async def test_with_alerts_off_no_task_email_and_no_slot_is_taken():
    outcome = await _consume(alerts=False)

    outcome.cap.assert_not_awaited()
    outcome.send.assert_not_awaited()
    outcome.sent_hook.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_sent_hook_does_not_run_for_an_email_that_failed():
    outcome = await _consume(send_error=RuntimeError("Postmark is down"))

    assert isinstance(outcome.handled, RuntimeError)
    outcome.sent_hook.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_sent_hook_never_raises_after_the_email_is_out():
    """A raise here would make the consumer retry, and send the email again."""
    with patch.object(
        delivery.task_update_runner.logger, "info", side_effect=RuntimeError("down")
    ):
        await delivery.task_update_runner.on_task_email_sent("user-1", DATA)
    await delivery.task_update_runner.on_task_email_sent(
        "user-1", BaseNotificationData()
    )
