"""Doubles shared by the push trigger tests: the phone sender, the browser's
Web Push, the per-expert switch, the web app's presence and the reviews a
delayed approval looks up again."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from prisma.enums import ReviewStatus

from backend.data import notification_bus
from backend.data.notification_bus import AsyncRedisNotificationEventBus
from backend.notifications.push import delivery, triggers


@pytest.fixture
def sent(mocker):
    """Every message that would reach the phone, as (user_id, message)."""
    messages: list = []

    async def _send(user_id, message):
        messages.append((user_id, message))
        return 1

    mocker.patch.object(delivery, "send_to_user", side_effect=_send)
    return messages


@pytest.fixture
def web_push(mocker):
    mocker.patch.object(AsyncRedisNotificationEventBus, "publish_event", AsyncMock())
    return mocker.patch.object(notification_bus, "send_push_for_user", AsyncMock())


@pytest.fixture(autouse=True)
def mutes(mocker):
    """No expert is turned off unless a test says so."""
    db = MagicMock(
        is_expert_muted=AsyncMock(return_value=False),
        is_chat_muted=AsyncMock(return_value=False),
        is_graph_execution_muted=AsyncMock(return_value=False),
    )
    mocker.patch.object(triggers, "expert_notifications_db", return_value=db)
    mocker.patch.object(notification_bus, "expert_notifications_db", return_value=db)
    return db


@pytest.fixture(autouse=True)
def on_web(mocker):
    """The web app is not in use unless a test says so."""
    return mocker.patch.object(
        delivery, "is_active_on_web", AsyncMock(return_value=False)
    )


@pytest.fixture(autouse=True)
def reviews(mocker):
    """Every review still waits unless a test says so."""
    db = MagicMock(
        get_reviews_by_node_exec_ids=AsyncMock(
            side_effect=lambda ids, _user_id: {
                review_id: MagicMock(status=ReviewStatus.WAITING) for review_id in ids
            }
        )
    )
    mocker.patch.object(triggers, "review_db", return_value=db)
    return db
