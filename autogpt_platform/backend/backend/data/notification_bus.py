from __future__ import annotations

import asyncio
import logging
import time
from typing import AsyncGenerator

from pydantic import BaseModel, field_serializer

from backend.api.model import NotificationPayload
from backend.data.db_accessors import expert_notifications_db
from backend.data.event_bus import AsyncRedisEventBus
from backend.data.push_sender import send_push_for_user
from backend.notifications.push.live_activity_push import finish_live_activities
from backend.notifications.push.triggers import push_chat_finished
from backend.util.settings import Settings

logger = logging.getLogger(__name__)
_settings = Settings()

# Strong refs for in-flight push fanout tasks. asyncio only keeps weak refs
# to tasks, so a fire-and-forget create_task can be GC'd mid-run.
_push_tasks: set[asyncio.Task] = set()


class NotificationEvent(BaseModel):
    """Generic notification event destined for websocket delivery."""

    user_id: str
    payload: NotificationPayload

    @field_serializer("payload")
    def serialize_payload(self, payload: NotificationPayload):
        """Ensure extra fields survive Redis serialization."""
        return payload.model_dump()


async def _safe_send_push(user_id: str, payload: NotificationPayload) -> None:
    """Deliver web push for a notification, swallowing errors."""
    try:
        if await _from_muted_expert(user_id, payload):
            return
        await send_push_for_user(user_id, payload)
    except Exception:
        logger.exception("Failed to send web push for user %s", user_id)


async def _from_muted_expert(user_id: str, payload: NotificationPayload) -> bool:
    """Whether a finished chat is with an expert the user turned off."""
    data = payload.model_dump()
    session_id = data.get("session_id")
    if data.get("type") != "copilot_completion" or not isinstance(session_id, str):
        return False
    return await expert_notifications_db().is_chat_muted(user_id, session_id)


def _hold(task: asyncio.Task) -> None:
    _push_tasks.add(task)
    task.add_done_callback(_push_tasks.discard)


class AsyncRedisNotificationEventBus(AsyncRedisEventBus[NotificationEvent]):
    Model = NotificationEvent  # type: ignore

    @property
    def event_bus_name(self) -> str:
        return _settings.config.notification_event_bus_name

    async def publish(self, event: NotificationEvent) -> None:
        await self.publish_event(event, event.user_id)
        # Skip OS push for onboarding step toasts — those are in-page only.
        # TODO: remove once the onboarding/wallet rework lands and decides
        # per-event whether a system notification is desired.
        payload = event.payload.model_dump()
        if payload.get("type") == "onboarding":
            return
        # Fan out to web push subscriptions in parallel. Fire-and-forget so
        # publishers never wait on the push service; held in _push_tasks so
        # the task survives until completion.
        _hold(asyncio.create_task(_safe_send_push(event.user_id, event.payload)))
        if payload.get("type") == "copilot_completion":
            # A stopped turn ends the lock screen's activity too. The end time
            # is read now, before the task waits on anything.
            _hold(
                asyncio.create_task(
                    finish_live_activities(
                        event.user_id,
                        payload["session_id"],
                        payload["status"],
                        bool(payload.get("cancelled")),
                        payload.get("turn_origin"),
                        ended_at=time.time(),
                    )
                )
            )
        # The phone push runs beside it, so neither Web Push's debounce nor
        # its failures hold it back. A turn the person stopped is not news.
        if payload.get("type") == "copilot_completion" and not payload.get("cancelled"):
            _hold(
                asyncio.create_task(
                    push_chat_finished(
                        event.user_id,
                        payload["session_id"],
                        payload["status"],
                        payload.get("turn_origin"),
                    )
                )
            )

    async def listen(self, user_id: str) -> AsyncGenerator[NotificationEvent, None]:
        """Stream notifications for a specific user."""
        async for event in self.listen_events(user_id):
            yield event
