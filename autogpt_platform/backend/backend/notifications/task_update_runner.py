"""The scheduled pass for Otto's task email, the per-account work it fans out,
and the point where a task email has really been sent.

The same shape as the Alert flush (``briefing_runner``): the pass only finds
the accounts whose task email is due and publishes one unit of work each; the
work-queue consumer decides, for one account, whether to send and what. While
neither tasks flag may exist in PostHog, or there is no PostHog key, and the
flag is not forced on, the pass reads nothing at all. An account gets nothing
while tasks are off for it or while the person is writing in a chat, and its
email waits until its newest task state has been quiet for a while, up to a
longest wait; then every task state due goes in one email. Each state is told
about once: the record is taken, under a lock, before the email is queued, so
a lost publish can drop an email but nothing is ever sent twice.
"""

import asyncio
import logging
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from uuid import uuid4

from backend.copilot.tasks.gating import tasks_enabled, tasks_group, tasks_may_be_on
from backend.data.db_accessors import expert_tasks_db
from backend.data.expert_task_emails import TaskEmailWindow
from backend.data.notifications import (
    BaseNotificationData,
    PassWorkEvent,
    PassWorkKind,
    TaskUpdateData,
)
from backend.notifications.queue import queue_notification_async, queue_pass_work
from backend.notifications.task_updates import build_task_update, task_update_event
from backend.util import posthog_client
from backend.util.logging import TruncatedLogger
from backend.util.settings import Settings
from backend.util.task_email_analytics import track_expert_task_email_sent

logger = TruncatedLogger(logging.getLogger(__name__), prefix="[TaskUpdates]")
settings = Settings()

# How many accounts one read of the pass returns.
USER_PAGE_SIZE = 500
# The sent events' group read rides on the email consumer: past this, none.
_EVENTS_TIMEOUT_S = 1.0


async def send_due_task_updates() -> None:
    """Publish one piece of work per account whose task email is due."""
    if not tasks_may_be_on():
        return
    now = datetime.now(tz=timezone.utc)
    published = 0
    async for user_id in _due_user_ids(task_email_window(now)):
        published += 1
        await queue_pass_work(
            PassWorkKind.TASK_UPDATE.value,
            user_id,
            PassWorkEvent(
                kind=PassWorkKind.TASK_UPDATE, user_id=user_id, scheduled_for=now
            ).model_dump_json(),
        )
    if published:
        logger.info(f"Fanned out {published} task emails")


async def send_task_update(user_id: str, now: datetime) -> bool:
    """Queue one email for the account's task states due one, as of *now*.
    False when there is nothing to send, tasks are off for the account, or the
    person is here."""
    if not await tasks_enabled(user_id):
        return False
    config = settings.config
    db = expert_tasks_db()
    active_since = now - timedelta(seconds=config.task_email_active_secs)
    if await db.sent_chat_message_since(user_id, active_since):
        logger.debug(f"User {user_id} is chatting; their task email waits")
        return False
    window = task_email_window(now)
    due = await db.list_due_task_emails(user_id, window)
    if not due:
        return False
    # One id for the email's sent records and its links, so an open from it
    # is checked against the person it went to (``email_opened``).
    email_id = str(uuid4())
    told = await db.record_task_emails_sent(
        user_id, [t.sent() for t in due], window, email_id=email_id
    )
    if not told:
        return False
    data = build_task_update(
        told,
        base_url=_base_url(),
        max_tasks=config.task_email_max_tasks,
        email_id=email_id,
        queued_at=now,
    )
    result = await queue_notification_async(task_update_event(user_id, data))
    if not result.success:
        # Recorded already, so a retry finds nothing to send: this email is
        # lost rather than risk a second one. The tasks are on Home.
        raise RuntimeError(f"Could not queue the task email for user {user_id}")
    logger.info(f"Queued a task email for user {user_id} about {len(told)} tasks")
    return True


async def on_task_email_sent(user_id: str, data: BaseNotificationData) -> None:
    """Runs once the email sender has really sent a task email, with its
    payload: ``task_ids`` names every task it told the person about, ``told``
    the same tasks for analytics. Sends ``expert_task_email_sent`` once per
    task, keyed by the email's own id and dated when it was queued, so a
    redelivery, even on a later day, is the same event.
    Never raises: the email is out, and a failure here must not make the
    consumer send it again."""
    try:
        told = TaskUpdateData.model_validate(data.model_dump())
        logger.info(
            f"Sent a task email to user {user_id} about {len(told.task_ids)} tasks"
        )
        async with asyncio.timeout(_EVENTS_TIMEOUT_S):
            await _send_sent_events(user_id, told)
    except Exception:
        logger.exception("The task email sent hook failed")


async def _send_sent_events(user_id: str, email: TaskUpdateData) -> None:
    """Nothing is read with no PostHog key, and nothing is sent for an
    account in no tasks group or for an email queued before it had an id."""
    if not email.email_id or not email.told:
        return
    if posthog_client.get_posthog_client() is None:
        return
    group = await tasks_group(user_id)
    if group is None:
        return
    for position, task in enumerate(email.told):
        track_expert_task_email_sent(
            user_id=user_id,
            group=group,
            task_id=task.task_id,
            expert_id=task.expert_id,
            origin=task.origin,
            kind=task.kind,
            email_id=email.email_id,
            tasks_in_email=len(email.told),
            position=position,
            listed=position < len(email.tasks),
            sent_at=email.queued_at,
        )


def task_email_window(now: datetime) -> TaskEmailWindow:
    config = settings.config
    return TaskEmailWindow.at(
        now,
        quiet=timedelta(seconds=config.task_email_quiet_secs),
        max_wait=timedelta(seconds=config.task_email_max_wait_secs),
        lookback=timedelta(hours=config.task_email_lookback_hours),
    )


def _base_url() -> str:
    return settings.config.frontend_base_url or settings.config.platform_base_url


async def _due_user_ids(window: TaskEmailWindow) -> AsyncIterator[str]:
    """Every account whose task email is due, a page at a time."""
    cursor: str | None = None
    while True:
        page = await expert_tasks_db().list_task_email_users(
            window, after_user_id=cursor, limit=USER_PAGE_SIZE
        )
        for user_id in page:
            yield user_id
        if len(page) < USER_PAGE_SIZE:
            return
        cursor = page[-1]
