"""The scheduled pass for Otto's task email, and the per-account work it fans
out.

The same shape as the Alert flush (``briefing_runner``): the pass only finds
the accounts with a task state due an email and publishes one unit of work
each; the work-queue consumer decides, for one account, whether to send and
what. An account gets nothing while tasks are off for it or while the person
is writing in a chat, and a task is emailed only once it has been quiet for a
while. Every task state due at that moment goes in one email, and each is told
about once: the record is taken before the email is queued, so a lost publish
can drop an email but nothing is ever sent twice.
"""

import logging
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone

from backend.copilot.tasks.gating import tasks_enabled
from backend.data.db_accessors import expert_tasks_db
from backend.data.expert_task_emails import TaskEmailDue
from backend.data.notifications import PassWorkEvent, PassWorkKind
from backend.notifications.queue import queue_notification_async, queue_pass_work
from backend.notifications.task_updates import build_task_update, task_update_event
from backend.util.logging import TruncatedLogger
from backend.util.settings import Settings

logger = TruncatedLogger(logging.getLogger(__name__), prefix="[TaskUpdates]")
settings = Settings()

# How many accounts one read of the pass returns.
USER_PAGE_SIZE = 500


async def send_due_task_updates() -> None:
    """Publish one piece of work per account with a task state due an email."""
    now = datetime.now(tz=timezone.utc)
    published = 0
    async for user_id in _due_user_ids(now):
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
    due = await db.list_due_task_emails(user_id, **_window(now))
    recorded = await db.record_task_emails_sent(user_id, [t.sent() for t in due])
    told_ids = {sent.task_id for sent in recorded}
    told = [task for task in due if task.task_id in told_ids]
    if not told:
        return False
    data = build_task_update(
        told, base_url=_base_url(), max_tasks=config.task_email_max_tasks
    )
    result = await queue_notification_async(task_update_event(user_id, data))
    if not result.success:
        # Recorded already, so a retry finds nothing to send: this email is
        # lost rather than risk a second one. The tasks are on Home.
        raise RuntimeError(f"Could not queue the task email for user {user_id}")
    await on_task_email_queued(user_id, told)
    return True


async def on_task_email_queued(user_id: str, told: list[TaskEmailDue]) -> None:
    """Runs once per task email, right after it is queued, with the task states
    it tells the person about. Analytics for a sent task email belong here."""
    logger.info(f"Queued a task email for user {user_id} about {len(told)} tasks")


def _window(now: datetime) -> dict[str, datetime]:
    config = settings.config
    return {
        "changed_after": now - timedelta(hours=config.task_email_lookback_hours),
        "changed_before": now - timedelta(seconds=config.task_email_quiet_secs),
    }


def _base_url() -> str:
    return settings.config.frontend_base_url or settings.config.platform_base_url


async def _due_user_ids(now: datetime) -> AsyncIterator[str]:
    """Every account with a due task state, a page at a time."""
    cursor: str | None = None
    while True:
        page = await expert_tasks_db().list_task_email_users(
            **_window(now), after_user_id=cursor, limit=USER_PAGE_SIZE
        )
        for user_id in page:
            yield user_id
        if len(page) < USER_PAGE_SIZE:
            return
        cursor = page[-1]
