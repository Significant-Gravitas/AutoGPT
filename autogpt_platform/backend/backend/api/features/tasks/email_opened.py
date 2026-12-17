"""The app opened from a link in Otto's task email (SECRT-3924).

The email's links carry ``from=task_email``, the email's id, which link it
was and the task (``card_link``); the app posts them here once and drops
them. This sends ``expert_task_email_opened``: with the task's properties for
a task's link, or ``opened: "home"`` for the button to Home. The same email
and task again is the same event (dedup key), so opening a link twice on the
same day counts once; PostHog keeps an open on a later day as a new one.

Only an email that really went to the caller counts: its id must be on one
of their ``email_sent`` records, and on the named task's when a task is
named, so a forwarded email or a made-up id sends nothing. Nothing is read
with no PostHog key, and nothing is read for an account in no tasks group
(``analytics_group``). Never raises and never fails the request: the route
answers 204 whatever happens here; the email's reads are cut off after a
second.
"""

import asyncio
import logging

from backend.copilot.tasks.gating import TasksGroup
from backend.data import expert_tasks
from backend.data.expert_task_models import ExpertTask
from backend.util.task_analytics import analytics_group
from backend.util.task_email_analytics import track_expert_task_email_opened

from .request_models import TaskEmailOpened

logger = logging.getLogger(__name__)

_EMAIL_READ_TIMEOUT_S = 1.0


async def record_email_opened(user_id: str, opened: TaskEmailOpened) -> None:
    """Send the event for *opened*, if analytics is on for the account."""
    try:
        group = await analytics_group(user_id)
        if group is None:
            return
        async with asyncio.timeout(_EMAIL_READ_TIMEOUT_S):
            await _send(user_id, group, opened)
    except Exception:
        logger.warning("The task email opened event was not sent", exc_info=True)


async def _send(user_id: str, group: TasksGroup, opened: TaskEmailOpened) -> None:
    email_id = str(opened.email_id)
    if not await expert_tasks.task_email_was_sent(user_id, email_id, opened.task_id):
        return
    task: ExpertTask | None = None
    if opened.task_id:
        task = await expert_tasks.get_expert_task(opened.task_id, user_id)
        if task is None:
            return
    track_expert_task_email_opened(
        user_id=user_id,
        group=group,
        task=task,
        email_id=email_id,
        link=opened.link,
    )
