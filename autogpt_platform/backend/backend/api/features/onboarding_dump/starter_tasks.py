"""A suggested task the person starts becomes a task, while tasks are on.

The one place onboarding meets tasks. Once ``update_suggested_tasks`` has
stored a change, each row it newly moved to ``sent`` with a chat is recorded
through ``start_starter_task``, owned by the Expert the list names for that
row (the one its chat is with; None for Otto). Undoing a hide is not a start.

With tasks off only the switch is read. A failure is logged and swallowed, so
the list's answer is the same with tasks on, off, or broken.
"""

import logging

from backend.api.features.onboarding_dump.models import (
    SuggestedTask,
    SuggestedTasksUpdate,
)
from backend.copilot.tasks.gating import run_task_hook
from backend.copilot.tasks.starter import start_starter_task

logger = logging.getLogger(__name__)

SOURCE = "onboarding"


async def start_newly_sent(
    user_id: str,
    update: SuggestedTasksUpdate,
    before: list[SuggestedTask],
    after: list[SuggestedTask],
) -> None:
    """Record a starter task for each row *update* newly sent with a chat.

    *before* is the stored list the change was made to, *after* the list the
    change answers with, expert ids filled in. Never raises.
    """
    try:
        started = newly_sent(update, before, after)
        if started:
            await run_task_hook(
                user_id, lambda: _record(user_id, started), default=None
            )
    except Exception:
        logger.exception("Suggested tasks: could not record a started task")


def newly_sent(
    update: SuggestedTasksUpdate,
    before: list[SuggestedTask],
    after: list[SuggestedTask],
) -> list[tuple[str, SuggestedTask]]:
    """``(chat, row)`` for each row *update* moved to ``sent`` with a chat."""
    if update.state != "sent":
        return []
    was_sent = {task.id for task in before if task.state == "sent"}
    return [
        (task.session_id, task)
        for task in after
        if task.session_id and task.state == "sent" and task.id not in was_sent
    ]


async def _record(user_id: str, started: list[tuple[str, SuggestedTask]]) -> None:
    for session_id, task in started:
        await start_starter_task(
            user_id=user_id,
            session_id=session_id,
            title=task.title,
            prompt=task.prompt,
            expert_id=task.expert_id,
            source=SOURCE,
        )
