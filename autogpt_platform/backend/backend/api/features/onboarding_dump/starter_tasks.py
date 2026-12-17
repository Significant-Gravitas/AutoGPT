"""A suggested task the person starts becomes a task, while tasks are on.

The one place onboarding meets tasks. As soon as ``update_suggested_tasks``
has stored a change, before it builds its answer, each row the change newly
moved to ``sent`` with a chat is recorded through ``start_starter_task``. So a
failure building the answer cannot lose a start the row already holds. The
owner is the Expert the chat itself is with (None for Otto), read here rather
than taken from the list, whose owners are a best guess when a read fails; a
chat that cannot be read, or is not the user's, records nothing. Undoing a
hide is not a start.

With tasks off only the switch is read. A failure is logged and swallowed, so
the list's answer is the same with tasks on, off, or broken.
"""

import logging

from backend.api.features.onboarding_dump.models import (
    SuggestedTask,
    SuggestedTasksUpdate,
)
from backend.copilot.db import get_chat_session_expert_ids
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

    *before* is the stored list the change was made to, *after* the list it
    stored. Never raises.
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
    experts = await get_chat_session_expert_ids(
        user_id, [session_id for session_id, _ in started]
    )
    for session_id, task in started:
        if session_id not in experts:
            logger.warning(f"Starter task skipped: chat {session_id[:8]} not found")
            continue
        await start_starter_task(
            user_id=user_id,
            session_id=session_id,
            title=task.title,
            prompt=task.prompt,
            expert_id=experts[session_id],
            source=SOURCE,
        )
