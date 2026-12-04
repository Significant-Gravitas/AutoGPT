"""The task an answered approval's wake row names, while tasks are on.

The wake row only names the task; the record itself reaches the Expert in the
turn's ``<expert_task>`` block, which is built fresh each turn, so nothing in
a saved row goes stale.
"""

import logging
from collections.abc import Sequence

from backend.copilot.tasks.gating import tasks_enabled
from backend.copilot.tasks.words import trim_words
from backend.data.db_accessors import expert_tasks_db

logger = logging.getLogger(__name__)

_TITLE_MAX_CHARS = 80


async def wake_task_title(
    user_id: str, session_id: str, answered: Sequence[tuple[str, str]]
) -> str | None:
    """The title of the task the *answered* cards (review id, tool call id)
    belong to: the task one of them is linked to, else the chat's newest open
    task. None while tasks are off, when the chat has no task, or when the
    lookup fails: the wake then reads as it always has."""
    if not await tasks_enabled(user_id):
        return None
    try:
        title = await _title(user_id, session_id, answered)
    except Exception:
        logger.warning("Could not name the task an answer woke", exc_info=True)
        return None
    if not title:
        return None
    return trim_words(title, _TITLE_MAX_CHARS) or None


async def _title(
    user_id: str, session_id: str, answered: Sequence[tuple[str, str]]
) -> str | None:
    db = expert_tasks_db()
    for review_id, tool_call_id in answered:
        task = await db.find_task_by_link(
            user_id, "approval", review_id, tool_call_id
        )
        if task is not None and task.session_id == session_id:
            return task.title
    open_tasks = await db.list_chat_tasks(session_id, user_id, open_only=True)
    return open_tasks[-1].title if open_tasks else None
