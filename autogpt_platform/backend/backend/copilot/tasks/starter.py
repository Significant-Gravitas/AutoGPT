"""The fifth signal: a person starts a task on purpose.

Two entry points, for the API and onboarding to call:

- ``start_starter_task``: a starter task picked on Home or in onboarding,
  sent to its chat as a message.
- ``track_chat``: "track this chat" on a chat that is not a task yet.

Both answer None, reading and writing nothing, while tasks are off.
"""

import logging

from prisma.enums import ExpertTaskOrigin

from backend.copilot.tasks.gating import tasks_enabled
from backend.copilot.tasks.opening import first_typed_row
from backend.copilot.tasks.signals import ask_text, is_typed_by_customer
from backend.copilot.tasks.whose import keeps_tasks
from backend.copilot.tasks.words import TITLE_MAX_CHARS, fallback_title, trim_words
from backend.data.db_accessors import chat_db, expert_tasks_db
from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskChanges,
    ExpertTaskDraft,
)
from backend.util.exceptions import NotAuthorizedError

logger = logging.getLogger(__name__)

STARTER_REF = "starter"
TRACKED_REF_PREFIX = "tracked:"
# Enough of a chat's end to find what the customer last asked.
_TRACKED_TAIL_ROWS = 50


async def start_starter_task(
    *,
    user_id: str,
    session_id: str,
    title: str,
    prompt: str,
    expert_id: str | None,
    source: str,
) -> ExpertTask | None:
    """Record the starter task a person started in *session_id*.

    Contract:
    - Call it once the chat exists (in onboarding, when
      ``suggested_tasks.update_suggested_tasks`` sees a row newly become
      ``sent`` with a ``session_id``). It records the task; it sends nothing
      and starts no turn.
    - The task's start is the chat's first typed message. Called before that
      message is saved (onboarding marks the row sent as soon as the chat
      exists), ``start_message_id`` and ``start_sequence`` are None until the
      keeper's first run after the chat's first turn fills them in
      (``start.with_start_message``).
    - One per chat: keyed ``(session_id, "starter")``, so calling it again
      returns the task the first call started.
    - *title* names the task (the prompt, trimmed, when it is blank);
      *expert_id* is the Expert doing it, None for Otto; *source* says where
      it was started (``"onboarding"``, ``"home"``) and is only logged.
    - Returns None, reading and writing nothing, while tasks are off for the
      user; None too when the chat or the Expert is not the user's.
    """
    if not await tasks_enabled(user_id):
        return None
    draft = await _starter_draft(user_id, session_id, title, prompt, expert_id)
    try:
        task = await expert_tasks_db().create_expert_task(draft)
    except NotAuthorizedError:
        logger.warning(f"Starter task refused: chat {session_id[:8]} is not theirs")
        return None
    logger.info(f"Starter task {task.id[:8]} started from {source}")
    return task


async def track_chat(
    *,
    user_id: str,
    session_id: str,
    turn_id: str | None = None,
    from_session_id: str | None = None,
) -> ExpertTask | None:
    """Make *session_id* a task because the person asked to track it.

    The chat's open task when it has one; otherwise a new task named after
    what the customer last asked, kept from the chat's current end on. Asking
    twice before anything new is said starts one task; asking again after
    tracking stopped starts a new one. *from_session_id* is the chat that
    handed the work out (the caller checks it is the user's), where the
    task shows as a pointer; an open task handed out from no chat takes it.
    None while tasks are off, or when the chat is not the user's or is a
    team's chat.
    """
    if not await tasks_enabled(user_id):
        return None
    db = expert_tasks_db()
    tasks = await db.list_chat_tasks(session_id, user_id)
    open_tasks = [task for task in tasks if task.is_open]
    if open_tasks:
        return await _shown_from(open_tasks[-1], from_session_id)
    page = await chat_db().get_chat_messages_paginated(
        session_id, limit=_TRACKED_TAIL_ROWS, user_id=user_id
    )
    # A team's chat keeps no task of the person's (``whose.py``).
    if page is None or not keeps_tasks(page.session, user_id):
        return None
    rows = page.messages
    last = max((row.sequence or 0 for row in rows), default=0)
    start = next((row for row in reversed(rows) if is_typed_by_customer(row)), None)
    draft = ExpertTaskDraft(
        user_id=user_id,
        session_id=session_id,
        origin=ExpertTaskOrigin.TRACKED,
        origin_ref=_tracked_ref(last, tasks),
        title=fallback_title(
            [], ask_text(start) if start else page.session.title or ""
        ),
        expert_id=page.session.expert_id,
        from_session_id=from_session_id,
        start_message_id=start.id if start else None,
        start_sequence=start.sequence if start else None,
        last_sequence=last,
        turn_id=turn_id,
    )
    return await db.create_expert_task(draft)


def _tracked_ref(last: int, tasks: list[ExpertTask]) -> str:
    """One key per tracking: the chat's end, and how many tasks it has had
    when that key was taken by a task since closed. A double click reads the
    same tasks, so it gets the same key and one task."""
    ref = f"{TRACKED_REF_PREFIX}{last}"
    if all(task.origin_ref != ref for task in tasks):
        return ref
    return f"{ref}:{len(tasks)}"


async def _shown_from(task: ExpertTask, from_session_id: str | None) -> ExpertTask:
    """The chat's open task, shown as handed out from *from_session_id* when
    it was handed out from no chat (tracked in its own chat, or started
    there): one version-checked write; a lost write keeps the task as read."""
    if from_session_id is None or task.from_session_id is not None:
        return task
    written = await expert_tasks_db().update_expert_task(
        task.id,
        task.user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(from_session_id=from_session_id),
        events=[],
    )
    return written or task


async def _starter_draft(
    user_id: str, session_id: str, title: str, prompt: str, expert_id: str | None
) -> ExpertTaskDraft:
    """The starter task, started from the chat's first message."""
    first = await first_typed_row(session_id, user_id)
    return ExpertTaskDraft(
        user_id=user_id,
        session_id=session_id,
        origin=ExpertTaskOrigin.STARTER,
        origin_ref=STARTER_REF,
        title=trim_words(title, TITLE_MAX_CHARS) or fallback_title([], prompt),
        expert_id=expert_id,
        start_message_id=first.id if first else None,
        start_sequence=first.sequence if first else None,
    )
