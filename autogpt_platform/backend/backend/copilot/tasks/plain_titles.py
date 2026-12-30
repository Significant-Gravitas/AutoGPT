"""Whether a task's title is still the plain one it was created with.

A task starts titled with what was asked, cut to a title
(``words.fallback_title``), or "New task" with nothing asked. Its short title
(``titles.py``) and level 3's safety net replace only that plain title, so
these checks say which titles are still plain: never a starter task's, which
the person picked, nor "Getting started", which the first to-do item renames.
"""

from collections.abc import Iterable, Sequence

from prisma.enums import ExpertTaskOrigin

from backend.copilot.model import ChatMessage
from backend.copilot.tasks.opening import first_typed_row, work_text
from backend.copilot.tasks.signals import ask_text, handoff_ref, is_typed_by_customer
from backend.copilot.tasks.words import (
    GETTING_STARTED,
    TITLE_MAX_CHARS,
    UNTITLED,
    card_line,
    fallback_title,
)
from backend.data.db_accessors import chat_db
from backend.data.expert_task_models import ExpertTask, ExpertTaskDraft


def chat_title_for_task(title: str | None) -> str | None:
    """A chat's title as a task's: without a final full stop, and only when
    a card may show it."""
    if not title:
        return None
    return card_line(title.strip().rstrip(".").rstrip(), TITLE_MAX_CHARS)


async def plain_title(task: ExpertTask, rows: Sequence[ChatMessage] = ()) -> bool:
    """Whether *task*'s title is still the plain one it was created with,
    read against the row that started it (from *rows*, else read), else the
    rows the customer typed in *rows*."""
    if not may_be_plain(task):
        return False
    if task.title == UNTITLED:
        return True
    start = await _start_row(task, rows)
    seen = [start] if start else [row for row in rows if is_typed_by_customer(row)]
    return is_fallback_title(task, asks_of(seen))


def starts_at_opening(
    task: ExpertTask | ExpertTaskDraft, opening: ChatMessage | None
) -> bool:
    """Whether *task* starts at the chat's first typed message (*opening*,
    ``first_typed_row``), the one the chat's title is made from: the first
    work another chat gave this one; a task whose start row is *opening*;
    or, with no start saved yet (the turn's own message during the reply),
    one whose plain title was cut from *opening*. A chat with no typed row
    among its first few counts its tasks as starting there."""
    if given_at_first_row(task) or opening is None:
        return True
    if task.start_sequence is not None:
        return task.start_sequence == opening.sequence
    return is_fallback_title(task, asks_of([opening]))


def is_fallback_title(task: ExpertTask | ExpertTaskDraft, asks: Iterable[str]) -> bool:
    """Whether *task*'s title is "New task", or one of *asks* cut to a
    title. A starter task's picked title and "Getting started" never are."""
    if not may_be_plain(task):
        return False
    if task.title == UNTITLED:
        return True
    return any(task.title == fallback_title([], ask) for ask in asks if ask.strip())


def asks_of(rows: Iterable[ChatMessage | None]) -> list[str]:
    """What each row the customer typed asked, as a task's plain title is
    cut from it: its words, and the work another chat sent without the notes
    in front of it."""
    return [
        ask
        for row in rows
        if row is not None and is_typed_by_customer(row)
        for ask in (ask_text(row), work_text(row))
    ]


async def _start_row(
    task: ExpertTask, rows: Sequence[ChatMessage]
) -> ChatMessage | None:
    """The row *task* started from: among *rows*, else read by its place.
    Work another chat gave a chat started at its first typed row. None when
    the task has no start of its own yet."""
    at = task.start_sequence
    if at is None:
        if given_at_first_row(task):
            return await first_typed_row(task.session_id, task.user_id)
        return None
    found = next((row for row in rows if row.sequence == at), None)
    if found is not None:
        return found
    page = await chat_db().get_chat_messages_paginated(
        task.session_id,
        limit=1,
        user_id=task.user_id,
        after_sequence=at,
        before_sequence=at + 1,
    )
    return next(iter(page.messages), None) if page else None


def given_at_first_row(task: ExpertTask | ExpertTaskDraft) -> bool:
    """Whether *task* is the first work another chat gave this one, which
    starts at this chat's first typed row."""
    return (
        task.origin == ExpertTaskOrigin.HANDOFF
        and task.from_session_id is not None
        and task.origin_ref == handoff_ref(task.from_session_id)
    )


def may_be_plain(task: ExpertTask | ExpertTaskDraft) -> bool:
    """Whether *task*'s title may be a plain one at all: never a starter
    task's, which the person picked, nor "Getting started"."""
    return task.origin != ExpertTaskOrigin.STARTER and task.title != GETTING_STARTED
