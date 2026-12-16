"""A task's short title, written when the task is created.

A task starts with a plain title (``words.fallback_title``: what was asked,
cut to 60 characters). Right after, it gets a short one, so In motion, the
chat's card and the sidebar never show a cut-off ask:

- a chat's first task that starts at the chat's first typed message takes
  the chat's own title, the one the sidebar shows, since that title is made
  from the same message: at creation when the chat has one, else the moment
  it lands (``chat_title_landed``, which ``service._update_title_async``
  calls after saving it). A first task that starts at a later message (the
  chat began with a plain question) names its own request, as below;
- the first work another chat gave this one (Otto's delegation or handoff)
  is created before the chat it runs in has a title, so it makes its own
  short title from the work and names that chat with it while the chat has
  none; when the chat's own title came first, the task takes that one. The
  task and the sidebar end on the same words;
- any other task (a later one in a chat, a file reply in a chat that had a
  task) gets a short title from the same cheap call the chat's title makes
  (``short_title``), in the background with its own limit
  (``task_title_timeout_s``), so its creation never waits on it. A chat with
  no title takes it too.

Every write is made only while the title is still the plain one, version
checked, so a title someone else wrote is never replaced. A task that got
neither is named by level 3 on its first keeping (``title_owed``).
Starter tasks keep the title the person picked, and "Getting started" stays
until the first to-do item replaces it. Nothing here runs with tasks off: a
task is only created with them on, and the chat's title reaches a task only
through ``chat_title_landed``, which asks first.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence

from openai.types.chat import ChatCompletion

from backend.copilot.config import ChatConfig
from backend.copilot.model import ChatMessage, update_session_title
from backend.copilot.service import (
    _generate_session_title,
    _record_title_generation_cost,
)
from backend.copilot.tasks.gating import tasks_enabled, tasks_may_be_on
from backend.copilot.tasks.opening import first_typed_row
from backend.copilot.tasks.plain_titles import (
    chat_title_for_task,
    given_at_first_row,
    may_be_plain,
    plain_title,
    starts_at_opening,
)
from backend.copilot.tasks.words import TITLE_MAX_CHARS, card_line
from backend.data.db_accessors import chat_db, expert_tasks_db
from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskChanges,
    ExpertTaskDraft,
)
from backend.util.background import spawn_background_task

logger = logging.getLogger(__name__)
config = ChatConfig()

# A short title longer than this is the model talking, not a title.
SHORT_TITLE_MAX_WORDS = 8
# Tasks whose short title is being written in this process. Level 3 leaves
# their title alone, so one task never costs two title calls.
_writing: set[str] = set()


async def create_titled(
    draft: ExpertTaskDraft,
    *,
    ask: str,
    create: Callable[[ExpertTaskDraft], Awaitable[ExpertTask]],
) -> ExpertTask:
    """*draft*'s task, saved by *create*, with the short title it is owed:
    the chat's title when it is the chat's first task, starts at the chat's
    first typed message and the chat has a title; else a short title from
    *ask* (what its plain title was cut from), written in the background,
    which also names the chat it runs in when it is the first work another
    chat gave this one. A starter task and "Getting started" are created
    with their own title. A task another writer created first comes back as
    it is."""
    if not may_be_plain(draft):
        return await create(draft)
    earlier = await expert_tasks_db().list_chat_tasks(draft.session_id, draft.user_id)
    given = given_at_first_row(draft)
    opening = not earlier and (
        given
        or starts_at_opening(
            draft, await first_typed_row(draft.session_id, draft.user_id)
        )
    )
    chat_title = await _chat_title(draft.session_id) if opening else None
    if chat_title is not None:
        draft = draft.model_copy(update={"title": chat_title})
    task = await create(draft)
    if any(t.id == task.id for t in earlier) or task.title != draft.title:
        return task
    if chat_title is not None:
        return task
    if given or not opening:
        if ask.strip():
            _title_soon(task, ask, names_chat=given)
        return task
    if landed := await _chat_title(draft.session_id):
        # The chat's title landed between the read and the create.
        return await _retitle(task, draft.title, landed) or task
    return task


async def chat_title_landed(session_id: str, user_id: str, title: str) -> None:
    """The chat's title was just saved: its first task takes it while that
    task is open and still on its plain title. Only with tasks on for the
    user. Never raises."""
    limit = config.task_title_timeout_s
    try:
        if not tasks_may_be_on() or not await tasks_enabled(user_id):
            return
        async with asyncio.timeout(limit):
            await _take_chat_title(session_id, user_id, title)
    except TimeoutError:
        logger.warning(
            f"A task did not take the chat's title within {limit}s "
            f"(chat {session_id[:8]})"
        )
    except Exception:
        logger.warning(
            f"A task could not take the chat's title (chat {session_id[:8]})",
            exc_info=True,
        )


async def short_title(text: str, user_id: str, session_id: str) -> str | None:
    """A short title for *text* from the chat title's own model call, its
    cost recorded as that call's is; None when the call fails or its answer
    is not a title a card may show."""
    _, response = await _generate_session_title(text, user_id, session_id)
    if response is None:
        return None
    try:
        await _record_title_generation_cost(
            response=response, user_id=user_id, session_id=session_id
        )
    except Exception:
        logger.warning("Could not record a task title's cost", exc_info=True)
    return _short(_said(response))


def short_title_pending(task_id: str) -> bool:
    """Whether *task_id*'s short title is being written in this process."""
    return task_id in _writing


async def title_owed(
    task: ExpertTask, *, chat_title: str | None, rows: Sequence[ChatMessage]
) -> bool:
    """Whether level 3 should name *task* this run, given the chat's title
    and the rows the run read: its first keeping, with its title still the
    plain one it was created with. Not when the chat's title is already its
    title, nor while its short title is on its way."""
    if task.last_turn_at is not None or short_title_pending(task.id):
        return False
    if task.title == chat_title_for_task(chat_title):
        return False
    return await plain_title(task, rows)


async def _take_chat_title(session_id: str, user_id: str, title: str) -> None:
    named = chat_title_for_task(title)
    if named is None:
        return
    tasks = await expert_tasks_db().list_chat_tasks(session_id, user_id)
    if not tasks or not tasks[0].is_open:
        return
    first = tasks[0]
    # The chat's title is made from its first typed message: only a task
    # that starts there takes it, saved or not when the task started.
    opening = await first_typed_row(session_id, user_id)
    if not starts_at_opening(first, opening):
        return
    if not await plain_title(first, [opening] if opening else []):
        return
    await _retitle(first, first.title, named)


def _title_soon(task: ExpertTask, ask: str, *, names_chat: bool) -> None:
    """Write *task*'s short title off the caller's path; with *names_chat*,
    the chat it runs in ends on the same title."""
    _writing.add(task.id)
    write = _write_short_title(task, ask, names_chat=names_chat)
    try:
        spawn_background_task(write, name=f"task-title-{task.id[:8]}")
    except Exception:
        write.close()
        _writing.discard(task.id)
        logger.warning("Could not start a task's short title", exc_info=True)


async def _write_short_title(task: ExpertTask, ask: str, *, names_chat: bool) -> None:
    """The short title, written while the title is still the plain one;
    with its own limit, never raising. A chat with no title takes it too;
    with *names_chat*, a chat that has one gives the task its title."""
    limit = config.task_title_timeout_s
    try:
        async with asyncio.timeout(limit):
            title = await short_title(ask, task.user_id, task.session_id)
        # The writes get a limit of their own, so a call that answers near
        # its limit never leaves the chat named and the task not.
        async with asyncio.timeout(limit):
            if names_chat:
                await _name_with_chat(task, title)
            elif (
                title is not None
                and await _retitle(task, task.title, title) is not None
            ):
                await update_session_title(
                    task.session_id, task.user_id, title, only_if_empty=True
                )
    except TimeoutError:
        logger.info(
            f"Task {task.id[:8]}: short title gave up after {limit}s; "
            "it keeps its plain title"
        )
    except Exception:
        logger.warning(f"Task {task.id[:8]}: short title failed", exc_info=True)
    finally:
        _writing.discard(task.id)


async def _name_with_chat(task: ExpertTask, title: str | None) -> None:
    """*task* (the first work another chat gave this one) and the chat it
    runs in, named the same: *title* becomes the chat's while the chat has
    none, else the task takes the chat's own. The chat's title is written
    once (``only_if_empty``), so whichever of the two writers comes first
    names both. A chat title no card may show leaves the task *title*."""
    claimed = title is not None and await update_session_title(
        task.session_id, task.user_id, title, only_if_empty=True
    )
    if not claimed:
        title = await _chat_title(task.session_id) or title
    if title is not None:
        await _retitle(task, task.title, title)


async def _retitle(task: ExpertTask, plain: str, title: str) -> ExpertTask | None:
    """*task* titled *title* while its title is still *plain*; on a lost
    write it is read again and tried once more. None when nothing was
    written."""
    db = expert_tasks_db()
    for _ in range(2):
        if task.title != plain or title == plain:
            return None
        written = await db.update_expert_task(
            task.id,
            task.user_id,
            expected_version=task.version,
            changes=ExpertTaskChanges(title=title),
            events=[],
        )
        if written is not None:
            return written
        fresher = await db.get_expert_task(task.id, task.user_id)
        if fresher is None:
            return None
        task = fresher
    return None


async def _chat_title(session_id: str) -> str | None:
    info = await chat_db().get_chat_session_metadata(session_id)
    return chat_title_for_task(info.title if info else None)


def _said(response: ChatCompletion) -> str:
    message = response.choices[0].message if response.choices else None
    return (message.content or "") if message is not None else ""


def _short(text: str) -> str | None:
    """*text* as a short title: no quotes or final full stop, at most
    ``SHORT_TITLE_MAX_WORDS`` words, and one a card may show."""
    words = text.strip().strip("\"'").strip().rstrip(".").split()
    if not words or len(words) > SHORT_TITLE_MAX_WORDS:
        return None
    return card_line(" ".join(words), TITLE_MAX_CHARS)
