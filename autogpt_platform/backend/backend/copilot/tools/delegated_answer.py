"""The answer to a task given to another expert, as its thread was saved.

The user writes in that thread too. So what is handed to the delegating model comes
from the rows ``delegated_turn`` tells are the task's, also after a wait: what a turn
streams can be the reply to the user.
"""

import logging
import re
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from pydantic import BaseModel

from backend.copilot.gate.held import (
    answered_review_id,
    is_result_row,
    late_output,
)
from backend.copilot.hidden_rows import visible_to_model
from backend.copilot.model import (
    ChatMessage,
    ChatSession,
    get_saved_chat_session,
)
from backend.copilot.sdk.session_waiter import SessionOutcome, SessionResult
from backend.copilot.sdk.stream_accumulator import ToolCallEntry
from backend.copilot.turn_ending import has_no_answer, how_it_ended, last_said
from backend.data.db_accessors import chat_db
from backend.util import json

from .delegated_turn import (
    DelegatedTurn,
    delegated_turn,
    task_message,
    task_name,
)
from .models import ResponseType, WorkspaceFileInfoData
from .run_sub_session import list_sub_workspace_files

logger = logging.getLogger(__name__)

# How the output of a tool or a block names a file it saved: in a field (the browser's
# is ``screenshot_file_id``), or as a ``workspace://`` link. Not ``replaced_file_id``.
_SAVED_FILE = re.compile(r"(?:\b(?:screenshot_)?file_id\W{1,8}|workspace://)([\w-]+)")


class SavedAnswer(BaseModel):
    """What a task came to."""

    outcome: SessionOutcome
    result: SessionResult
    # The thread as the task left it, when a Stop ended the task.
    stopped: ChatSession | None = None
    # The message that gave the task, and the first one after its part, as far as the
    # saved thread has them.
    task: ChatMessage | None = None
    went_on: ChatMessage | None = None
    # Whether the saved thread itself says how the task ended: its last words alone
    # can be what an older version left of a turn that broke off.
    is_told: bool = False


async def answer_after_waiting(
    outcome: SessionOutcome,
    result: SessionResult,
    inner_session_id: str,
    delegator_id: str,
    actor: str,
    *,
    task_id: str | None = None,
    wait_for_save: bool = True,
) -> SavedAnswer:
    """What a wait that ended with *outcome* came to. *task_id* is the task it was
    for: another can be given in the thread before the rows are read."""
    if outcome not in ("completed", "failed"):
        return SavedAnswer(outcome=outcome, result=result)
    answer = await saved_answer(
        inner_session_id, delegator_id, actor, task_id, wait_for_save=wait_for_save
    )
    if outcome == "completed":
        return answer
    return _failed(answer)


async def answer_of_a_poll(
    outcome: SessionOutcome,
    result: SessionResult,
    inner_session_id: str,
    delegator_id: str,
    actor: str,
    *,
    task_id: str | None,
    wait_for_save: bool,
) -> SavedAnswer:
    """``answer_after_waiting`` for a poll, which waits for whatever turn runs or waits
    in the thread. That it failed, or never started, is told of the task *task_id*
    only when nothing shows the turn to be a later one."""
    if task_id is None or outcome not in ("failed", "refused"):
        return await answer_after_waiting(
            outcome,
            result,
            inner_session_id,
            delegator_id,
            actor,
            task_id=task_id,
            wait_for_save=wait_for_save,
        )
    answer = await saved_answer(
        inner_session_id, delegator_id, actor, task_id, wait_for_save=wait_for_save
    )
    # A later turn can end before it saved the message it began with.
    if answer.task is None or answer.went_on is not None or answer.is_told:
        return answer
    if outcome == "failed":
        return _failed(answer)
    if answer.outcome == "refused":
        return SavedAnswer(outcome=outcome, result=result)
    # The turn that never started wrote nothing, so these words are from before it.
    return answer


async def saved_answer(
    inner_session_id: str,
    delegator_id: str,
    actor: str,
    task_id: str | None = None,
    *,
    wait_for_save: bool = True,
) -> SavedAnswer:
    """The answer of a turn that was reported as finished. Its rows were saved
    before that; when they weren't, there is no answer, never the streamed one."""
    try:
        thread = await get_saved_chat_session(
            inner_session_id, wait_for_save=wait_for_save
        )
    except Exception:
        logger.warning("Could not read a finished task's thread", exc_info=True)
        thread = None
    if thread is None:
        return _refused(_unread(actor, task_id))
    return answer_in(thread, delegator_id, actor, task_id)


def answer_in(
    thread: ChatSession, delegator_id: str, actor: str, task_id: str | None = None
) -> SavedAnswer:
    """What the task came to by *thread*: all it wrote, as long as its last words are
    there. The one rule for every way to ask."""
    asked = delegated_turn(thread, delegator_id, task_id)
    return _came_to(thread, delegator_id, actor, task_id).model_copy(
        update={
            "task": task_message(thread, delegator_id, task_id),
            "went_on": asked.went_on if asked is not None else None,
        }
    )


def _came_to(
    thread: ChatSession, delegator_id: str, actor: str, task_id: str | None
) -> SavedAnswer:
    if refusal := refusal_in(thread, delegator_id, actor, task_id):
        return _refused(refusal)
    rows = _rows_of_the_task(thread, delegator_id, task_id)
    if not rows:
        return _refused(_unread(actor, task_id))
    ending = how_it_ended(rows)
    if has_no_answer(ending):
        part = thread.model_copy(update={"messages": rows})
        return SavedAnswer(
            outcome="failed",
            result=SessionResult(),
            stopped=part if ending == "stopped" else None,
            is_told=True,
        )
    if ending == "refused":
        return _refused(last_said(rows).content or "", is_told=True)
    ends_with = _last_words(rows, actor)
    if ends_with is None:
        return _refused(_unread(actor, task_id or task_name(rows[0])))
    seen = visible_to_model(rows)
    texts = [row.content for row in seen if row.role == "assistant" and row.content]
    result = SessionResult(
        response_text="\n\n".join([*texts, *ends_with]),
        tool_calls=tool_call_entries(
            [call for row in seen for call in row.tool_calls or []], _outputs(seen)
        ),
    )
    return SavedAnswer(outcome="completed", result=result, is_told=ending == "well")


def refusal_in(
    thread: ChatSession, delegator_id: str, actor: str, task_id: str | None = None
) -> str | None:
    """Why *thread* has no answer to the task to give, if its part there is over."""
    asked = delegated_turn(thread, delegator_id, task_id)
    if asked is None:
        return None
    if not asked.messages and not _starts_midway(thread):
        # All of the thread is loaded, so the task's own message wasn't saved.
        return _unread(actor, task_id)
    return no_answer(asked, actor)


def has_last_words(
    thread: ChatSession, delegator_id: str, actor: str, task_id: str | None = None
) -> bool:
    """Whether the task in *thread* got to an end: its last words, or a card or a
    question it ended on."""
    rows = _rows_of_the_task(thread, delegator_id, task_id)
    return bool(rows) and _last_words(rows, actor) is not None


def has_spoken(
    thread: ChatSession,
    delegator_id: str,
    task_id: str | None = None,
    *,
    running_since: datetime | None = None,
) -> bool:
    """Whether the task said its last words. A card or a question is not one of them
    here: the task goes on when it is answered. Nor is what was saved since
    *running_since*, when the turn that still runs began: that turn is the task's, and
    a stopped one saves what it had written before the note that it was stopped."""
    rows = _rows_of_the_task(thread, delegator_id, task_id)
    if not rows:
        return False
    last = last_said(rows)
    if last.role != "assistant" or last.tool_calls:
        return False
    if running_since is None:
        return True
    return last.created_at is not None and last.created_at < running_since


async def copy_that_tells(
    thread: ChatSession,
    inner_session_id: str,
    delegator_id: str,
    task_id: str | None,
    *,
    busy: bool,
    waits: bool = True,
) -> ChatSession:
    """*thread*, or its saved copy when this one can't tell how the task stands: it
    isn't in it yet, or has said its last words there while a turn runs or waits. The
    first message of a turn that goes on with it is saved before that turn starts. A
    save that is under way is waited for only if the caller *waits*."""
    if task_message(thread, delegator_id, task_id) is not None and not (
        busy and has_spoken(thread, delegator_id, task_id)
    ):
        return thread
    try:
        saved = await get_saved_chat_session(inner_session_id, wait_for_save=waits)
        return saved or thread
    except Exception:
        logger.warning("Could not read how a task stands", exc_info=True)
        return thread


async def awaited_task(
    thread: ChatSession, inner_session_id: str, delegator_id: str
) -> str | None:
    """The name of the task a wait is for that names none, in a thread whose turn runs
    or waits in the queue. None when the last task is over, so what is waited for is
    newer."""
    thread = await copy_that_tells(
        thread, inner_session_id, delegator_id, None, busy=True
    )
    if has_spoken(thread, delegator_id):
        return None
    return task_name(task_message(thread, delegator_id))


def no_answer(asked: DelegatedTurn, actor: str) -> str | None:
    """Why there is no answer to the task to give, if there is none."""
    if not asked.messages:
        return (
            f"{actor}'s thread has gone on for so long that this task can't be read "
            "from here any more. It isn't lost: it may still be running, or be "
            "finished. Give the user the link to the thread, where they can see it."
        )
    if asked.ended:
        # A task cancelled or refused in the queue ends on the note saying so.
        if how_it_ended(asked.messages) != "refused":
            return None
        return last_said(asked.messages).content
    if task_name(asked.went_on):
        return (
            f"The next task was given in {actor}'s thread before this one had an "
            "answer: it waited for something there, or broke off. Point the user to "
            "the thread, or ask for what you still need."
        )
    return (
        f"The user went on in {actor}'s thread before this task had an answer "
        "there, and what follows can't be told apart from their own chat. Point "
        "them to the thread, or ask for what you still need."
    )


async def files_of_the_task(
    user_id: str,
    inner_session_id: str,
    task: ChatMessage | None,
    went_on: ChatMessage | None,
    calls: list[ToolCallEntry],
) -> list[WorkspaceFileInfoData] | None:
    """The files the task's *calls* wrote, as they are now: in the thread since the
    message *task*, until it *went_on* without the task, if it did. None when
    the times aren't known, and no files when they can't be looked up.

    The outputs of the calls name them. The time alone doesn't tell: the user can go on
    after the rows were read and before the files are."""
    written = {file_id for call in calls for file_id in _file_ids(call.output)}
    try:
        since = await _sent_at(inner_session_id, task)
        until = await _sent_at(inner_session_id, went_on)
        if since is None or (until is None and went_on is not None):
            return None
        files = await list_sub_workspace_files(
            user_id,
            inner_session_id,
            written_from=since,
            written_until=until,
            among=written,
        )
    except Exception:
        # Not None: files would be named from what the calls once gave back.
        logger.warning("Could not look a task's files up", exc_info=True)
        return []
    # ``list_sub_workspace_files`` gives None when its look-up fails: no files are named
    # then. Exact ids only, as the database service may not honour the ones asked for.
    return [file for file in files or [] if file.file_id in written]


def tool_call_entries(
    raw_calls: list[dict[str, Any]],
    outputs: Mapping[str | None, str | None] | None = None,
) -> list[ToolCallEntry]:
    """Persisted tool calls are OpenAI-shape dicts; translate to
    ``ToolCallEntry`` so the downstream ``response_from_outcome`` can
    ``.model_dump()`` them uniformly with the live-drain path. *outputs* are those
    of the tool rows, by call id: a file is named by the output of its write."""
    outputs = outputs or {}
    entries: list[ToolCallEntry] = []
    for tc in raw_calls:
        fn = tc.get("function") or {}
        entries.append(
            ToolCallEntry(
                tool_call_id=tc.get("id", ""),
                tool_name=fn.get("name") or tc.get("name") or "",
                input=fn.get("arguments") or tc.get("arguments") or tc.get("input"),
                output=tc.get("output") or outputs.get(tc.get("id")),
                success=tc.get("success"),
            )
        )
    return entries


def _file_ids(output: Any) -> set[str]:
    """The files *output* names. Read as text: tools wrap what a write gave back, at
    any depth, and a long output is saved as a preview that isn't JSON any more."""
    text = output if isinstance(output, str) else json.dumps(output)
    return set(_SAVED_FILE.findall(text))


def _failed(saved: SavedAnswer) -> SavedAnswer:
    """Without what was streamed: that can be of another turn."""
    return SavedAnswer(
        outcome="failed",
        result=SessionResult(),
        stopped=saved.stopped,
        task=saved.task,
        went_on=saved.went_on,
    )


def _refused(reason: str, *, is_told: bool = False) -> SavedAnswer:
    return SavedAnswer(
        outcome="refused", result=SessionResult(refusal=reason), is_told=is_told
    )


def _unread(actor: str, task_id: str | None = None) -> str:
    """It can have finished, or never have started: the rows that say so are missing."""
    named = f" (task_id: {task_id})" if task_id else ""
    return (
        f"{actor}'s answer couldn't be read from here. Ask for the result once more "
        f"with tool:get_sub_session_result{named}. If it still can't be read, give "
        "the user the link to the thread, where they can see it."
    )


def _outputs(rows: list[ChatMessage]) -> dict[str | None, str | None]:
    """What each call in *rows* gave back, by its id. A call held for approval has the
    card as its result; what it gave back once approved is in a user row, which names
    the card and not that id."""
    outputs: dict[str | None, str | None] = {}
    held: dict[str, list[str | None]] = {}
    for row in rows:
        if row.role == "tool":
            outputs[row.tool_call_id] = row.content
            result = json.loads(row.content or "", fallback=None)
            if isinstance(result, dict) and (card := result.get("review_id")):
                held.setdefault(str(card), []).append(row.tool_call_id)
        elif is_result_row(row):
            for call_id in held.pop(answered_review_id(row) or "", []):
                outputs[call_id] = late_output(row)
    return outputs


def _starts_midway(thread: ChatSession) -> bool:
    """Whether *thread* is so long that its first rows aren't loaded."""
    return bool(thread.messages and thread.messages[0].sequence)


def _rows_of_the_task(
    thread: ChatSession, delegator_id: str, task_id: str | None
) -> list[ChatMessage]:
    """From the message that gave the task to the end of its part. A later message of
    the delegator's, an answered card and background work that came back are user rows
    too, but the task goes on with them: what it wrote before stays in the answer."""
    if asked := delegated_turn(thread, delegator_id, task_id):
        return asked.messages
    task = task_message(thread, delegator_id, task_id)
    if task is None:
        return []
    start = next(i for i, row in enumerate(thread.messages) if row is task)
    return thread.messages[start:]


def _last_words(rows: list[ChatMessage], actor: str) -> list[str] | None:
    """What to add to the text of *rows*, or None when the last words are missing. A turn
    can also end, without a word, on what it waits for in that chat."""
    last = last_said(rows)
    if last.tool_calls:
        return None
    if last.role != "tool":
        return [] if last.role == "assistant" else None
    result = json.loads(last.content or "", fallback=None)
    if not isinstance(result, dict):
        return None
    if _is_card(result):
        reason = result.get("reason") or ""
        return [f"{actor} waits for the user's approval in that chat. {reason}"]
    if result.get("type") == ResponseType.AGENT_BUILDER_CLARIFICATION_NEEDED.value:
        return [f"{actor} asked the user in that chat: {result.get('message')}"]
    return None


def waits_on_a_card(rows: list[ChatMessage]) -> bool:
    """Whether a call in *rows* still has a card for the user to answer."""
    results = (json.loads(out or "", fallback=None) for out in _outputs(rows).values())
    return any(isinstance(result, dict) and _is_card(result) for result in results)


def _is_card(result: dict[str, Any]) -> bool:
    return result.get("type") == ResponseType.APPROVAL_REQUIRED.value and bool(
        result.get("review_id")
    )


async def _sent_at(session_id: str, message: ChatMessage | None) -> datetime | None:
    """When *message* was saved. A cached chat has no time on the messages saved
    since it was cached, so theirs is read from the database."""
    if message is None or message.created_at is not None or message.sequence is None:
        return message.created_at if message is not None else None
    try:
        page = await chat_db().get_chat_messages_paginated(
            session_id,
            limit=1,
            after_sequence=message.sequence,
            before_sequence=message.sequence + 1,
        )
    except Exception:
        logger.warning("Could not read when a message was sent", exc_info=True)
        return None
    return page.messages[0].created_at if page and page.messages else None
