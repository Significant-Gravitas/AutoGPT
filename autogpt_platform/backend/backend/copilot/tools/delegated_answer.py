"""The answer to a task given to another expert, as its thread was saved.

The user writes in that thread too. So what is handed to the delegating model comes
from the rows ``delegated_turn`` tells are the task's, also after a wait: what a turn
streams can be the reply to the user.
"""

import logging
from collections.abc import Mapping
from datetime import datetime
from typing import Any

from pydantic import BaseModel

from backend.copilot.hidden_rows import visible_to_model
from backend.copilot.markers import is_failure_marker
from backend.copilot.model import (
    ChatMessage,
    ChatSession,
    get_saved_chat_session,
)
from backend.copilot.sdk.session_waiter import SessionOutcome, SessionResult
from backend.copilot.sdk.stream_accumulator import ToolCallEntry
from backend.copilot.turn_queue import is_refusal_note
from backend.data.db_accessors import chat_db
from backend.util import json

from .delegated_turn import DelegatedTurn, delegated_turn
from .models import ResponseType, WorkspaceFileInfoData
from .run_sub_session import list_sub_workspace_files
from .stopped_sub_session import was_stopped

logger = logging.getLogger(__name__)


class SavedAnswer(BaseModel):
    """What a task came to."""

    outcome: SessionOutcome
    result: SessionResult
    # The thread as the task left it, when a Stop ended the task.
    stopped: ChatSession | None = None
    # The task's part of a thread that went on without it.
    asked: DelegatedTurn | None = None


async def answer_after_waiting(
    outcome: SessionOutcome,
    result: SessionResult,
    inner_session_id: str,
    delegator_id: str,
    actor: str,
    *,
    task_id: str | None = None,
) -> SavedAnswer:
    """What a wait that ended with *outcome* came to. *task_id* is the task it was
    for, when it started that itself: another can be given in the thread before the
    rows are read."""
    if outcome not in ("completed", "failed"):
        return SavedAnswer(outcome=outcome, result=result)
    answer = await saved_answer(inner_session_id, delegator_id, actor, task_id)
    if outcome == "completed":
        return answer
    return SavedAnswer(outcome="failed", result=result, stopped=answer.stopped)


async def saved_answer(
    inner_session_id: str, delegator_id: str, actor: str, task_id: str | None = None
) -> SavedAnswer:
    """The answer of a turn that was reported as finished. Its rows were saved
    before that; when they weren't, there is no answer, never the streamed one."""
    try:
        thread = await get_saved_chat_session(inner_session_id)
    except Exception:
        logger.warning("Could not read a finished task's thread", exc_info=True)
        thread = None
    if thread is None:
        return _refused(_unread(actor))
    asked = delegated_turn(thread, delegator_id, task_id)
    if asked is None:
        return answer_in(thread, actor)
    if refusal := no_answer(asked, actor):
        return _refused(refusal)
    answer = answer_in(asked.thread_then(thread), actor)
    return answer.model_copy(update={"asked": asked})


def answer_in(thread: ChatSession, actor: str) -> SavedAnswer:
    """The answer in *thread*, all of which is the task's: what its last turn wrote,
    as long as that turn's last words are there."""
    last = thread.messages[-1] if thread.messages else None
    if last is not None and is_failure_marker(last):
        stopped = thread if was_stopped(thread) else None
        return SavedAnswer(outcome="failed", result=SessionResult(), stopped=stopped)
    if last is not None and is_refusal_note(last):
        return _refused(last.content or "")
    turn = _since_the_last_message(thread)
    ends_with = _last_words(turn, actor)
    if ends_with is None:
        return _refused(_unread(actor))
    texts = [row.content for row in turn if row.role == "assistant" and row.content]
    result = SessionResult(
        response_text="\n\n".join([*texts, *ends_with]),
        tool_calls=tool_call_entries(
            [call for row in turn for call in row.tool_calls or []],
            {row.tool_call_id: row.content for row in turn if row.role == "tool"},
        ),
    )
    return SavedAnswer(outcome="completed", result=result)


def waits_for_the_user(thread: ChatSession, actor: str) -> bool:
    """Whether the last turn in *thread* ended, without a word, on an approval card or
    a question."""
    return bool(_last_words(_since_the_last_message(thread), actor))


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
        last = asked.messages[-1]
        return last.content if is_refusal_note(last) else None
    return (
        f"The user went on in {actor}'s thread before this task had an answer "
        "there, and what follows can't be told apart from their own chat. Point "
        "them to the thread, or ask for what you still need."
    )


async def files_of_the_task(
    user_id: str, inner_session_id: str, asked: DelegatedTurn | None
) -> list[WorkspaceFileInfoData] | None:
    """The files written in the thread from the task until it went on without it, or
    all of them when it didn't."""
    if asked is None:
        return await list_sub_workspace_files(user_id, inner_session_id)
    since = await _sent_at(inner_session_id, asked.messages[0])
    until = await _sent_at(inner_session_id, asked.went_on)
    if since is None or until is None:
        return None
    return await list_sub_workspace_files(
        user_id, inner_session_id, written_from=since, written_until=until
    )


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


def _refused(reason: str) -> SavedAnswer:
    return SavedAnswer(outcome="refused", result=SessionResult(refusal=reason))


def _unread(actor: str) -> str:
    return (
        f"{actor} finished, but the answer couldn't be read from here. Ask for the "
        "result once more with tool:get_sub_session_result. If it still can't be "
        "read, give the user the link to the thread, where they can see it."
    )


def _since_the_last_message(thread: ChatSession) -> list[ChatMessage]:
    """What the last turn wrote after the last message it read."""
    read_at = max(
        (index for index, row in enumerate(thread.messages) if row.role == "user"),
        default=-1,
    )
    return visible_to_model(thread.messages[read_at + 1 :])


def _last_words(turn: list[ChatMessage], actor: str) -> list[str] | None:
    """What to add to the turn's text, or None when its last words are missing. A turn
    can also end, without a word, on what it waits for in that chat."""
    said = [row for row in turn if row.role != "reasoning"]
    last = next((row for row in reversed(said) if row.content or row.tool_calls), None)
    if last is None or last.tool_calls:
        return None
    if last.role == "assistant":
        return []
    result = json.loads(last.content or "", fallback=None)
    if not isinstance(result, dict):
        return None
    if result.get("type") == ResponseType.APPROVAL_REQUIRED.value and result.get(
        "review_id"
    ):
        reason = result.get("reason") or ""
        return [f"{actor} waits for the user's approval in that chat. {reason}"]
    if result.get("type") == ResponseType.AGENT_BUILDER_CLARIFICATION_NEEDED.value:
        return [f"{actor} asked the user in that chat: {result.get('message')}"]
    return None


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
