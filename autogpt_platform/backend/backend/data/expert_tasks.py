"""Storage for tasks: the record and its append-only event log.

Every function takes the owner's user id and matches on it, so a caller only
reaches rows of the user it names. A write to a task is a compare-and-swap on
``version``: a writer that read an older version changes nothing, gets None
back, and its events are not written. Links are stored by
``expert_task_links``, the email reads by ``expert_task_emails`` and what a
task asks by ``expert_task_asks``, all served from here too, so
``expert_tasks_db()`` has every task function whether it is this module or
the DatabaseManager client.
The copilot executor has no Prisma client and reaches them through it.
"""

from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, cast

import prisma.models
import prisma.types
from prisma import Prisma
from prisma.enums import ExpertTaskStatus
from prisma.errors import UniqueViolationError

from backend.data.db import transaction
from backend.data.expert_task_analytics import send_written_events
from backend.data.expert_task_asks import read_task_asks
from backend.data.expert_task_emails import (
    list_due_task_emails,
    list_task_email_users,
    record_task_emails_sent,
    sent_chat_message_since,
    task_email_was_sent,
)
from backend.data.expert_task_links import (
    find_task_by_link,
    find_tasks_by_approvals,
    link_task,
    list_task_links,
    update_task_link_state,
)
from backend.data.expert_task_models import (
    OPEN_STATUSES,
    ExpertTask,
    ExpertTaskChanges,
    ExpertTaskDraft,
    ExpertTaskEvent,
    ExpertTaskEventDraft,
)
from backend.util.exceptions import NotAuthorizedError
from backend.util.json import SafeJson

__all__ = [
    "cancel_chat_tasks",
    "chat_task_watermark",
    "create_expert_task",
    "find_task_by_link",
    "find_tasks_by_approvals",
    "get_expert_task",
    "link_task",
    "list_chat_tasks",
    "list_due_task_emails",
    "list_expert_tasks",
    "list_pointer_tasks",
    "list_task_email_users",
    "list_task_events",
    "list_task_links",
    "read_task_asks",
    "record_task_emails_sent",
    "sent_chat_message_since",
    "task_email_was_sent",
    "update_expert_task",
    "update_task_link_state",
]

_OPEN = sorted(OPEN_STATUSES)
# ExpertTaskChanges field -> column; the JSON columns take SafeJson.
_COLUMNS = {
    "title": "title",
    "status": "status",
    "steps": "steps",
    "standing": "standing",
    "waiting_on": "waitingOn",
    "result": "result",
    "next_step": "nextStep",
    "last_sequence": "lastSequence",
    "skipped_at": "skippedAt",
    "seen_at": "seenAt",
    "finished_at": "finishedAt",
    "last_turn_at": "lastTurnAt",
    "start_message_id": "startMessageId",
    "start_sequence": "startSequence",
}
_JSON_FIELDS = frozenset({"steps", "result", "next_step"})


async def create_expert_task(draft: ExpertTaskDraft) -> ExpertTask:
    """Save a new task with its ``created`` event, or return the task the same
    signal already started in that chat (one per ``(session_id, origin_ref)``).

    Raises ``NotAuthorizedError`` when the chat, or the Expert it names, is
    not the user's.
    """
    created = ExpertTaskEventDraft(
        kind="created", turn_id=draft.turn_id, data={"origin": draft.origin.value}
    )
    try:
        async with transaction() as tx:
            await _require_own_chat(tx, draft.user_id, draft.session_id)
            if draft.expert_id is not None:
                await _require_own_expert(tx, draft.user_id, draft.expert_id)
            row = await prisma.models.ExpertTask.prisma(tx).create(
                data=_create_input(draft)
            )
            await prisma.models.ExpertTaskEvent.prisma(tx).create(
                data=_event_input(row.id, draft.user_id, created)
            )
    except UniqueViolationError:
        row = await prisma.models.ExpertTask.prisma().find_first(
            where={
                "sessionId": draft.session_id,
                "originRef": draft.origin_ref,
                "userId": draft.user_id,
            }
        )
        if row is None:
            raise
        return ExpertTask.from_db(row)
    task = ExpertTask.from_db(row)
    await send_written_events(task, [created])
    return task


async def get_expert_task(task_id: str, user_id: str) -> ExpertTask | None:
    row = await prisma.models.ExpertTask.prisma().find_first(
        where={"id": task_id, "userId": user_id}
    )
    return ExpertTask.from_db(row) if row else None


async def list_expert_tasks(
    user_id: str,
    *,
    statuses: Sequence[ExpertTaskStatus] | None = None,
    since: datetime | None = None,
    limit: int = 100,
) -> list[ExpertTask]:
    """The user's tasks, most recently changed first."""
    where: prisma.types.ExpertTaskWhereInput = {"userId": user_id}
    if statuses is not None:
        where["status"] = {"in": list(statuses)}
    if since is not None:
        where["updatedAt"] = {"gte": since}
    rows = await prisma.models.ExpertTask.prisma().find_many(
        where=where, order={"updatedAt": "desc"}, take=limit
    )
    return [ExpertTask.from_db(row) for row in rows]


async def list_chat_tasks(
    session_id: str, user_id: str, *, open_only: bool = False
) -> list[ExpertTask]:
    """The tasks living in this chat, oldest first."""
    where: prisma.types.ExpertTaskWhereInput = {
        "sessionId": session_id,
        "userId": user_id,
    }
    if open_only:
        where["status"] = {"in": _OPEN}
    rows = await prisma.models.ExpertTask.prisma().find_many(
        where=where, order={"createdAt": "asc"}
    )
    return [ExpertTask.from_db(row) for row in rows]


async def list_pointer_tasks(from_session_id: str, user_id: str) -> list[ExpertTask]:
    """The tasks this chat handed to another chat, oldest first."""
    rows = await prisma.models.ExpertTask.prisma().find_many(
        where={"fromSessionId": from_session_id, "userId": user_id},
        order={"createdAt": "asc"},
    )
    return [ExpertTask.from_db(row) for row in rows]


async def chat_task_watermark(session_id: str, user_id: str) -> int:
    """The highest chat sequence the keeper has read in this chat; 0 with no task."""
    row = await prisma.models.ExpertTask.prisma().find_first(
        where={"sessionId": session_id, "userId": user_id},
        order={"lastSequence": "desc"},
    )
    return row.lastSequence if row else 0


async def update_expert_task(
    task_id: str,
    user_id: str,
    *,
    expected_version: int,
    changes: ExpertTaskChanges,
    events: list[ExpertTaskEventDraft],
) -> ExpertTask | None:
    """Apply *changes* and write *events* if the task is still at
    *expected_version*; the version moves on by one. None when another writer
    got there first, or the task is not the user's: nothing is written then.
    Once the write is in, its events go to analytics (``expert_task_analytics``)."""
    async with transaction() as tx:
        written = await prisma.models.ExpertTask.prisma(tx).update_many(
            where={"id": task_id, "userId": user_id, "version": expected_version},
            data=_changes_input(changes),
        )
        if written != 1:
            return None
        if events:
            await prisma.models.ExpertTaskEvent.prisma(tx).create_many(
                data=[_event_input(task_id, user_id, event) for event in events]
            )
        row = await prisma.models.ExpertTask.prisma(tx).find_unique(
            where={"id": task_id}
        )
    if row is None:
        return None
    task = ExpertTask.from_db(row)
    await send_written_events(task, events)
    return task


async def list_task_events(
    task_id: str, user_id: str, limit: int = 50
) -> list[ExpertTaskEvent]:
    """The task's newest *limit* events, oldest first."""
    rows = await prisma.models.ExpertTaskEvent.prisma().find_many(
        where={"taskId": task_id, "userId": user_id},
        order={"seq": "desc"},
        take=limit,
    )
    return [ExpertTaskEvent.from_db(row) for row in reversed(rows)]


async def cancel_chat_tasks(user_id: str, session_ids: list[str], reason: str) -> int:
    """Cancel the user's open tasks in these chats, each with one ``cancelled``
    event. Returns how many it cancelled."""
    if not session_ids:
        return 0
    rows = await prisma.models.ExpertTask.prisma().find_many(
        where={
            "userId": user_id,
            "sessionId": {"in": session_ids},
            "status": {"in": _OPEN},
        }
    )
    cancelled = [await _cancel(row.id, user_id, reason) for row in rows]
    return sum(cancelled)


async def _cancel(task_id: str, user_id: str, reason: str) -> bool:
    # A writer that lands between the read and the write gets one re-read.
    for _ in range(2):
        task = await get_expert_task(task_id, user_id)
        if task is None or not task.is_open:
            return False
        done = await update_expert_task(
            task_id,
            user_id,
            expected_version=task.version,
            changes=ExpertTaskChanges(
                status=ExpertTaskStatus.CANCELLED, finished_at=datetime.now(UTC)
            ),
            events=[
                ExpertTaskEventDraft(
                    kind="cancelled",
                    data={"reason": reason, "from": task.status.value},
                )
            ],
        )
        if done is not None:
            return True
    return False


async def _require_own_chat(tx: Prisma, user_id: str, session_id: str) -> None:
    chat = await prisma.models.ChatSession.prisma(tx).find_first(
        where={"id": session_id, "userId": user_id}
    )
    if chat is None:
        raise NotAuthorizedError(f"Chat {session_id[:12]} is not this user's")


async def _require_own_expert(tx: Prisma, user_id: str, expert_id: str) -> None:
    # A roster template has no owner, so it is never the user's either.
    expert = await prisma.models.Expert.prisma(tx).find_first(
        where={"id": expert_id, "ownerUserId": user_id}
    )
    if expert is None:
        raise NotAuthorizedError(f"Expert {expert_id[:12]} is not this user's")


def _create_input(draft: ExpertTaskDraft) -> prisma.types.ExpertTaskCreateInput:
    return {
        "userId": draft.user_id,
        "sessionId": draft.session_id,
        "expertId": draft.expert_id,
        "fromSessionId": draft.from_session_id,
        "startMessageId": draft.start_message_id,
        "startSequence": draft.start_sequence,
        "originRef": draft.origin_ref,
        "title": draft.title,
        "status": draft.status,
        "origin": draft.origin,
        "steps": SafeJson([step.model_dump() for step in draft.steps]),
        "standing": draft.standing,
        "waitingOn": draft.waiting_on,
        "lastSequence": draft.last_sequence,
    }


def _changes_input(
    changes: ExpertTaskChanges,
) -> prisma.types.ExpertTaskUpdateManyMutationInput:
    data: dict[str, Any] = {"version": {"increment": 1}}
    for name, value in changes.model_dump(exclude_none=True, exclude={"clear"}).items():
        data[_COLUMNS[name]] = SafeJson(value) if name in _JSON_FIELDS else value
    for name in changes.clear:
        data[_COLUMNS[name]] = SafeJson(None) if name in _JSON_FIELDS else None
    return cast(prisma.types.ExpertTaskUpdateManyMutationInput, data)


def _event_input(
    task_id: str, user_id: str, event: ExpertTaskEventDraft
) -> prisma.types.ExpertTaskEventCreateWithoutRelationsInput:
    return {
        "taskId": task_id,
        "userId": user_id,
        "kind": event.kind,
        "level": event.level,
        "turnId": event.turn_id,
        "data": SafeJson(event.data),
    }
