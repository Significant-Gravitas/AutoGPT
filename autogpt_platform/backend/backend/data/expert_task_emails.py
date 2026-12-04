"""Storage reads and writes for Otto's task email: which task states are still
to be emailed, the record that one was, and whether the person is chatting.

A task is due when it needs the person, or finished with a result they have
not seen on Home, in a chat that is not archived, and no ``email_sent`` event
since its last ``status_changed`` names its current state: a state is told
about once each time the task enters it. The state key is worked out here, in
the query, so the reader and the writer of ``email_sent`` can never disagree on
it: status plus what the task waits on, or plus the result's summary, as a
fingerprint.
Served through ``expert_tasks`` like the links, so ``expert_tasks_db()`` has
these too.
"""

import json
from datetime import datetime

import prisma.models
import prisma.types
from prisma.enums import ExpertTaskStatus
from pydantic import BaseModel

from backend.data.db import query_raw_with_schema, transaction
from backend.data.expert_task_models import ExpertTaskResult
from backend.util.json import SafeJson

EMAIL_SENT = "email_sent"
STATUS_CHANGED = "status_changed"

_STATE_KEY = """md5(t.status::text || ':' || CASE WHEN t.status = 'NEEDS_YOU'
    THEN coalesce(t."waitingOn", '') ELSE coalesce(t.result->>'summary', '') END)"""

_DUE = f"""
FROM {{schema_prefix}}"ExpertTask" t
JOIN {{schema_prefix}}"ChatSession" s ON s.id = t."sessionId"
LEFT JOIN {{schema_prefix}}"Expert" x ON x.id = t."expertId"
WHERE t."updatedAt" > ($1::timestamptz AT TIME ZONE 'UTC')
  AND t."updatedAt" <= ($2::timestamptz AT TIME ZONE 'UTC')
  AND s."archivedAt" IS NULL
  AND (
    t.status = 'NEEDS_YOU'
    OR (t.status = 'DONE' AND jsonb_typeof(t.result) = 'object'
        AND t."seenAt" IS NULL)
  )
  AND NOT EXISTS (
    SELECT 1 FROM {{schema_prefix}}"ExpertTaskEvent" e
    WHERE e."taskId" = t.id AND e.kind = '{EMAIL_SENT}'
      AND e.data->>'state_key' = {_STATE_KEY}
      AND NOT EXISTS (
        SELECT 1 FROM {{schema_prefix}}"ExpertTaskEvent" c
        WHERE c."taskId" = t.id AND c.kind = '{STATUS_CHANGED}' AND c.seq > e.seq
      )
  )"""


class TaskEmailSent(BaseModel):
    """One task state an email told the person about."""

    task_id: str
    status: ExpertTaskStatus
    state_key: str


class TaskEmailDue(BaseModel):
    """A task whose current state no email has told the person about yet."""

    task_id: str
    user_id: str
    session_id: str
    title: str
    status: ExpertTaskStatus
    expert_name: str | None
    waiting_on: str | None
    result: ExpertTaskResult | None
    updated_at: datetime
    state_key: str

    def sent(self) -> TaskEmailSent:
        return TaskEmailSent(
            task_id=self.task_id, status=self.status, state_key=self.state_key
        )


async def list_task_email_users(
    *,
    changed_after: datetime,
    changed_before: datetime,
    after_user_id: str | None = None,
    limit: int = 500,
) -> list[str]:
    """One page of the accounts with a due task changed in the window, by id."""
    rows = await query_raw_with_schema(
        f"""SELECT DISTINCT t."userId" AS user_id {_DUE}
          AND t."userId" > $3
        ORDER BY t."userId" LIMIT $4""",
        changed_after,
        changed_before,
        after_user_id or "",
        limit,
        model=_UserRow,
    )
    return [row.user_id for row in rows]


async def list_due_task_emails(
    user_id: str, *, changed_after: datetime, changed_before: datetime
) -> list[TaskEmailDue]:
    """The user's due tasks changed in the window, oldest change first."""
    rows = await query_raw_with_schema(
        f"""SELECT t.id AS task_id, t."userId" AS user_id,
            t."sessionId" AS session_id, t.title, t.status::text AS status,
            x.name AS expert_name, t."waitingOn" AS waiting_on,
            t.result::text AS result, t."updatedAt" AS updated_at,
            {_STATE_KEY} AS state_key
        {_DUE}
          AND t."userId" = $3
        ORDER BY t."updatedAt" ASC, t.id ASC""",
        changed_after,
        changed_before,
        user_id,
        model=_DueRow,
    )
    return [row.due() for row in rows]


async def record_task_emails_sent(
    user_id: str, sent: list[TaskEmailSent]
) -> list[TaskEmailSent]:
    """Record that an email tells the person about these task states, and
    return the ones recorded now: only the user's own tasks, and never a state
    already recorded. The tasks are locked while this checks and writes, so of
    two writers recording one state at once only one gets it back; a caller
    sends only what it gets back. The tasks themselves do not change."""
    if not sent:
        return []
    async with transaction() as tx:
        locked = await query_raw_with_schema(
            """SELECT id FROM {schema_prefix}"ExpertTask"
            WHERE id IN (SELECT jsonb_array_elements_text($1::jsonb))
              AND "userId" = $2
            FOR UPDATE""",
            json.dumps([s.task_id for s in sent]),
            user_id,
            client=tx,
        )
        owned = {row["id"] for row in locked}
        history = await prisma.models.ExpertTaskEvent.prisma(tx).find_many(
            where={
                "taskId": {"in": sorted(owned)},
                "kind": {"in": [EMAIL_SENT, STATUS_CHANGED]},
            },
            order={"seq": "asc"},
        )
        known = _told_since_last_status_change(history)
        new = [
            s
            for s in sent
            if s.task_id in owned and (s.task_id, s.state_key) not in known
        ]
        if new:
            await prisma.models.ExpertTaskEvent.prisma(tx).create_many(
                data=[_sent_event(user_id, s) for s in new]
            )
    return new


async def sent_chat_message_since(user_id: str, since: datetime) -> bool:
    """Whether the person wrote in one of their chats since *since*: the sign
    that they are here, so an email would only interrupt. A new message moves
    its chat's ``updatedAt``, which keeps the read to their recent chats."""
    row = await prisma.models.ChatMessage.prisma().find_first(
        where={
            "role": "user",
            "createdAt": {"gte": since},
            "Session": {"is": {"userId": user_id, "updatedAt": {"gte": since}}},
        }
    )
    return row is not None


def _told_since_last_status_change(
    history: list[prisma.models.ExpertTaskEvent],
) -> set[tuple[str, str | None]]:
    """The (task, state key) pairs an email told about since the task last
    changed status, from its events oldest first."""
    told: set[tuple[str, str | None]] = set()
    for event in history:
        if event.kind == STATUS_CHANGED:
            told = {pair for pair in told if pair[0] != event.taskId}
        else:
            told.add((event.taskId, _EventData.model_validate(event.data).state_key))
    return told


def _sent_event(
    user_id: str, sent: TaskEmailSent
) -> prisma.types.ExpertTaskEventCreateWithoutRelationsInput:
    return {
        "taskId": sent.task_id,
        "userId": user_id,
        "kind": EMAIL_SENT,
        "data": SafeJson({"state_key": sent.state_key, "status": sent.status.value}),
    }


class _UserRow(BaseModel):
    user_id: str


class _EventData(BaseModel):
    state_key: str | None = None


class _DueRow(BaseModel):
    """A due task as the query returns it: the result as JSON text."""

    task_id: str
    user_id: str
    session_id: str
    title: str
    status: ExpertTaskStatus
    expert_name: str | None
    waiting_on: str | None
    result: str | None
    updated_at: datetime
    state_key: str

    def due(self) -> TaskEmailDue:
        return TaskEmailDue(
            **self.model_dump(exclude={"result"}),
            result=(
                None
                if self.result is None
                else ExpertTaskResult.model_validate_json(self.result)
            ),
        )
