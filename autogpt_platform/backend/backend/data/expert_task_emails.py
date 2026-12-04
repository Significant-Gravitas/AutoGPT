"""Storage reads and writes for Otto's task email: which task states are still
to be told about, the record that one was, and whether the person is chatting.

A task is a candidate when it needs the person, or finished with a result they
have not seen on Home, in a chat that is not archived, not skipped on Home
since it entered that state, and with no ``email_sent`` event since it entered
the state. A state is entered at the task's latest ``status_changed`` or
``needs_you`` event, or its creation: level 1 logs ``needs_you`` when a task
starts needing the person and again each time it is asked something new (an
approval parked, a question asked, another kind of ask), so a new ask has its
own date and its own quiet period, lookback, skip and email. A change that
asks nothing new (fewer approvals left), a seen mark or any other write does
not move it, and is not told again; nor is an ask holding nothing the task's
latest email did not tell: its cards all answered, or the question that
email told, back from behind an approval (``_TOLD_BEFORE``). The state key
is status plus what the task waits on and when its open question was asked,
or plus the result's summary, as a fingerprint worked out in the query: the
email is recorded only for the state its worker read, if still current.

An account is due when its newest candidate entered its state a quiet period
ago, or its oldest one has waited past the quiet period plus the longest wait:
then every candidate of the account goes in one email. Served through
``expert_tasks`` like the links, so ``expert_tasks_db()`` has these too.
"""

import json
from datetime import datetime, timedelta

import prisma.models
import prisma.types
from prisma import Prisma
from prisma.enums import ExpertTaskStatus
from pydantic import BaseModel

from backend.data.db import query_raw_with_schema, transaction
from backend.data.expert_task_models import ExpertTaskResult
from backend.util.json import SafeJson

EMAIL_SENT = "email_sent"
# The events a task enters a state with: a new status, or a new ask while it
# needs the person (level 1 logs ``needs_you`` with each).
_ENTERED = "('status_changed', 'needs_you')"

_AT = "::timestamptz AT TIME ZONE 'UTC'"
# The chat's open question, by when it was asked: asking again, or anew, moves
# it; an approval hiding it does not.
_QUESTION_AT = "s.metadata->'pending_question'->>'asked_at'"
_STATE_KEY = f"""md5(t.status::text || ':' || CASE WHEN t.status = 'NEEDS_YOU'
    THEN coalesce(t."waitingOn", '') || ':' || coalesce({_QUESTION_AT}, '')
    ELSE coalesce(t.result->>'summary', '') END)"""

# Nothing new since the task's latest email: no card an ask since then was
# opened for still waits, and the latest ask was opened for cards (so every
# card left waited when that email went), or the task waits on the very
# question that email told.
_TOLD_BEFORE = f"""coalesce((
  SELECT NOT EXISTS (
      SELECT 1 FROM {{schema_prefix}}"ExpertTaskEvent" ask
      CROSS JOIN LATERAL jsonb_array_elements_text(
        CASE WHEN jsonb_typeof(ask.data->'review_ids') = 'array'
        THEN ask.data->'review_ids' ELSE '[]'::jsonb END) AS card(review_id)
      JOIN {{schema_prefix}}"PendingHumanReview" r
        ON r."nodeExecId" = card.review_id
      WHERE ask."taskId" = t.id AND ask.kind = 'needs_you' AND ask.seq > sent.seq
        AND r."userId" = t."userId" AND r.status = 'WAITING')
    AND ((jsonb_typeof(latest.data->'review_ids') = 'array'
        AND latest.data->'review_ids' <> '[]'::jsonb)
      OR (t.status = 'NEEDS_YOU' AND {_QUESTION_AT} IS NOT NULL
        AND {_STATE_KEY} = sent.data->>'state_key'))
  FROM {{schema_prefix}}"ExpertTaskEvent" sent
  JOIN {{schema_prefix}}"ExpertTaskEvent" latest
    ON latest."taskId" = t.id AND latest.seq = entry.seq
  WHERE sent."taskId" = t.id AND sent.kind = '{EMAIL_SENT}'
  ORDER BY sent.seq DESC LIMIT 1
), false)"""

# $1 entered_after. The updatedAt bound only narrows the read through the
# (status, updatedAt) index: entering a state is a write, so it is never later.
_CANDIDATES = f"""
SELECT t.id AS task_id, t."userId" AS user_id, t."sessionId" AS session_id,
  t.title, t.status::text AS status, x.name AS expert_name,
  t."waitingOn" AS waiting_on,
  CASE WHEN jsonb_typeof(t.result) = 'object' THEN t.result::text END AS result,
  entry.at AS entered_at, {_STATE_KEY} AS state_key
FROM {{schema_prefix}}"ExpertTask" t
JOIN {{schema_prefix}}"ChatSession" s ON s.id = t."sessionId"
LEFT JOIN {{schema_prefix}}"Expert" x ON x.id = t."expertId"
CROSS JOIN LATERAL (
  SELECT coalesce(max(c."createdAt"), t."createdAt") AS at,
    coalesce(max(c.seq), 0) AS seq
  FROM {{schema_prefix}}"ExpertTaskEvent" c
  WHERE c."taskId" = t.id AND c.kind IN {_ENTERED}
) entry
WHERE t.status IN ('NEEDS_YOU', 'DONE')
  AND t."updatedAt" > ($1{_AT}) AND entry.at > ($1{_AT})
  AND s."archivedAt" IS NULL
  AND (t.status = 'NEEDS_YOU' OR (jsonb_typeof(t.result) = 'object'
    AND (t."seenAt" IS NULL OR t."seenAt" < entry.at)))
  AND (t."skippedAt" IS NULL OR t."skippedAt" < entry.at)
  AND NOT EXISTS (
    SELECT 1 FROM {{schema_prefix}}"ExpertTaskEvent" e
    WHERE e."taskId" = t.id AND e.kind = '{EMAIL_SENT}' AND e.seq > entry.seq
  )
  AND NOT {_TOLD_BEFORE}"""

# $2 quiet_before, $3 waited_before, over one account's candidates.
_ACCOUNT_DUE = f"max(entered_at) <= ($2{_AT}) OR min(entered_at) <= ($3{_AT})"

_USERS = f"""WITH candidates AS ({_CANDIDATES} AND t."userId" > $4)
SELECT user_id FROM candidates GROUP BY user_id HAVING {_ACCOUNT_DUE}
ORDER BY user_id LIMIT $5"""

_DUE = f"""WITH candidates AS ({_CANDIDATES} AND t."userId" = $4
  AND ($5::jsonb IS NULL OR t.id IN (SELECT jsonb_array_elements_text($5::jsonb))))
SELECT * FROM candidates
WHERE EXISTS (SELECT 1 FROM candidates GROUP BY user_id HAVING {_ACCOUNT_DUE})
ORDER BY entered_at, task_id"""

_LOCK = """SELECT id FROM {schema_prefix}"ExpertTask"
WHERE id IN (SELECT jsonb_array_elements_text($1::jsonb)) AND "userId" = $2
ORDER BY id FOR UPDATE"""


class TaskEmailWindow(BaseModel):
    """When task states are due an email, as of one moment."""

    entered_after: datetime
    quiet_before: datetime
    waited_before: datetime

    @classmethod
    def at(
        cls,
        now: datetime,
        *,
        quiet: timedelta,
        max_wait: timedelta,
        lookback: timedelta,
    ) -> "TaskEmailWindow":
        """States entered within *lookback*; an account due once its newest
        one is *quiet* old, or its oldest has waited *max_wait* past that."""
        return cls(
            entered_after=now - lookback,
            quiet_before=now - quiet,
            waited_before=now - quiet - max_wait,
        )


class TaskEmailSent(BaseModel):
    """One task state an email tells the person about."""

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
    entered_at: datetime
    state_key: str

    def sent(self) -> TaskEmailSent:
        return TaskEmailSent(
            task_id=self.task_id, status=self.status, state_key=self.state_key
        )


async def list_task_email_users(
    window: TaskEmailWindow, *, after_user_id: str | None = None, limit: int = 500
) -> list[str]:
    """One page of the accounts whose task email is due, by id."""
    rows = await query_raw_with_schema(
        _USERS, *_params(window), after_user_id or "", limit, model=_UserRow
    )
    return [row.user_id for row in rows]


async def list_due_task_emails(
    user_id: str, window: TaskEmailWindow
) -> list[TaskEmailDue]:
    """Every candidate of the account, oldest state first, when its email is
    due; nothing while it is not."""
    return await _due_rows(user_id, window)


async def record_task_emails_sent(
    user_id: str, sent: list[TaskEmailSent], window: TaskEmailWindow
) -> list[TaskEmailDue]:
    """Record that an email tells the person about these task states, and
    return them as they stand now, for the email to be built from.

    The user's tasks are locked first and only then read again, by a statement
    that sees every write committed before the lock was granted. Only a state
    that is still the task's current one, and still due, is recorded: of two
    writers recording one state the second finds it told, and a writer that
    read a state the task has since left records nothing for it.
    """
    if not sent:
        return []
    ids = sorted({s.task_id for s in sent})
    wanted = {(s.task_id, s.state_key) for s in sent}
    async with transaction() as tx:
        await query_raw_with_schema(_LOCK, json.dumps(ids), user_id, client=tx)
        current = await _due_rows(user_id, window, ids=ids, client=tx)
        told = [row for row in current if (row.task_id, row.state_key) in wanted]
        if told:
            await prisma.models.ExpertTaskEvent.prisma(tx).create_many(
                data=[_sent_event(user_id, row.sent()) for row in told]
            )
    return told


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


async def _due_rows(
    user_id: str,
    window: TaskEmailWindow,
    *,
    ids: list[str] | None = None,
    client: Prisma | None = None,
) -> list[TaskEmailDue]:
    rows = await query_raw_with_schema(
        _DUE,
        *_params(window),
        user_id,
        None if ids is None else json.dumps(ids),
        model=_DueRow,
        client=client,
    )
    return [row.due() for row in rows]


def _params(window: TaskEmailWindow) -> tuple[datetime, datetime, datetime]:
    return window.entered_after, window.quiet_before, window.waited_before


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
    entered_at: datetime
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
