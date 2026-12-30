"""Storage reads and writes for Otto's task email: which tasks hold something
no email told, the record that one did, and whether the person is chatting.

A task that needs the person, or finished with a result they have not seen,
holds a set of items: each approval card that still waits, the question or
the ask in words its latest entry names (while the chat still asks the
question), or the finish (``expert_task_email_sql`` says how each is known).
Each ``email_sent`` event records the items it told. A task is a candidate,
in a chat that is not archived and that the person can still open (an active
member of its live organization and of its team), while it holds an item no
``email_sent`` of it recorded, that first appeared after its latest Home skip
and within the lookback; it is a candidate as of when its newest such item
appeared. So a new card, a new question or a new finish is told once, and a
card answered, an ask made again before the person wrote or any other write
tells nothing new.

An account is due when its newest candidate is a quiet period old, or its
oldest one has waited past the quiet period plus the longest wait: then every
candidate of the account goes in one email, which records every item each
task holds. The state key fingerprints the task's status, words and items in
the query: the email is recorded only for the state its worker read, if still
current. Served through ``expert_tasks`` like the links, so
``expert_tasks_db()`` has these too.
"""

import json
from datetime import datetime, timedelta

import prisma.models
import prisma.types
from prisma import Prisma
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus
from pydantic import BaseModel, Field, TypeAdapter

from backend.data.db import query_raw_with_schema, transaction
from backend.data.expert_task_email_sql import DUE, EMAIL_SENT, LOCK, SENT, USERS
from backend.data.expert_task_models import ExpertTaskResult
from backend.util.json import SafeJson

_KEYS = TypeAdapter(list[str])


class TaskEmailWindow(BaseModel):
    """When tasks are due an email, as of one moment."""

    appeared_after: datetime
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
        """Items that appeared within *lookback*; an account due once its
        newest candidate is *quiet* old, or its oldest has waited *max_wait*
        past that."""
        return cls(
            appeared_after=now - lookback,
            quiet_before=now - quiet,
            waited_before=now - quiet - max_wait,
        )


class TaskEmailSent(BaseModel):
    """One task, in the state an email tells the person about."""

    task_id: str
    status: ExpertTaskStatus
    state_key: str


class TaskEmailDue(BaseModel):
    """A task holding an item no email has told the person about yet."""

    task_id: str
    user_id: str
    session_id: str
    organization_id: str | None = None
    team_id: str | None = None
    """The chat's workspace, where a link to the task opens it."""
    title: str
    status: ExpertTaskStatus
    expert_name: str | None
    expert_id: str | None = None
    origin: ExpertTaskOrigin | None = None
    waiting_on: str | None
    """What the task waits on, from its record."""
    ask: str | None = None
    """The kind of ask the record's words are, as level 1 logged it."""
    cards: int = 0
    """How many approval cards of the task still wait."""
    new_cards: int = 0
    """Of those, how many no email or skip has told."""
    card_headline: str | None = None
    """What the one card that still waits asks for, as Home words it; None
    with no card or several."""
    emailed_before: bool = False
    """Whether an earlier email told the person about the task."""
    result: ExpertTaskResult | None
    next_step: str | None = None
    """The title of the next step the Expert offers and the person has not
    answered yet."""
    untold_at: datetime
    """When its newest item no email told appeared."""
    items: list[str] = Field(default_factory=list)
    """Every item it holds now: what an email about it tells."""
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
        USERS, *_params(window), after_user_id or "", limit, model=_UserRow
    )
    return [row.user_id for row in rows]


async def list_due_task_emails(
    user_id: str, window: TaskEmailWindow
) -> list[TaskEmailDue]:
    """Every candidate of the account, oldest first, when its email is due;
    nothing while it is not."""
    return await _due_rows(user_id, window)


async def record_task_emails_sent(
    user_id: str,
    sent: list[TaskEmailSent],
    window: TaskEmailWindow,
    *,
    email_id: str | None = None,
) -> list[TaskEmailDue]:
    """Record that an email tells the person about these tasks, with every
    item each holds and the email's own id (*email_id*, which its links
    carry), and return them as they stand now, for the email to be built
    from.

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
        await query_raw_with_schema(LOCK, json.dumps(ids), user_id, client=tx)
        current = await _due_rows(user_id, window, ids=ids, client=tx)
        told = [row for row in current if (row.task_id, row.state_key) in wanted]
        if told:
            await prisma.models.ExpertTaskEvent.prisma(tx).create_many(
                data=[_sent_event(user_id, row, email_id) for row in told]
            )
    return told


async def task_email_was_sent(
    user_id: str, email_id: str, task_id: str | None = None
) -> bool:
    """Whether the task email *email_id* went to the user, telling them about
    *task_id* when one is named."""
    rows = await query_raw_with_schema(SENT, user_id, email_id, task_id)
    return bool(rows and rows[0]["sent"])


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
        DUE,
        *_params(window),
        user_id,
        None if ids is None else json.dumps(ids),
        model=_DueRow,
        client=client,
    )
    return [row.due() for row in rows]


def _params(window: TaskEmailWindow) -> tuple[datetime, datetime, datetime]:
    return window.appeared_after, window.quiet_before, window.waited_before


def _sent_event(
    user_id: str, told: TaskEmailDue, email_id: str | None
) -> prisma.types.ExpertTaskEventCreateWithoutRelationsInput:
    email = {"email_id": email_id} if email_id else {}
    return {
        "taskId": told.task_id,
        "userId": user_id,
        "kind": EMAIL_SENT,
        "data": SafeJson({"items": told.items, "status": told.status.value, **email}),
    }


class _UserRow(BaseModel):
    user_id: str


class _DueRow(BaseModel):
    """A due task as the query returns it: the result and items as JSON."""

    task_id: str
    user_id: str
    session_id: str
    organization_id: str | None
    team_id: str | None
    title: str
    status: ExpertTaskStatus
    expert_name: str | None
    expert_id: str | None
    origin: ExpertTaskOrigin
    waiting_on: str | None
    ask: str | None
    cards: int
    new_cards: int
    card_headline: str | None
    emailed_before: bool
    result: str | None
    next_step: str | None
    untold_at: datetime
    items: str
    state_key: str

    def due(self) -> TaskEmailDue:
        return TaskEmailDue(
            **self.model_dump(exclude={"result", "items"}),
            result=(
                None
                if self.result is None
                else ExpertTaskResult.model_validate_json(self.result)
            ),
            items=_KEYS.validate_json(self.items),
        )
