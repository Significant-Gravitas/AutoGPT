"""Idle instructions: what an expert does when it has nothing else to do.

An owner gives an expert a prompt, one of its installed workflows, or both, plus how
long the expert has to sit quiet before it runs and an optional cooldown. When
the expert has been quiet that long, the scheduler's idle sweep starts it as a
single turn in a fresh chat (see ``backend/executor/idle_runs.py``).

This module is the record and the rules: who may touch it, and when it is due.
``is_due`` is a pure function so the timing rules are testable without a
database; the queries around it only gather the facts it needs.

Every read and write here filters on the owner (``userId``), so one account can
never see, set, pause or trigger another account's idle instructions. A foreign
expert and a missing one answer the same way.
"""

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from time import monotonic
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import prisma.enums
import prisma.errors
import prisma.models
import prisma.types
from pydantic import BaseModel, Field, model_validator

from backend.api.features.experts.live_workflows import RUNNABLE_WORKFLOWS
from backend.copilot.scheduled_chats.streaks import PAUSE_AFTER
from backend.data.db import query_raw_with_schema
from backend.data.expert_access import ExpertAccess, expert_access, owner_access_where

logger = logging.getLogger(__name__)

MIN_IDLE_MINUTES = 5
MAX_IDLE_MINUTES = 7 * 24 * 60
DEFAULT_IDLE_MINUTES = 60
MAX_COOLDOWN_MINUTES = 30 * 24 * 60
MAX_PROMPT_CHARS = 4000
_MINUTES_PER_DAY = 24 * 60

# A chat that says "running" and has not changed for this long is not trusted
# on its own word: a long command (a test suite, a build) leaves the chat
# quiet, but so does a turn that was lost without saying so. Past this the
# sweep asks the live turn registry before deciding (see ``stale_in_flight``).
BUSY_STALE_AFTER = timedelta(hours=6)

# A workflow run still queued or running this long after it was created is
# taken to be lost, so it cannot block idle runs for good.
RUN_STALE_AFTER = timedelta(days=1)

# Chats read per page when looking for chats that look stuck. It reads on until
# every one has been seen.
_STALE_PAGE = 100
# One sweep pass reads this many instructions per page, and at most this many
# pages before it gives the pages' runs a turn and picks up where it stopped.
_SWEEP_PAGE = 200
_SWEEP_PAGES_PER_PASS = 5
# Rows judged at once, each taking a few database round trips.
_JUDGE_BATCH = 5

SKIP_BUSY = "The expert was busy."
SKIP_BUDGET = "The expert's spend limit was reached."
SKIP_UNAVAILABLE = "The expert was paused or archived."
SKIP_USAGE = "Your usage limit was reached."
SKIP_PLAN = "Your plan doesn't cover new work."
SKIP_CONNECTION = "Your ChatGPT connection needs reconnecting."
SKIP_REFUSED = "The run could not be started."
SKIP_CUT_OFF = "The sweep ran out of time."
SKIP_ORGANIZATION = "The expert's organization no longer allows it to run."
SKIP_UNCHECKED = "The expert's organization could not be checked."
SKIP_NO_WORKFLOW = "The chosen workflow is no longer in your library."
SKIP_FAILING = f"Paused after {PAUSE_AFTER} runs in a row failed."


class IdleInstructionNotFoundError(Exception):
    """The expert has no idle instruction, or is not the caller's."""


class IdleInstructionInvalidError(ValueError):
    """The request names something the caller does not have."""


class IdleInstructionInput(BaseModel):
    """What the owner sets. At least one of ``prompt`` and ``workflow_id``."""

    prompt: str | None = Field(default=None, max_length=MAX_PROMPT_CHARS)
    # An ``ExpertWorkflow`` id: one of the workflows installed on this expert.
    workflow_id: str | None = None
    idle_minutes: int = Field(
        default=DEFAULT_IDLE_MINUTES, ge=MIN_IDLE_MINUTES, le=MAX_IDLE_MINUTES
    )
    # None: run once per quiet spell. Set: keep running while the expert stays
    # idle, at most once per this many minutes.
    cooldown_minutes: int | None = Field(
        default=None, ge=MIN_IDLE_MINUTES, le=MAX_COOLDOWN_MINUTES
    )
    # None leaves a saved instruction's pause as it is, so that an edit made
    # from an out-of-date page cannot lift one.
    paused: bool | None = None
    # Whether chats automation opened (routines, scheduled follow-ups) count as
    # the expert being active. The idle run's own chat never does.
    count_automation_activity: bool = False
    # When a run may start, in ``active_timezone``. Days are 0 (Monday) to 6
    # (Sunday); none means every day. The window is minutes after midnight and
    # may cross midnight; no window means all day.
    active_days: list[int] = Field(default_factory=list)
    active_start_minute: int | None = Field(default=None, ge=0, lt=_MINUTES_PER_DAY)
    active_end_minute: int | None = Field(default=None, ge=0, lt=_MINUTES_PER_DAY)
    active_timezone: str | None = None
    # Whether idle runs may use the owner's connected services: blocks, MCP,
    # the shell, chat posting and running workflows. Nobody watches an idle
    # run, so this is off until the owner turns it on.
    use_connected_services: bool = False

    @model_validator(mode="after")
    def _needs_something_to_run(self) -> "IdleInstructionInput":
        if self.prompt is not None:
            self.prompt = self.prompt.strip() or None
        if self.prompt is None and not self.workflow_id:
            raise ValueError("Give a prompt or pick an installed workflow.")
        if self.workflow_id and not self.use_connected_services:
            raise ValueError(
                "To run a workflow, allow idle runs to use your connected services."
            )
        return self

    @model_validator(mode="after")
    def _check_active_hours(self) -> "IdleInstructionInput":
        if any(d < 0 or d > 6 for d in self.active_days):
            raise ValueError("Active days are 0 (Monday) to 6 (Sunday).")
        self.active_days = sorted(set(self.active_days))
        if len(self.active_days) == 7:
            self.active_days = []  # every day is the same as no limit
        if (self.active_start_minute is None) != (self.active_end_minute is None):
            raise ValueError("Give both a start and an end time, or neither.")
        start, end = self.active_start_minute, self.active_end_minute
        if start is not None and start == end:
            raise ValueError("The start and end time must differ.")
        limited = bool(self.active_days) or self.active_start_minute is not None
        if limited and not self.active_timezone:
            raise ValueError("Pick a timezone for the active hours.")
        if self.active_timezone:
            try:
                ZoneInfo(self.active_timezone)
            except (ZoneInfoNotFoundError, ValueError, OSError):
                raise ValueError("That timezone is not recognised.")
        if not limited:
            self.active_timezone = None
        return self


class IdleInstruction(BaseModel):
    id: str
    expert_id: str
    prompt: str | None
    workflow_id: str | None
    workflow_name: str | None = None
    idle_minutes: int
    cooldown_minutes: int | None
    paused: bool
    count_automation_activity: bool
    active_days: list[int]
    active_start_minute: int | None
    active_end_minute: int | None
    active_timezone: str | None
    use_connected_services: bool
    # When it last ran, the chat it ran in (which holds what the expert did),
    # and why it last did not run.
    last_run_at: datetime | None
    last_run_session_id: str | None
    last_skip_reason: str | None
    created_at: datetime
    updated_at: datetime


class DueIdleInstruction(BaseModel):
    """What the sweep needs to start one run."""

    id: str
    user_id: str
    expert_id: str
    prompt: str | None
    workflow_name: str | None
    workflow_library_agent_id: str | None
    idle_minutes: int
    use_connected_services: bool = False
    # The value ``last_run_at`` had when this was judged due. Claiming compares
    # against it, so two sweeps that both saw the same row cannot both run it.
    observed_last_run_at: datetime | None
    # The row's revision when it was judged due. Editing the prompt, workflow,
    # threshold or hours changes it, so a claim on a stale snapshot is refused
    # and the next sweep judges the saved configuration.
    observed_updated_at: datetime
    # The installed workflow the sweep saw. Uninstalling it clears the column
    # without bumping ``updatedAt``, so the claim compares this too.
    observed_workflow_id: str | None = None
    # Chats that say a turn is queued or running but have been quiet for longer
    # than ``BUSY_STALE_AFTER``. Each is either a long command still going or a
    # lost turn; the run starter checks the live turn registry for each.
    stale_in_flight_session_ids: list[str] = []
    # The expert's organization, so the sweep can check that org's plan.
    organization_id: str | None = None
    team_id: str | None = None


class DueIdlePage(BaseModel):
    """One bounded read of the sweep: what is due on these rows, and where to
    resume. ``next_after_id`` is None once every instruction has been read."""

    due: list[DueIdleInstruction]
    next_after_id: str | None = None


def in_active_hours(
    now: datetime,
    days: list[int] | None,
    start_minute: int | None,
    end_minute: int | None,
    tz_name: str | None,
) -> bool:
    """Whether ``now`` falls in the owner's active hours.

    No days and no window means always. A window that crosses midnight (start
    after end) belongs to the day it starts on, so Friday 22:00 to 06:00 covers
    early Saturday. An unreadable timezone is treated as closed: better a run
    that waits than one at an hour the owner ruled out.
    """
    limited = bool(days) or start_minute is not None
    if not limited:
        return True
    if not tz_name:
        return False
    try:
        local = now.astimezone(ZoneInfo(tz_name))
    except (ZoneInfoNotFoundError, ValueError, OSError):
        return False
    minute = local.hour * 60 + local.minute
    weekday = local.weekday()
    if start_minute is not None and end_minute is not None:
        if start_minute < end_minute:
            if not start_minute <= minute < end_minute:
                return False
        elif minute < start_minute:
            if minute >= end_minute:
                return False
            weekday = (weekday - 1) % 7  # still the day the window opened
    return not days or weekday in days


def is_due(
    *,
    now: datetime,
    idle_minutes: int,
    cooldown_minutes: int | None,
    paused: bool,
    busy: bool,
    last_activity_at: datetime,
    last_run_at: datetime | None,
    active_days: list[int] | None = None,
    active_start_minute: int | None = None,
    active_end_minute: int | None = None,
    active_timezone: str | None = None,
) -> bool:
    """Whether an idle instruction should run now.

    Never while paused, while the expert is working, or outside the owner's
    active hours (see ``in_active_hours``). Not until the expert has been quiet
    for ``idle_minutes``. Then:

    * first run: go.
    * with a cooldown: run again once the cooldown since the last run has
      passed, for as long as the expert stays idle.
    * without one: run again only after the expert has been active again, so
      one quiet spell gets one run.
    """
    if paused or busy:
        return False
    if not in_active_hours(
        now, active_days, active_start_minute, active_end_minute, active_timezone
    ):
        return False
    if now - last_activity_at < timedelta(minutes=idle_minutes):
        return False
    if last_run_at is None:
        return True
    if cooldown_minutes is not None:
        return now - last_run_at >= timedelta(minutes=cooldown_minutes)
    return last_activity_at > last_run_at


def idle_turn_message(
    *,
    idle_minutes: int,
    prompt: str | None,
    workflow_name: str | None,
    workflow_library_agent_id: str | None,
) -> str:
    """The message an idle run starts with. It says plainly that it is an idle
    run, so the expert tells the owner so and does not treat the text as the
    owner talking to it."""
    lines = [
        "This is an automatic idle run, not a message from the owner. "
        f"You have had nothing to do for about {idle_minutes} minutes, so you "
        "are running your idle instructions. Start your reply by saying this "
        "was an idle run, then do the work and report briefly what you did."
    ]
    label = workflow_name or "the workflow"
    run_workflow = (
        f'Run your installed workflow "{label}" '
        f"(library agent id {workflow_library_agent_id})"
    )
    if prompt and workflow_library_agent_id:
        # Both set: the order is fixed, workflow first, then the prompt acts on
        # what it produced.
        lines.append(
            f"Do these in order. Step 1: {run_workflow} and wait for it to "
            "finish. Step 2: carry out the idle instructions below, using the "
            "workflow's result where they refer to it. Then report briefly "
            f"what each step did.\n\nIdle instructions:\n{prompt}"
        )
    elif prompt:
        lines.append(f"Idle instructions:\n{prompt}")
    elif workflow_library_agent_id:
        lines.append(f"{run_workflow}, wait for it to finish and report what it did.")
    return "\n\n".join(lines)


def _live_workflow(
    workflow: prisma.models.ExpertWorkflow | None,
) -> prisma.models.ExpertWorkflow | None:
    """The workflow row when it has a library agent that still exists, else None."""
    if workflow is None or workflow.libraryAgentId is None:
        return None
    agent = workflow.LibraryAgent
    if agent is None or agent.isDeleted:
        return None
    return workflow


def _workflow_name(workflow: prisma.models.ExpertWorkflow) -> str | None:
    if workflow.StoreListingVersion is not None:
        return workflow.StoreListingVersion.name
    if workflow.LibraryAgent is not None:
        return workflow.LibraryAgent.name
    return None


def _to_model(row: prisma.models.ExpertIdleInstruction) -> IdleInstruction:
    # A workflow gone from the library reads as none, so the owner can save the
    # form again instead of sending back an id the save refuses.
    workflow = _live_workflow(row.Workflow)
    return IdleInstruction(
        id=row.id,
        expert_id=row.expertId,
        prompt=row.prompt,
        workflow_id=workflow.id if workflow else None,
        workflow_name=_workflow_name(workflow) if workflow else None,
        idle_minutes=row.idleMinutes,
        cooldown_minutes=row.cooldownMinutes,
        paused=row.pausedAt is not None,
        count_automation_activity=row.countAutomationActivity,
        active_days=list(row.activeDays or []),
        active_start_minute=row.activeStartMinute,
        active_end_minute=row.activeEndMinute,
        active_timezone=row.activeTimezone,
        use_connected_services=row.useConnectedServices,
        last_run_at=row.lastRunAt,
        last_run_session_id=row.lastRunSessionId,
        last_skip_reason=row.lastSkipReason,
        created_at=row.createdAt,
        updated_at=row.updatedAt,
    )


_INCLUDE: prisma.types.ExpertIdleInstructionInclude = {
    "Workflow": {"include": {"LibraryAgent": True, "StoreListingVersion": True}}
}


async def _require_owned_expert(user_id: str, expert_id: str) -> None:
    expert = await prisma.models.Expert.prisma().find_first(
        where={"id": expert_id, **owner_access_where(user_id)}
    )
    if expert is None:
        raise IdleInstructionNotFoundError(expert_id)


async def get_idle_instruction(user_id: str, expert_id: str) -> IdleInstruction | None:
    row = await prisma.models.ExpertIdleInstruction.prisma().find_first(
        where={"expertId": expert_id, "userId": user_id}, include=_INCLUDE
    )
    return _to_model(row) if row else None


async def has_unpaused_idle_instruction(user_id: str, expert_id: str) -> bool:
    """Whether the sweep could start a run for this expert."""
    return (
        await prisma.models.ExpertIdleInstruction.prisma().count(
            where={"expertId": expert_id, "userId": user_id, "pausedAt": None}
        )
        > 0
    )


async def set_idle_instruction(
    user_id: str, expert_id: str, data: IdleInstructionInput
) -> IdleInstruction:
    """Create the expert's idle instruction, or replace it.

    Editing leaves when it last ran alone, so changing the wording does not
    make it run again straight away.
    """
    await _require_owned_expert(user_id, expert_id)
    if data.workflow_id is not None:
        workflow = await prisma.models.ExpertWorkflow.prisma().find_first(
            where={
                "id": data.workflow_id,
                "expertId": expert_id,
                **RUNNABLE_WORKFLOWS,
            }
        )
        if workflow is None:
            raise IdleInstructionInvalidError(
                "That workflow is not installed on this expert."
            )
    fields: prisma.types.ExpertIdleInstructionUpdateManyMutationInput = {
        "useConnectedServices": data.use_connected_services,
        "prompt": data.prompt,
        "idleMinutes": data.idle_minutes,
        "cooldownMinutes": data.cooldown_minutes,
        "countAutomationActivity": data.count_automation_activity,
        "activeDays": data.active_days,
        "activeStartMinute": data.active_start_minute,
        "activeEndMinute": data.active_end_minute,
        "activeTimezone": data.active_timezone,
        # A saved edit may be the fix, so failures are counted afresh.
        "failureStreak": 0,
    }
    if data.paused is not None:
        fields["pausedAt"] = datetime.now(timezone.utc) if data.paused else None
    create: prisma.types.ExpertIdleInstructionCreateInput = {
        **fields,
        "expertId": expert_id,
        "userId": user_id,
        "workflowId": data.workflow_id,
    }
    update: prisma.types.ExpertIdleInstructionUpdateInput = {
        **fields,
        "Workflow": (
            {"connect": {"id": data.workflow_id}}
            if data.workflow_id
            else {"disconnect": True}
        ),
    }
    table = prisma.models.ExpertIdleInstruction.prisma()
    try:
        row = await table.upsert(
            where={"expertId": expert_id},
            data={"create": create, "update": update},
            include=_INCLUDE,
        )
    except prisma.errors.UniqueViolationError:
        # With a relation included, Prisma upserts by reading then writing, so
        # another first save can create the row in between.
        row = await table.update(
            where={"expertId": expert_id},
            data=update,
            include=_INCLUDE,
        )
    assert row is not None
    return _to_model(row)


async def set_idle_paused(
    user_id: str, expert_id: str, *, paused: bool
) -> IdleInstruction:
    table = prisma.models.ExpertIdleInstruction.prisma()
    existing = await table.find_first(where={"expertId": expert_id, "userId": user_id})
    if existing is None:
        raise IdleInstructionNotFoundError(expert_id)
    row = await table.update(
        where={"id": existing.id},
        data=(
            {"pausedAt": datetime.now(timezone.utc)}
            if paused
            else {"pausedAt": None, "failureStreak": 0, "lastSkipReason": None}
        ),
        include=_INCLUDE,
    )
    assert row is not None
    return _to_model(row)


async def delete_idle_instruction(user_id: str, expert_id: str) -> None:
    deleted = await prisma.models.ExpertIdleInstruction.prisma().delete_many(
        where={"expertId": expert_id, "userId": user_id}
    )
    if deleted == 0:
        raise IdleInstructionNotFoundError(expert_id)


class _LastActivity(BaseModel):
    lastActivity: datetime | None


# The newer of two things: the latest change to a counted chat, and the owner's
# latest message in any chat of the expert, so that talking in a chat automation
# opened (an idle run's, a routine's) counts. One query whatever the number of
# chats. $1 owner, $2 expert, $3 chats left out, $4 count automation chats.
# An automation chat that another chat or a workflow opened never counts: an idle
# run opens those (subtasks, AutoPilot blocks), and would start the next one.
# Nor does a chat last spoken to by an automation chat, such as work an idle run
# delegated; work handed over from a chat the owner drives does count. Nor one
# whose newest message the server posted (a result card, a budget notice), which
# moved ``updatedAt`` with nobody using it.
#
# Both halves stop early, as the sweep asks this every minute: the first walks
# chats newest first and takes the first that counts, the second takes only the
# owner's newest message of each chat.
_LAST_ACTIVITY_SQL = """
SELECT GREATEST(
    (SELECT s."updatedAt" FROM {schema_prefix}"ChatSession" s
      WHERE s."userId" = $1 AND s."expertId" = $2 AND s."archivedAt" IS NULL
        AND NOT (s."id" = ANY($3::text[]))
        AND (s."metadata"->>'origin' IS DISTINCT FROM 'automation'
          OR ($4::boolean
            AND s."metadata"->>'delegated_by_session_id' IS NULL
            AND s."metadata"->>'for_workflow' IS DISTINCT FROM 'true'))
        AND NOT EXISTS (
          SELECT 1 FROM {schema_prefix}"ChatSession" sender
          WHERE sender."userId" = $1
            AND sender."metadata"->>'origin' = 'automation'
            AND sender."id" = (
              SELECT m."metadata"->>'from_session_id'
              FROM {schema_prefix}"ChatMessage" m
              WHERE m."sessionId" = s."id" AND m."role" = 'user'
                AND (m."authorUserId" IS NOT NULL
                  OR m."metadata"->>'from_session_id' IS NOT NULL)
              ORDER BY m."sequence" DESC LIMIT 1))
        AND NOT EXISTS (
          SELECT 1 FROM (
            SELECT m."metadata" FROM {schema_prefix}"ChatMessage" m
            WHERE m."sessionId" = s."id"
            ORDER BY m."sequence" DESC LIMIT 1) newest
          WHERE newest."metadata"->>'server_post' = 'true')
      ORDER BY s."updatedAt" DESC LIMIT 1),
    (SELECT MAX(said."createdAt") FROM {schema_prefix}"ChatSession" s
      CROSS JOIN LATERAL (
        SELECT m."createdAt" FROM {schema_prefix}"ChatMessage" m
        WHERE m."sessionId" = s."id" AND m."role" = 'user'
          AND m."authorUserId" = $1
        ORDER BY m."sequence" DESC LIMIT 1
      ) said
      WHERE s."userId" = $1 AND s."expertId" = $2 AND s."archivedAt" IS NULL)
) AS "lastActivity"
"""


async def expert_activity(
    user_id: str,
    expert_id: str,
    *,
    now: datetime,
    floor: datetime,
    count_automation: bool = False,
    exclude_session_id: str | None = None,
    exclude_session_ids: tuple[str, ...] = (),
) -> tuple[datetime, bool]:
    """``(last_activity_at, busy)`` for an expert.

    Busy is ``expert_is_busy``. Last activity is when the expert was last
    used: the latest change to a chat someone is using, or the owner's latest
    message in any of its chats. Chats that automation opened (routines,
    scheduled follow-ups, earlier idle runs) do not count by themselves, or an
    idle run would make the expert look active and push its own next run back.
    ``count_automation`` lets the owner count them anyway; the chat of the
    latest idle run (``exclude_session_id``) counts only for what the owner
    said in it. ``floor`` (when the expert was hired) stands in when there is
    nothing later.
    """
    busy = await expert_is_busy(user_id, expert_id, now=now)
    left_out = [*exclude_session_ids, exclude_session_id]
    rows = await query_raw_with_schema(
        _LAST_ACTIVITY_SQL,
        user_id,
        expert_id,
        [session_id for session_id in left_out if session_id is not None],
        count_automation,
        model=_LastActivity,
    )
    last = rows[0].lastActivity
    if last is None:
        return floor, busy
    if last.tzinfo is None:
        last = last.replace(tzinfo=timezone.utc)
    return max(last, floor), busy


async def expert_is_busy(
    user_id: str,
    expert_id: str,
    *,
    now: datetime,
    exclude_session_id: str | None = None,
) -> bool:
    """Whether this expert is working right now: a chat of it has a turn queued
    or running, or one of its workflow runs is (one an idle turn started and
    left running included, so runs do not stack). The sweep asks again just
    before it claims a run, because a turn can start after the list of due
    instructions was read. ``exclude_session_id`` leaves out the idle chat
    being admitted, which is not busy until that admit."""
    where: dict[str, Any] = {
        "userId": user_id,
        "expertId": expert_id,
        "archivedAt": None,
        "chatStatus": {
            "in": [
                prisma.enums.ChatSessionStatus.queued,
                prisma.enums.ChatSessionStatus.running,
            ]
        },
        "updatedAt": {"gte": now - BUSY_STALE_AFTER},
    }
    if exclude_session_id is not None:
        where["id"] = {"not": exclude_session_id}
    if await prisma.models.ChatSession.prisma().count(where=where) > 0:
        return True
    runs = await prisma.models.AgentGraphExecution.prisma().count(
        where={
            "userId": user_id,
            "expertId": expert_id,
            "isDeleted": False,
            "executionStatus": {
                "in": [
                    prisma.enums.AgentExecutionStatus.QUEUED,
                    prisma.enums.AgentExecutionStatus.RUNNING,
                ]
            },
            "createdAt": {"gte": now - RUN_STALE_AFTER},
        }
    )
    return runs > 0


async def stale_in_flight(user_id: str, expert_id: str, *, now: datetime) -> list[str]:
    """Chats of this expert that still say a turn is queued or running but have
    not changed for ``BUSY_STALE_AFTER``. They do not make the expert busy by
    themselves, but a live turn among them must still block an idle run."""
    ids: list[str] = []
    cursor: str | None = None
    while True:
        paging: dict[str, Any] = {"cursor": {"id": cursor}, "skip": 1} if cursor else {}
        rows = await prisma.models.ChatSession.prisma().find_many(
            where={
                "userId": user_id,
                "expertId": expert_id,
                "archivedAt": None,
                "chatStatus": {
                    "in": [
                        prisma.enums.ChatSessionStatus.queued,
                        prisma.enums.ChatSessionStatus.running,
                    ]
                },
                "updatedAt": {"lt": now - BUSY_STALE_AFTER},
            },
            order={"id": "asc"},
            take=_STALE_PAGE,
            **paging,
        )
        ids.extend(row.id for row in rows)
        if len(rows) < _STALE_PAGE:
            # Every one is returned: a limit here would let a live turn among
            # the ones left out go unnoticed.
            return ids
        cursor = rows[-1].id


async def list_due_idle_instructions(
    now: datetime | None = None,
    after_id: str | None = None,
    *,
    budget_seconds: float | None = None,
) -> DueIdlePage:
    """Idle instructions that should run now, across all owners.

    Reads a bounded number of instructions in id order, starting after
    ``after_id``, and says where to resume (``next_after_id``), so a sweep that
    runs out of time carries on from there instead of rereading a prefix that
    is never due.

    Only called by the scheduler's sweep. Archived, paused-schedule and template
    experts are left out here; the spend limit and the owner's usage are
    checked by the sweep when it starts a run, because they can change between
    this read and the start.
    """
    now = now or datetime.now(timezone.utc)
    # A length of time, not a clock reading: this runs in the database manager,
    # whose monotonic clock is unrelated to the scheduler's.
    deadline = None if budget_seconds is None else monotonic() + budget_seconds
    due: list[DueIdleInstruction] = []
    cursor = after_id
    next_after_id: str | None = None
    for _ in range(_SWEEP_PAGES_PER_PASS):
        paging: dict[str, Any] = {"cursor": {"id": cursor}, "skip": 1} if cursor else {}
        rows = await prisma.models.ExpertIdleInstruction.prisma().find_many(
            where={
                "pausedAt": None,
                "OR": [{"prompt": {"not": None}}, {"workflowId": {"not": None}}],
                "Expert": {
                    "is": {
                        "isArchived": False,
                        "isTemplate": False,
                        "schedulesPausedAt": None,
                    }
                },
            },
            include={
                "Expert": True,
                "Workflow": {
                    "include": {"LibraryAgent": True, "StoreListingVersion": True}
                },
            },
            order={"id": "asc"},
            take=_SWEEP_PAGE,
            **paging,
        )
        for start in range(0, len(rows), _JUDGE_BATCH):
            if deadline is not None and monotonic() >= deadline:
                # Resume after the last row this pass finished judging.
                return DueIdlePage(due=due, next_after_id=cursor)
            batch = rows[start : start + _JUDGE_BATCH]
            judged = await asyncio.gather(
                *(_due_instruction(row, now) for row in batch)
            )
            due.extend(item for item in judged if item is not None)
            cursor = batch[-1].id
        if len(rows) < _SWEEP_PAGE:
            return DueIdlePage(due=due)
        cursor = rows[-1].id
        next_after_id = cursor
    return DueIdlePage(due=due, next_after_id=next_after_id)


async def _due_instruction(
    row: prisma.models.ExpertIdleInstruction, now: datetime
) -> DueIdleInstruction | None:
    """The due run for one listed row, or None when it should not start."""
    expert = row.Expert
    if expert is None or expert_access(row.userId, expert) is not ExpertAccess.OWNER:
        # The row's owner is not the expert's owner: never run it.
        return None
    # The cheap tests first: the chat scan below is the costly part.
    if not in_active_hours(
        now,
        list(row.activeDays or []),
        row.activeStartMinute,
        row.activeEndMinute,
        row.activeTimezone,
    ):
        return None
    if (
        row.cooldownMinutes is not None
        and row.lastRunAt is not None
        and now - row.lastRunAt < timedelta(minutes=row.cooldownMinutes)
    ):
        return None
    last_activity, busy = await expert_activity(
        row.userId,
        row.expertId,
        now=now,
        floor=expert.createdAt,
        count_automation=row.countAutomationActivity,
        exclude_session_id=row.lastRunSessionId,
    )
    if not is_due(
        now=now,
        idle_minutes=row.idleMinutes,
        cooldown_minutes=row.cooldownMinutes,
        paused=False,
        busy=busy,
        last_activity_at=last_activity,
        last_run_at=row.lastRunAt,
        active_days=list(row.activeDays or []),
        active_start_minute=row.activeStartMinute,
        active_end_minute=row.activeEndMinute,
        active_timezone=row.activeTimezone,
    ):
        return None
    workflow = _live_workflow(row.Workflow)
    if not row.prompt and workflow is None:
        # Nothing left to send: a workflow gone from the library, no prompt.
        if row.lastSkipReason != SKIP_NO_WORKFLOW:
            await record_idle_skip(row.id, SKIP_NO_WORKFLOW)
        return None
    return DueIdleInstruction(
        id=row.id,
        user_id=row.userId,
        expert_id=row.expertId,
        prompt=row.prompt,
        workflow_name=_workflow_name(workflow) if workflow else None,
        workflow_library_agent_id=workflow.libraryAgentId if workflow else None,
        idle_minutes=row.idleMinutes,
        use_connected_services=row.useConnectedServices,
        observed_last_run_at=row.lastRunAt,
        observed_updated_at=row.updatedAt,
        observed_workflow_id=row.workflowId,
        stale_in_flight_session_ids=await stale_in_flight(
            row.userId, row.expertId, now=now
        ),
        organization_id=expert.organizationId,
        team_id=expert.teamId,
    )


async def claim_idle_instruction(
    instruction_id: str,
    observed_last_run_at: datetime | None,
    now: datetime,
    observed_updated_at: datetime,
    observed_workflow_id: str | None = None,
) -> bool:
    """Take the right to run this instruction now.

    A compare-and-set on ``lastRunAt``, the row's revision, and the workflow
    the sweep saw: it succeeds only if the row still says what the sweep saw,
    so overlapping sweeps (two scheduler processes, a slow tick) start one run
    between them, an owner's edit made meanwhile means the saved configuration
    is judged afresh, a pause that landed meanwhile wins, and an uninstall that
    cleared ``workflowId`` without bumping the revision is refused.
    """
    claimed = await prisma.models.ExpertIdleInstruction.prisma().update_many(
        where={
            "id": instruction_id,
            "pausedAt": None,
            "lastRunAt": observed_last_run_at,
            "updatedAt": observed_updated_at,
            "workflowId": observed_workflow_id,
        },
        data={"lastRunAt": now, "lastSkipReason": None},
    )
    return claimed == 1


async def instruction_still_due(
    instruction_id: str,
    user_id: str,
    expert_id: str,
    observed_last_run_at: datetime | None,
    now: datetime | None = None,
    current_session_id: str | None = None,
) -> bool:
    """Whether this instruction is still due, judged at ``now``.

    Admission calls this under the expert lock. The claim has already written
    ``lastRunAt``, so the check uses the value the sweep saw, not the claim.
    """
    now = now or datetime.now(timezone.utc)
    row = await prisma.models.ExpertIdleInstruction.prisma().find_unique(
        where={"id": instruction_id},
        include={"Expert": True},
    )
    if (
        row is None
        or row.userId != user_id
        or row.expertId != expert_id
        or row.pausedAt is not None
        or row.Expert is None
    ):
        return False
    last_activity, busy = await expert_activity(
        user_id,
        expert_id,
        now=now,
        floor=row.Expert.createdAt,
        count_automation=row.countAutomationActivity,
        exclude_session_id=row.lastRunSessionId,
        exclude_session_ids=(current_session_id,) if current_session_id else (),
    )
    return is_due(
        now=now,
        idle_minutes=row.idleMinutes,
        cooldown_minutes=row.cooldownMinutes,
        paused=False,
        busy=busy,
        last_activity_at=last_activity,
        last_run_at=observed_last_run_at,
        active_days=list(row.activeDays or []),
        active_start_minute=row.activeStartMinute,
        active_end_minute=row.activeEndMinute,
        active_timezone=row.activeTimezone,
    )


async def record_idle_run_session(instruction_id: str, session_id: str) -> None:
    """Remember the chat a run started in, so the owner can open what it did."""
    await prisma.models.ExpertIdleInstruction.prisma().update_many(
        where={"id": instruction_id}, data={"lastRunSessionId": session_id}
    )


async def record_idle_skip(instruction_id: str, reason: str) -> None:
    """Say why a due run did not happen, before it was claimed. The row's
    ``lastRunAt`` is not touched: it may already belong to another sweep's run."""
    await prisma.models.ExpertIdleInstruction.prisma().update_many(
        where={"id": instruction_id}, data={"lastSkipReason": reason}
    )


async def record_idle_run_outcome(
    instruction_id: str, user_id: str, *, failed: bool
) -> None:
    """Count how an idle turn ended. ``PAUSE_AFTER`` failures in a row pause the
    instruction, as they do a routine: it has no scheduler job to stop, and
    would otherwise start a billed turn every cooldown."""
    table = prisma.models.ExpertIdleInstruction.prisma()
    where: prisma.types.ExpertIdleInstructionWhereInput = {
        "id": instruction_id,
        "userId": user_id,
    }
    if not failed:
        await table.update_many(where=where, data={"failureStreak": 0})
        return
    await table.update_many(where=where, data={"failureStreak": {"increment": 1}})
    await table.update_many(
        where={**where, "pausedAt": None, "failureStreak": {"gte": PAUSE_AFTER}},
        data={"pausedAt": datetime.now(timezone.utc), "lastSkipReason": SKIP_FAILING},
    )


async def release_idle_claim(
    instruction_id: str,
    claimed_at: datetime,
    observed_last_run_at: datetime | None,
    reason: str,
) -> bool:
    """Give back a claim whose run did not start, and say why, so the refused
    run does not start the cooldown. Only a row still carrying this claim's
    ``lastRunAt`` is restored: if another sweep has claimed it since, its
    timestamp is left alone."""
    released = await prisma.models.ExpertIdleInstruction.prisma().update_many(
        where={"id": instruction_id, "lastRunAt": claimed_at},
        data={"lastSkipReason": reason, "lastRunAt": observed_last_run_at},
    )
    return released == 1
