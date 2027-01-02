"""Handing on a routine of a team's expert: whoever is responsible for it asks one
colleague who manages the team's experts, and it is theirs once they agree.

Until then nothing about the routine changes: it runs for the one who asked. Agreeing
is switching it on (`switch_team_routine_on`) with the question's id.

A question, and what became of it, are entries of the audit log, under the routine's id
and a type of their own, so one read through its index finds the newest entry of each of
many routines. That one says it all. A question is open as long as the routine is the
one it was asked about: the same version, and on since the same moment. So it ends by
itself when the routine changes, goes off or gets somebody else. `end_question` is for a
change that could be undone later. Each entry is written with the routine's row locked,
and is later than the last.

Only the one who asked and the one who is asked are told.
"""

import asyncio
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Literal

import prisma.models
from prisma import Prisma
from pydantic import BaseModel

from backend.api.features.experts.routine_responsibility import Managers
from backend.api.features.experts.team_expert_models import (
    TeamExpertRoutine,
    TeamRoutineHandOver,
    TeamRoutineTaker,
    TeamRoutineTakers,
)
from backend.api.features.experts.team_expert_writes import (
    ROLE_REFUSES,
    ROUTINE_NOT_FOUND,
    TeamExpertChange,
    changing_team_experts,
    locked_routine,
)
from backend.api.features.experts.team_experts import team_standing
from backend.data.db import query_raw_with_schema
from backend.data.expert_access import (
    ExpertAccess,
    standings_of_team_members,
    team_expert_standing,
    team_experts_where,
)
from backend.util.exceptions import (
    NotAuthorizedError,
    RoutineChangedError,
    RoutineNotFoundError,
)
from backend.util.json import SafeJson

# `AuditLog.entityType` of these entries; `entityId` is the routine's. Erasing an
# account looks for it too (`backend.data.account_erasure.database`).
HAND_OVER = "TeamRoutineHandOver"

Step = Literal[
    "TEAM_ROUTINE_HAND_OVER_ASKED",
    "TEAM_ROUTINE_HAND_OVER_TAKEN_BACK",
    "TEAM_ROUTINE_HAND_OVER_DECLINED",
    "TEAM_ROUTINE_HAND_OVER_AGREED",
    "TEAM_ROUTINE_HAND_OVER_ENDED",
]
ASKED: Step = "TEAM_ROUTINE_HAND_OVER_ASKED"
TAKEN_BACK: Step = "TEAM_ROUTINE_HAND_OVER_TAKEN_BACK"
DECLINED: Step = "TEAM_ROUTINE_HAND_OVER_DECLINED"
AGREED: Step = "TEAM_ROUTINE_HAND_OVER_AGREED"
ENDED: Step = "TEAM_ROUTINE_HAND_OVER_ENDED"

YOURS_ALREADY = "You're responsible for it already."
CANT_TAKE_IT = "They can't take it over. Only people who manage the team's experts can."


class _Entry(BaseModel):
    """What was last said about handing a routine on."""

    routine_id: str
    step: Step
    # Who asked, took it back, said no or agreed.
    actor_user_id: str
    at: datetime
    # The question's own id, which every answer to it names.
    hand_over_id: str
    # The routine is on since then, or it is another matter.
    on_since: str | None
    # Of a question alone. Nobody once their account is erased.
    asked_user_id: str | None = None
    version: str | None = None

    def is_open_for(self, row: prisma.models.ExpertRoutine) -> bool:
        """Whether it is a question that *row* still is as it was asked about."""
        routine = TeamExpertRoutine.of(row)
        return (
            self.step == ASKED
            and routine.enabled
            and self.version == routine.version
            and self.on_since == _on_since(row)
        )

    def told(self, state: Literal["open", "declined", "cannot"]) -> TeamRoutineHandOver:
        return TeamRoutineHandOver(
            id=self.hand_over_id,
            state=state,
            asked_user_id=(
                self.actor_user_id if state == "declined" else self.asked_user_id
            ),
            at=self.at,
        )


async def list_takers(
    user_id: str, organization_id: str, team_id: str, expert_id: str, routine_id: str
) -> TeamRoutineTakers:
    """Who *user_id* can ask to take the routine over: everybody else who manages the
    team's experts.

    Raises:
        NotFoundError, NotAuthorizedError: as `ask_to_take_over`.
    """
    standing = await team_standing(user_id, organization_id, team_id)
    if not standing.may_manage:
        raise NotAuthorizedError(ROLE_REFUSES)
    its = {"id": expert_id, **team_experts_where(standing), "isArchived": False}
    routine = await prisma.models.ExpertRoutine.prisma().find_first(
        where={"id": routine_id, "Expert": {"is": its}}
    )
    if routine is None:
        raise RoutineNotFoundError(ROUTINE_NOT_FOUND)
    members = await standings_of_team_members(organization_id, team_id)
    return TeamRoutineTakers(
        people=[
            TeamRoutineTaker(
                user_id=each,
                is_team_admin=theirs.access is ExpertAccess.TEAM_ADMIN,
            )
            for each, theirs in sorted(members.items())
            if theirs.may_manage and each != user_id
        ]
    )


async def ask_to_take_over(
    user_id: str,
    organization_id: str,
    team_id: str,
    expert_id: str,
    routine_id: str,
    asked_user_id: str,
    version: str | None = None,
) -> TeamExpertRoutine:
    """Ask *asked_user_id* to become responsible for the routine in the place of
    *user_id*. *version* is the one they were shown. There is one question at a time,
    and the same one sent again changes nothing.

    Raises:
        RoutineChangedError: it isn't that version any more, it is off, *user_id* isn't
            responsible for it, or somebody else is asked.
        NotFoundError: no such team, expert or routine, or *user_id* may not see it.
        NotAuthorizedError: they may not manage the team's experts.
        ValueError: the colleague can't take it over.
    """
    if asked_user_id == user_id:
        raise ValueError(YOURS_ALREADY)
    async with changing_team_experts(user_id, organization_id, team_id) as change:
        row = await locked_routine(change, expert_id, routine_id)
        routine = TeamExpertRoutine.of(row)
        # Nobody is responsible for one that is off.
        if (
            version not in (None, routine.version)
            or routine.responsible_user_id != user_id
        ):
            raise RoutineChangedError()
        last = await _last(change.tx, routine_id)
        if last is not None and last.is_open_for(row):
            if last.asked_user_id == asked_user_id:
                return routine.model_copy(update={"hand_over": last.told("open")})
            if await _manages(change, last.asked_user_id):
                raise RoutineChangedError()
        if not await _manages(change, asked_user_id):
            raise ValueError(CANT_TAKE_IT)
        asked = {"askedUserId": asked_user_id, "version": routine.version}
        await _write(change, row, ASKED, last, asked)
        [question] = await _newest(change.tx, [routine_id])
    return routine.model_copy(update={"hand_over": question.told("open")})


async def take_question_back(
    user_id: str,
    organization_id: str,
    team_id: str,
    expert_id: str,
    routine_id: str,
    hand_over_id: str,
) -> TeamExpertRoutine:
    """End the question *user_id* asked. The same again changes nothing.

    Raises:
        RoutineChangedError: no such question of theirs is open.
        NotFoundError, NotAuthorizedError: as `ask_to_take_over`.
    """
    async with changing_team_experts(user_id, organization_id, team_id) as change:
        row = await locked_routine(change, expert_id, routine_id)
        last = await _named(change, hand_over_id, row)
        if last.actor_user_id != user_id:
            raise RoutineChangedError()
        if last.step != TAKEN_BACK:
            if not last.is_open_for(row):
                raise RoutineChangedError()
            await _answer(change, row, TAKEN_BACK, last)
    return TeamExpertRoutine.of(row)


async def decline_to_take_over(
    user_id: str,
    organization_id: str,
    team_id: str,
    expert_id: str,
    routine_id: str,
    hand_over_id: str,
) -> TeamExpertRoutine:
    """Say no to the question *user_id* is asked. The same again changes nothing.

    Raises:
        RoutineChangedError: no such question to them is open.
        NotFoundError, NotAuthorizedError: as `ask_to_take_over`.
    """
    async with changing_team_experts(user_id, organization_id, team_id) as change:
        row = await locked_routine(change, expert_id, routine_id)
        last = await _named(change, hand_over_id, row)
        if (last.step, last.actor_user_id) != (DECLINED, user_id):
            if not last.is_open_for(row) or last.asked_user_id != user_id:
                raise RoutineChangedError()
            await _answer(change, row, DECLINED, last)
    return TeamExpertRoutine.of(row)


async def agree_to_take_over(
    change: TeamExpertChange, row: prisma.models.ExpertRoutine, hand_over_id: str
) -> None:
    """Just before the caller is made responsible for *row*, which is locked: that they
    are still asked to, by somebody who may still ask.

    Raises:
        RoutineChangedError: the question was taken back, or is over otherwise.
    """
    last = await _named(change, hand_over_id, row)
    if (
        not last.is_open_for(row)
        or last.asked_user_id != change.user_id
        # A change to anybody's role in the organization or the team waits for this
        # transaction, not only one to the caller's: it takes the exclusive side of
        # locks that `lock_live_scope_shared` holds.
        or not await _manages(change, last.actor_user_id)
    ):
        raise RoutineChangedError()
    await _answer(change, row, AGREED, last)


async def end_question(
    change: TeamExpertChange,
    before: prisma.models.ExpertRoutine,
    after: prisma.models.ExpertRoutine,
) -> None:
    """After a change to the locked routine, so that changing it back doesn't ask again.
    A no goes too when somebody else has become responsible."""
    last = await _last(change.tx, after.id)
    if last is None:
        return
    moved = before.responsibleUserId != after.responsibleUserId
    if last.step == ASKED or (last.step == DECLINED and moved):
        await _answer(change, after, ENDED, last)


async def hand_overs_told_to(
    user_id: str,
    organization_id: str,
    team_id: str,
    rows: Sequence[prisma.models.ExpertRoutine],
) -> dict[str, TeamRoutineHandOver]:
    """What *user_id*, who manages the team's experts, is told about handing on *rows*,
    routines of those, by the routine's id."""
    told: dict[str, TeamRoutineHandOver] = {}
    managers = Managers(organization_id)
    for row, last in await _said_about(rows):
        mine = row.responsibleUserId == user_id
        if mine and last.step == DECLINED and last.on_since == _on_since(row):
            told[row.id] = last.told("declined")
        elif last.is_open_for(row) and (mine or last.asked_user_id == user_id):
            if (
                last.asked_user_id is not None
                and await managers.has(last.asked_user_id, team_id)
                and await managers.has(last.actor_user_id, team_id)
            ):
                told[row.id] = last.told("open")
            elif mine:
                told[row.id] = last.told("cannot")
    return told


async def asked_to_take_over(
    user_id: str,
    organization_id: str,
    rows: Sequence[tuple[prisma.models.ExpertRoutine, str]],
) -> dict[str, TeamRoutineHandOver]:
    """The open questions to *user_id* about *rows*, each a routine and its team, whose
    experts they manage, by the routine's id."""
    team_of = {row.id: team_id for row, team_id in rows}
    managers = Managers(organization_id)
    asked = [
        last
        for row, last in await _said_about([row for row, _ in rows])
        if last.asked_user_id == user_id and last.is_open_for(row)
    ]
    may_ask = await asyncio.gather(
        *(managers.has(last.actor_user_id, team_of[last.routine_id]) for last in asked)
    )
    return {
        last.routine_id: last.told("open") for last, may in zip(asked, may_ask) if may
    }


async def _manages(change: TeamExpertChange, user_id: str | None) -> bool:
    """Whether they manage the team's experts, as it stays until the change is done."""
    if user_id is None:
        return False
    standing = await team_expert_standing(
        user_id, change.standing.organization_id, change.standing.team_id, change.tx
    )
    return standing is not None and standing.may_manage


def _on_since(row: prisma.models.ExpertRoutine) -> str | None:
    return row.enabledAt.isoformat() if row.enabledAt else None


async def _said_about(
    rows: Sequence[prisma.models.ExpertRoutine],
) -> list[tuple[prisma.models.ExpertRoutine, _Entry]]:
    """Each of *rows* that is on, with the last that was said about handing it on."""
    on = {row.id: row for row in rows if TeamExpertRoutine.of(row).enabled}
    return [(on[last.routine_id], last) for last in await _newest(None, list(on))]


async def _named(
    change: TeamExpertChange, hand_over_id: str, row: prisma.models.ExpertRoutine
) -> _Entry:
    last = await _last(change.tx, row.id)
    if last is None or last.hand_over_id != hand_over_id:
        raise RoutineChangedError()
    return last


async def _last(client: Prisma, routine_id: str) -> _Entry | None:
    newest = await _newest(client, [routine_id])
    return newest[0] if newest else None


async def _newest(client: Prisma | None, routine_ids: list[str]) -> list[_Entry]:
    """The newest entry of each routine that has one, through the index on the entries'
    type and id."""
    if not routine_ids:
        return []
    return await query_raw_with_schema(
        """
        SELECT DISTINCT ON ("entityId")
               "entityId" AS routine_id,
               "action" AS step,
               "actorUserId" AS actor_user_id,
               "createdAt" AS at,
               COALESCE("afterJson"->>'handOverId', "id") AS hand_over_id,
               "afterJson"->>'onSince' AS on_since,
               "afterJson"->>'askedUserId' AS asked_user_id,
               "afterJson"->>'version' AS version
          FROM {schema_prefix}"AuditLog"
         WHERE "entityType" = $1 AND "entityId" = ANY($2::text[])
         ORDER BY "entityId", "createdAt" DESC
        """,
        HAND_OVER,
        routine_ids,
        model=_Entry,
        client=client,
    )


async def _answer(
    change: TeamExpertChange,
    row: prisma.models.ExpertRoutine,
    step: Step,
    question: _Entry,
) -> None:
    await _write(change, row, step, question, {"handOverId": question.hand_over_id})


async def _write(
    change: TeamExpertChange,
    row: prisma.models.ExpertRoutine,
    step: Step,
    last: _Entry | None,
    details: dict[str, str],
) -> None:
    # Not the transaction's own time, which may be before it got the lock. The column
    # keeps milliseconds.
    now = datetime.now(UTC)
    at = now if last is None else max(now, last.at + timedelta(milliseconds=1))
    await change.tx.auditlog.create(
        data={
            "organizationId": change.standing.organization_id,
            "teamId": change.standing.team_id,
            "actorUserId": change.user_id,
            "entityType": HAND_OVER,
            "entityId": row.id,
            "action": step,
            "afterJson": SafeJson({"onSince": _on_since(row), **details}),
            "createdAt": at,
        }
    )
