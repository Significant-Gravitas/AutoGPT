"""What the experts of a person's teams need from somebody who manages them: to be
resumed, to be let spend more, or a routine that needs someone responsible.

Nothing is sent or stored. It is read from how things are now, by each manager for
themselves, so everyone who manages them finds it, also somebody who does so only since,
and it is gone for all of them once one has seen to it.
"""

import asyncio
from datetime import datetime
from typing import Literal

import prisma.models
from pydantic import BaseModel

from backend.api.features.experts.experts_db import to_model
from backend.api.features.experts.models import Expert
from backend.api.features.experts.routine_responsibility import (
    STILL_ON,
    Managers,
    WhyStopped,
    names_of,
    time_has_passed,
    why_stopped,
)
from backend.api.features.experts.spend_approval import approvals_needed_by_teams
from backend.api.features.experts.team_expert_models import PauseOfTeamExpert
from backend.api.features.experts.team_expert_pause import pauses_of
from backend.api.features.experts.team_routine_approvals import ApprovalsRefusal
from backend.data import expert_spend
from backend.data.expert_access import all_team_experts_where
from backend.data.tenancy import get_user_team_ids

SOMEONE = "Someone"


class TeamExpertNeed(BaseModel):
    """One thing a manager can put right, and what they need to know first."""

    action: Literal["resume", "approve_more", "take_over"]
    organization_id: str
    team_id: str
    expert: Expert
    since: datetime | None = None
    # Credits used this week or, for an approval, in its window; and what it may use.
    spent: int | None = None
    limit: int | None = None
    # Who paused it, if a person did, and whether from outside the team.
    paused_by: str | None = None
    from_outside: bool = False
    # Of the routine to take over.
    routine_id: str | None = None
    routine_title: str | None = None
    why: WhyStopped | None = None
    # Who is responsible, if they gave a name, for one that can't run for them.
    responsible_name: str | None = None
    # Why the manager can't take it over either. Not for lack of an answer, which taking
    # it over asks for again: then only nothing is promised.
    refused: ApprovalsRefusal | None = None
    would_run: bool = True
    needs_a_new_time: bool = False


async def list_team_expert_needs(
    user_id: str, organization_id: str
) -> list[TeamExpertNeed]:
    """What the experts of the organization's teams that *user_id* manages the experts
    of need, whichever team they are looking at."""
    managers = Managers(organization_id)
    team_ids = [
        team_id
        for team_id in await get_user_team_ids(user_id, organization_id)
        if await managers.has(user_id, team_id)
    ]
    if not team_ids:
        return []
    rows = await prisma.models.Expert.prisma().find_many(
        where={
            "OR": [all_team_experts_where(organization_id, id) for id in team_ids],
            "isArchived": False,
        },
        include={
            "Routines": {
                "where": STILL_ON,
                "order_by": [{"createdAt": "asc"}, {"id": "asc"}],
            }
        },
        order=[{"createdAt": "asc"}, {"id": "asc"}],
    )
    now = expert_spend.spend_now()
    pauses, approvals, _ = await asyncio.gather(
        pauses_of(rows, now),
        approvals_needed_by_teams(rows, now),
        managers.ask_of_responsible(
            (routine, str(row.teamId)) for row in rows for routine in row.Routines or []
        ),
    )
    stopped = await _stopped_routines(rows, user_id, organization_id, managers)
    needs: list[TeamExpertNeed] = []
    for row in rows:
        pause, past = pauses.get(row.id), approvals.get(row.id)
        if spending := _spending(row, organization_id, pause, past):
            needs.append(spending)
        needs += stopped.get(row.id, [])
    return needs


def _spending(
    row: prisma.models.Expert,
    organization_id: str,
    pause: PauseOfTeamExpert | None,
    past: tuple[int, int] | None,
) -> TeamExpertNeed | None:
    """That it is paused or, if it isn't, waits for approval to spend more: *past* its
    threshold."""
    place = {
        "organization_id": organization_id,
        "team_id": str(row.teamId),
        "expert": to_model(row),
    }
    if pause is not None:
        by_hand = pause.why == "by_hand"
        return TeamExpertNeed(
            action="resume",
            since=row.schedulesPausedAt,
            spent=pause.used,
            limit=pause.weekly_budget,
            paused_by=(pause.paused_by_name or SOMEONE) if by_hand else None,
            from_outside=pause.from_outside_the_team,
            **place,
        )
    if past is None:
        return None
    spent, threshold = past
    return TeamExpertNeed(action="approve_more", spent=spent, limit=threshold, **place)


async def _stopped_routines(
    rows: list[prisma.models.Expert],
    user_id: str,
    organization_id: str,
    managers: Managers,
) -> dict[str, list[TeamExpertNeed]]:
    """By expert, those nobody is responsible for, also for a manager who can't take
    them over either, and says why. Those that can't run for whoever is, only
    for somebody they would run for, or for whom that can't be read."""
    stopped: list[tuple[prisma.models.Expert, prisma.models.ExpertRoutine, WhyStopped]]
    stopped = [
        (row, routine, why)
        for row in rows
        for routine in row.Routines or []
        if (why := await why_stopped(routine, str(row.teamId), managers))
    ]
    if not stopped:
        return {}
    approvals = await managers.approvals(user_id)
    if approvals == "off":
        stopped = [each for each in stopped if each[2] != "approvals_off"]
    names = await names_of(
        routine.responsibleUserId
        for _, routine, why in stopped
        if why == "approvals_off" and routine.responsibleUserId
    )
    needs: dict[str, list[TeamExpertNeed]] = {}
    for row, routine, why in stopped:
        needs.setdefault(row.id, []).append(
            TeamExpertNeed(
                action="take_over",
                organization_id=organization_id,
                team_id=str(row.teamId),
                expert=to_model(row),
                routine_id=routine.id,
                routine_title=routine.title,
                why=why,
                responsible_name=names.get(routine.responsibleUserId or ""),
                refused="approvals_off" if approvals == "off" else None,
                would_run=approvals == "on",
                needs_a_new_time=time_has_passed(routine),
            )
        )
    return needs
