"""What the experts of a person's teams need from somebody who manages them: to be
resumed, to be let spend more, or a routine that needs someone responsible. And what a
colleague asks one of them alone: to take a routine over.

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
    WhyNobody,
    time_has_passed,
    why_nobody,
)
from backend.api.features.experts.spend_approval import approvals_needed_by_teams
from backend.api.features.experts.team_expert_models import PauseOfTeamExpert
from backend.api.features.experts.team_expert_pause import pauses_of
from backend.api.features.experts.team_routine_hand_over import asked_to_take_over
from backend.data import expert_spend
from backend.data.expert_access import all_team_experts_where
from backend.data.tenancy import get_user_team_ids

SOMEONE = "Someone"


class AskedBy(BaseModel):
    """Who wants to hand a routine on, and when it runs."""

    hand_over_id: str
    name: str
    organization_name: str
    crons: list[str]
    timezone: str | None
    run_at: datetime | None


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
    why: WhyNobody | None = None
    needs_a_new_time: bool = False
    # Or a colleague, who is responsible for it, asks the reader to take it over.
    asked_by: AskedBy | None = None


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
    pauses, approvals, asked, _ = await asyncio.gather(
        pauses_of(rows, now),
        approvals_needed_by_teams(rows, now),
        _asked(user_id, organization_id, rows),
        managers.ask_of_responsible(
            (routine, str(row.teamId)) for row in rows for routine in row.Routines or []
        ),
    )
    needs: list[TeamExpertNeed] = []
    for row in rows:
        pause, past = pauses.get(row.id), approvals.get(row.id)
        if spending := _spending(row, organization_id, pause, past):
            needs.append(spending)
        needs += await _nobodys_routines(row, organization_id, managers)
        needs += _handed_on(row, organization_id, asked)
    return needs


async def _asked(
    user_id: str, organization_id: str, rows: list[prisma.models.Expert]
) -> dict[str, AskedBy]:
    """Who asks *user_id* to take which routine of the experts over, by its id."""
    routines = {
        routine.id: (routine, str(row.teamId))
        for row in rows
        for routine in row.Routines or []
    }
    asked = await asked_to_take_over(user_id, organization_id, list(routines.values()))
    if not asked:
        return {}
    organization = await prisma.models.Organization.prisma().find_unique_or_raise(
        where={"id": organization_id}
    )
    askers = {str(routines[id][0].responsibleUserId) for id in asked}
    names = {id: await _called(id, organization_id) for id in askers}
    return {
        id: AskedBy(
            hand_over_id=question.id,
            name=names[str(routines[id][0].responsibleUserId)],
            organization_name=organization.name,
            crons=routines[id][0].crons,
            timezone=routines[id][0].timezone,
            run_at=routines[id][0].runAt,
        )
        for id, question in asked.items()
    }


async def _called(user_id: str, organization_id: str) -> str:
    """Their first name, or the whole one where somebody else in the organization has
    the same first."""
    user = await prisma.models.User.prisma().find_unique(where={"id": user_id})
    name = ((user.name if user else None) or "").strip()
    if not name:
        return SOMEONE
    first = name.split()[0]
    namesake = await prisma.models.OrgMember.prisma().find_first(
        where={
            "orgId": organization_id,
            "status": "ACTIVE",
            "NOT": [{"userId": user_id}],
            "User": {
                "is": {
                    "OR": [
                        {"name": {"equals": first, "mode": "insensitive"}},
                        {"name": {"startswith": f"{first} ", "mode": "insensitive"}},
                    ]
                }
            },
        }
    )
    return name if namesake else first


def _handed_on(
    row: prisma.models.Expert, organization_id: str, asked: dict[str, AskedBy]
) -> list[TeamExpertNeed]:
    return [
        TeamExpertNeed(
            action="take_over",
            organization_id=organization_id,
            team_id=str(row.teamId),
            expert=to_model(row),
            routine_id=routine.id,
            routine_title=routine.title,
            needs_a_new_time=time_has_passed(routine),
            asked_by=asked[routine.id],
        )
        for routine in row.Routines or []
        if routine.id in asked
    ]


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


async def _nobodys_routines(
    row: prisma.models.Expert, organization_id: str, managers: Managers
) -> list[TeamExpertNeed]:
    return [
        TeamExpertNeed(
            action="take_over",
            organization_id=organization_id,
            team_id=str(row.teamId),
            expert=to_model(row),
            routine_id=routine.id,
            routine_title=routine.title,
            why=why,
            needs_a_new_time=time_has_passed(routine),
        )
        for routine in row.Routines or []
        if (why := await why_nobody(routine, str(row.teamId), managers))
    ]
