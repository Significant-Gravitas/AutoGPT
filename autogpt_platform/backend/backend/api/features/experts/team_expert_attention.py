"""What the experts of a person's teams need from somebody who manages them: to be
resumed, to be let spend more, or a routine that needs someone responsible.

Nothing is sent or stored. It is read from how things are now, by each manager for
themselves, so everyone who manages them finds it, also somebody who does so only since,
and it is gone for all of them once one has seen to it.
"""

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
from backend.api.features.experts.scheduling import (
    effective_weekly_budget,
    has_open_weekly_budget_pause,
)
from backend.api.features.experts.spend_approval import approval_needed_by_team
from backend.data.expert_access import all_team_experts_where
from backend.data.expert_spend import get_weekly_spend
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
    why: WhyNobody | None = None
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
    needs: list[TeamExpertNeed] = []
    for row in rows:
        if spending := await _spending(row, organization_id):
            needs.append(spending)
        needs += await _nobodys_routines(row, organization_id, managers)
    return needs


async def _spending(
    row: prisma.models.Expert, organization_id: str
) -> TeamExpertNeed | None:
    """That it is paused or, if it isn't, waits for approval to spend more."""
    place = {
        "organization_id": organization_id,
        "team_id": str(row.teamId),
        "expert": to_model(row),
    }
    if row.schedulesPausedAt is not None:
        since = row.schedulesPausedAt
        if not await has_open_weekly_budget_pause(row.id):
            who, from_outside = await _paused_by(row.id)
            return TeamExpertNeed(
                action="resume",
                since=since,
                paused_by=who,
                from_outside=from_outside,
                **place,
            )
        return TeamExpertNeed(
            action="resume",
            since=since,
            spent=await get_weekly_spend(row.id),
            limit=effective_weekly_budget(row),
            **place,
        )
    past = await approval_needed_by_team(row)
    if past is None:
        return None
    spent, threshold = past
    return TeamExpertNeed(action="approve_more", spent=spent, limit=threshold, **place)


async def _paused_by(expert_id: str) -> tuple[str, bool]:
    """The name of whoever began the pause it is in, and whether they did from outside
    the team."""
    # Written just before the audit row, in one transaction. `schedulesPausedAt` can be
    # later than both: their times are when that began.
    open_pause = await prisma.models.ExpertPauseEvent.prisma().find_first(
        where={"expertId": expert_id, "clearedAt": None}, order={"createdAt": "desc"}
    )
    if open_pause is None:
        return SOMEONE, False
    pause = await prisma.models.AuditLog.prisma().find_first(
        where={
            "entityType": "Expert",
            "entityId": expert_id,
            "action": "TEAM_EXPERT_PAUSED",
            "createdAt": {"gte": open_pause.createdAt},
        },
        order={"createdAt": "desc"},
    )
    if pause is None:
        return SOMEONE, False
    person = await prisma.models.User.prisma().find_unique(
        where={"id": pause.actorUserId}
    )
    details = pause.afterJson if isinstance(pause.afterJson, dict) else {}
    name = person.name if person else None
    return name or SOMEONE, bool(details.get("fromOutsideTheTeam"))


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
