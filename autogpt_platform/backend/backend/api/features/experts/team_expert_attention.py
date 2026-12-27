"""What the experts of a person's teams need from somebody who manages them: to be
resumed, to be let spend more, or a routine that needs someone responsible.

Nothing is sent or stored. It is read from how things are now, by each manager for
themselves, so everyone who manages them finds it, also somebody who does so only since,
and it is gone for all of them once one has seen to it.
"""

from datetime import datetime
from typing import Literal

import prisma.models
from prisma.enums import OwnerType, ResourceVisibility
from pydantic import BaseModel

from backend.api.features.experts.experts_db import to_model
from backend.api.features.experts.models import Expert
from backend.api.features.experts.scheduling import (
    effective_weekly_budget,
    has_open_weekly_budget_pause,
)
from backend.api.features.experts.spend_approval import approval_needed_by_team
from backend.data.expert_access import manages_team_experts
from backend.data.expert_spend import get_weekly_spend
from backend.data.tenancy import get_user_team_ids

# Why a routine that is on doesn't run, as far as it takes somebody to take it over.
WhyNobody = Literal["nobody_responsible", "not_a_manager"]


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
    # Of the routine to take over.
    routine_id: str | None = None
    routine_title: str | None = None
    why: WhyNobody | None = None


async def list_team_expert_needs(
    user_id: str, organization_id: str
) -> list[TeamExpertNeed]:
    """What the experts of the organization's teams that *user_id* manages the experts
    of need, whichever team they are looking at."""
    managers = _Managers(organization_id)
    team_ids = [
        team_id
        for team_id in await get_user_team_ids(user_id, organization_id)
        if await managers.has(user_id, team_id)
    ]
    if not team_ids:
        return []
    rows = await prisma.models.Expert.prisma().find_many(
        where={
            "ownerType": OwnerType.TEAM,
            "visibility": ResourceVisibility.TEAM,
            "organizationId": organization_id,
            "teamId": {"in": team_ids},
            "isTemplate": False,
            "isArchived": False,
        },
        include={
            "Routines": {
                "where": {"NOT": [{"enabledAt": None}], "firedAt": None},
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
        by_budget = await has_open_weekly_budget_pause(row.id)
        return TeamExpertNeed(
            action="resume",
            since=row.schedulesPausedAt,
            spent=await get_weekly_spend(row.id) if by_budget else None,
            limit=effective_weekly_budget(row) if by_budget else None,
            **place,
        )
    past = await approval_needed_by_team(row)
    if past is None:
        return None
    spent, threshold = past
    return TeamExpertNeed(action="approve_more", spent=spent, limit=threshold, **place)


async def _nobodys_routines(
    row: prisma.models.Expert, organization_id: str, managers: "_Managers"
) -> list[TeamExpertNeed]:
    return [
        TeamExpertNeed(
            action="take_over",
            organization_id=organization_id,
            team_id=str(row.teamId),
            expert=to_model(row),
            routine_id=routine.id,
            routine_title=routine.title,
            why="not_a_manager" if routine.responsibleUserId else "nobody_responsible",
        )
        for routine in row.Routines or []
        if routine.responsibleUserId is None
        or not await managers.has(routine.responsibleUserId, str(row.teamId))
    ]


class _Managers:
    """Who manages the experts of the organization's teams, each asked once."""

    def __init__(self, organization_id: str) -> None:
        self._organization_id = organization_id
        self._known: dict[tuple[str, str], bool] = {}

    async def has(self, user_id: str, team_id: str) -> bool:
        key = (user_id, team_id)
        if key not in self._known:
            self._known[key] = await manages_team_experts(
                user_id, self._organization_id, team_id
            )
        return self._known[key]
