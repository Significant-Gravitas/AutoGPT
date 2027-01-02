"""Which routines of a team's experts are on and don't run: nobody is responsible for
them, or approvals are off for whoever is. Somebody who manages the experts can take them
over."""

import asyncio
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Literal

import prisma.models
from prisma.types import ExpertRoutineWhereInput

from backend.api.features.experts.team_routine_approvals import approvals_of
from backend.api.features.orgs.rollout import TeamExpertChats
from backend.data.expert_access import manages_team_experts

# Why a routine that is on doesn't run, as far as it takes somebody to take it over.
WhyNobody = Literal["nobody_responsible", "not_a_manager"]
# Or as far as it lacks approvals for whoever is responsible.
WhyStopped = Literal["nobody_responsible", "not_a_manager", "approvals_off"]

# On, and not done with its only time.
STILL_ON: ExpertRoutineWhereInput = {"NOT": [{"enabledAt": None}], "firedAt": None}


class Managers:
    """Who manages the experts of the organization's teams, each asked once."""

    def __init__(self, organization_id: str) -> None:
        self._organization_id = organization_id
        self._known: dict[tuple[str, str], bool] = {}
        self._approvals: dict[str, TeamExpertChats] = {}

    async def has(self, user_id: str, team_id: str) -> bool:
        key = (user_id, team_id)
        if key not in self._known:
            self._known[key] = await manages_team_experts(
                user_id, self._organization_id, team_id
            )
        return self._known[key]

    async def approvals(self, user_id: str) -> TeamExpertChats:
        if user_id not in self._approvals:
            self._approvals[user_id] = await approvals_of(user_id)
        return self._approvals[user_id]

    async def ask_of_responsible(
        self, routines: Iterable[tuple[prisma.models.ExpertRoutine, str]]
    ) -> None:
        """Ask at once about all who are responsible for *routines*, each with its team,
        so that `why_nobody` asks for none of them by itself."""
        people = {
            (routine.responsibleUserId, team_id)
            for routine, team_id in routines
            if routine.responsibleUserId is not None
        }
        await asyncio.gather(*(self.has(*person) for person in people))


def time_has_passed(routine: prisma.models.ExpertRoutine) -> bool:
    """Whether it was to run a single time, which is over, so that it can only be
    switched on, or taken over, with a new one."""
    return routine.runAt is not None and routine.runAt <= datetime.now(UTC)


async def why_nobody(
    routine: prisma.models.ExpertRoutine, team_id: str, managers: Managers
) -> WhyNobody | None:
    """Why *routine*, one that is `STILL_ON`, needs someone responsible; None when it
    doesn't. One that runs a single time may need a new time too (`time_has_passed`)."""
    if routine.responsibleUserId is None:
        return "nobody_responsible"
    if await managers.has(routine.responsibleUserId, team_id):
        return None
    return "not_a_manager"


async def why_stopped(
    routine: prisma.models.ExpertRoutine, team_id: str, managers: Managers
) -> WhyStopped | None:
    """Why *routine*, one that is `STILL_ON`, doesn't run; None when it isn't for what
    this knows of."""
    nobody = await why_nobody(routine, team_id, managers)
    if nobody is not None or routine.responsibleUserId is None:
        return nobody
    # Nothing is said while that can't be read.
    approvals = await managers.approvals(routine.responsibleUserId)
    return "approvals_off" if approvals == "off" else None


async def names_of(user_ids: Iterable[str]) -> dict[str, str]:
    """The names of those who gave one."""
    asked = list(user_ids)
    if not asked:
        return {}
    people = await prisma.models.User.prisma().find_many(where={"id": {"in": asked}})
    return {person.id: person.name for person in people if person.name}
