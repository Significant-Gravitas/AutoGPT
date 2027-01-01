"""Which routines of a team's experts are on with nobody responsible for them, so that
none of their runs starts until somebody who manages the experts takes them over."""

import asyncio
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Literal

import prisma.models
from prisma.types import ExpertRoutineWhereInput

from backend.data.expert_access import manages_team_experts

# Why a routine that is on doesn't run, as far as it takes somebody to take it over.
WhyNobody = Literal["nobody_responsible", "not_a_manager"]

# On, and not done with its only time.
STILL_ON: ExpertRoutineWhereInput = {"NOT": [{"enabledAt": None}], "firedAt": None}


class Managers:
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
