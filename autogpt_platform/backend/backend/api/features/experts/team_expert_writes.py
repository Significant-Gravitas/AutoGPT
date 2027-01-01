"""How the experts a team owns are changed: every write goes through
`changing_team_experts`, one transaction that holds the shared side of the
tenancy locks, reads the caller's live role under them, and writes.

A role taken away, a member removed or the team deleted meanwhile takes the
exclusive side of those locks, so it is either seen here or waits for the
write. Each write leaves an audit row naming who made it.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Literal

import prisma.models
from prisma import Prisma
from prisma.types import ExpertUpdateManyMutationInput

from backend.api.features.experts.experts_db import WORKFLOW_INCLUDE
from backend.data.db import query_raw_with_schema, transaction
from backend.data.expert_access import (
    ExpertAccess,
    TeamExpertStanding,
    team_expert_standing,
    team_experts_where,
)
from backend.data.tenancy import lock_live_scope_shared
from backend.util.exceptions import (
    NotAuthorizedError,
    NotFoundError,
    RoutineNotFoundError,
)
from backend.util.json import SafeJson

TEAM_NOT_FOUND = "Team not found"
EXPERT_NOT_FOUND = "Expert not found"
ROUTINE_NOT_FOUND = "Routine not found"
JOIN_FIRST = "Join this team to manage its experts."
ROLE_REFUSES = (
    "Your role in this team doesn't let you manage its experts. Ask one of its "
    "admins, or an owner or admin of your organization who is in the team."
)

# "stop" is pausing or archiving one, or switching a routine of its off, which
# the organization's owner and admins may do from outside the team; "manage" is
# everything else.
Need = Literal["manage", "stop"]
Action = Literal[
    "TEAM_EXPERT_HIRED",
    "TEAM_EXPERT_CHANGED",
    "TEAM_EXPERT_WORKFLOW_ADDED",
    "TEAM_EXPERT_WORKFLOW_REMOVED",
    "TEAM_EXPERT_CONNECTION_GRANTED",
    "TEAM_EXPERT_CONNECTION_REVOKED",
    "TEAM_EXPERT_PAUSED",
    "TEAM_EXPERT_RESUMED",
    "TEAM_EXPERT_ARCHIVED",
    "TEAM_EXPERT_BUDGET_RESET",
    "TEAM_EXPERT_SPENDING_APPROVED",
    "TEAM_EXPERT_ROUTINE_ADDED",
    "TEAM_EXPERT_ROUTINE_CHANGED",
    "TEAM_EXPERT_ROUTINE_SWITCHED_ON",
    "TEAM_EXPERT_ROUTINE_SWITCHED_OFF",
    "TEAM_EXPERT_ROUTINE_REMOVED",
]


class TeamExpertChange:
    """One open write to a team's experts, by someone whose role allows it."""

    def __init__(self, tx: Prisma, user_id: str, standing: TeamExpertStanding) -> None:
        self.tx = tx
        self.user_id = user_id
        self.standing = standing

    async def lock_team(self) -> None:
        """One hire, workflow added, connection given or taken away, or expert
        archived at a time in this team, so two can't both find the template unhired
        or the last place free, and no connection is given to an expert being
        archived."""
        await self.tx.execute_raw(
            "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
            f"team-experts:{self.standing.team_id}",
        )

    async def expert(self, expert_id: str) -> prisma.models.Expert:
        """The team's expert, not archived.

        Raises:
            NotFoundError: the team has no such expert.
        """
        row = await self.tx.expert.find_first(
            where={
                "id": expert_id,
                **team_experts_where(self.standing),
                "isArchived": False,
            },
            include=WORKFLOW_INCLUDE,
        )
        if row is None:
            raise NotFoundError(EXPERT_NOT_FOUND)
        return row

    async def lock_expert(self, expert_id: str) -> prisma.models.Expert:
        """The team's expert, whose pause stays as it is read from here on: every
        pause and its end write its row, so they wait for this change.

        Raises:
            NotFoundError: the team has no such expert, or it's archived.
        """
        await query_raw_with_schema(
            'SELECT 1 FROM {schema_prefix}"Expert" WHERE "id" = $1 FOR UPDATE',
            expert_id,
            client=self.tx,
        )
        return await self.expert(expert_id)

    async def lock_routine(
        self, expert_id: str, routine_id: str
    ) -> prisma.models.ExpertRoutine:
        """The routine of the team's expert, which stays as it is read until the change
        is done: a new roster, which writes the row alone, waits too.

        Raises:
            NotFoundError: the team has no such expert, or it has no such routine.
        """
        await self.lock_expert(expert_id)
        await query_raw_with_schema(
            'SELECT 1 FROM {schema_prefix}"ExpertRoutine" '
            'WHERE "id" = $1 AND "expertId" = $2 FOR UPDATE',
            routine_id,
            expert_id,
            client=self.tx,
        )
        row = await self.tx.expertroutine.find_first(
            where={"id": routine_id, "expertId": expert_id}
        )
        if row is None:
            raise RoutineNotFoundError(ROUTINE_NOT_FOUND)
        return row

    async def update(
        self, expert_id: str, data: ExpertUpdateManyMutationInput
    ) -> prisma.models.Expert:
        """Write *data* to the team's expert and read it back.

        Raises:
            NotFoundError: the team has no such expert, or it's archived.
        """
        updated = await self.tx.expert.update_many(
            where={
                "id": expert_id,
                **team_experts_where(self.standing),
                "isArchived": False,
            },
            data=data,
        )
        if updated == 0:
            raise NotFoundError(EXPERT_NOT_FOUND)
        return await self.expert(expert_id)

    async def start_pause(self, expert_id: str) -> bool:
        """Pause the team's expert; False when it already is, two pauses at
        once included.

        Raises:
            NotFoundError: the team has no such expert, or it's archived.
        """
        paused = await self.tx.expert.update_many(
            where={
                "id": expert_id,
                **team_experts_where(self.standing),
                "isArchived": False,
                "schedulesPausedAt": None,
            },
            data={"schedulesPausedAt": datetime.now(UTC)},
        )
        if paused == 0:
            await self.expert(expert_id)
            return False
        await self.tx.expertpauseevent.create(
            data={"expertId": expert_id, "reason": "Paused by hand"}
        )
        return True

    async def clear_pause(self, expert_id: str) -> prisma.models.Expert:
        """End the expert's pause, if any, with the record of it."""
        resumed = await self.update(expert_id, {"schedulesPausedAt": None})
        await self.tx.expertpauseevent.update_many(
            where={"expertId": expert_id, "clearedAt": None},
            data={"clearedAt": datetime.now(UTC)},
        )
        return resumed

    async def record(
        self, action: Action, expert_id: str, **details: str | list[str] | int | None
    ) -> None:
        after: dict[str, str | list[str] | int | None] = {**details}
        if self.standing.access is ExpertAccess.VIEW:
            after["fromOutsideTheTeam"] = True
        await self.tx.auditlog.create(
            data={
                "organizationId": self.standing.organization_id,
                "teamId": self.standing.team_id,
                "actorUserId": self.user_id,
                "entityType": "Expert",
                "entityId": expert_id,
                "action": action,
                "afterJson": SafeJson(after),
            }
        )


@asynccontextmanager
async def changing_team_experts(
    user_id: str, organization_id: str, team_id: str, need: Need = "manage"
) -> AsyncIterator[TeamExpertChange]:
    """Open a write to the experts of *team_id*, committed when it is left.

    Raises:
        NotFoundError: there's no such team, or *user_id* may not see it.
        NotAuthorizedError: they may see it, and their role refuses *need*.
    """
    async with transaction() as tx:
        await lock_live_scope_shared(tx, user_id, organization_id, team_id)
        standing = await team_expert_standing(user_id, organization_id, team_id, tx)
        if standing is None:
            raise NotFoundError(TEAM_NOT_FOUND)
        allowed = standing.may_manage if need == "manage" else standing.may_stop
        if not allowed:
            outside = standing.access is ExpertAccess.VIEW
            raise NotAuthorizedError(JOIN_FIRST if outside else ROLE_REFUSES)
        yield TeamExpertChange(tx, user_id, standing)
