"""Which of the team's and its organization's connections a team's expert may
use: the list, and giving or taking away one at a time.

Whoever manages the team's experts gives them; every member may already use the
same connections in their own runs, so it opens none to anybody. Adding a
connection to the team, or removing one, stays with
`backend.data.shared_credential_access`. A member's own connection can't be
given: reads would refuse it too (`backend.data.team_expert_connections`).
"""

import prisma.models

from backend.api.features.experts.team_expert_models import (
    TeamExpertConnection,
    TeamExpertConnectionList,
)
from backend.api.features.experts.team_expert_writes import (
    EXPERT_NOT_FOUND,
    changing_team_experts,
)
from backend.api.features.experts.team_experts import permissions_of, team_standing
from backend.data.expert_access import ExpertAccess, team_experts_where
from backend.data.shared_credentials import to_shared_credential
from backend.data.team_expert_connections import ConnectionPlace, granted_rows
from backend.util.exceptions import NotFoundError

NOT_THE_TEAMS = (
    "Connection not found. Only a connection the team or the organization owns can "
    "be given to this expert."
)


async def list_connections(
    user_id: str, organization_id: str, team_id: str, expert_id: str
) -> TeamExpertConnectionList:
    """What the expert may use now, oldest first. Someone who only looks at the
    team sees which services, not which accounts.

    Raises:
        NotFoundError: no such team or expert, or *user_id* may not see it.
    """
    standing = await team_standing(user_id, organization_id, team_id)
    expert = await prisma.models.Expert.prisma().find_first(
        where={"id": expert_id, **team_experts_where(standing), "isArchived": False},
        include={"Credentials": True},
    )
    if expert is None:
        raise NotFoundError(EXPERT_NOT_FOUND)
    rows = await granted_rows(
        ConnectionPlace(organization_id=organization_id, team_id=team_id),
        [grant.credentialId for grant in expert.Credentials or []],
    )
    in_team = standing.access is not ExpertAccess.VIEW
    return TeamExpertConnectionList(
        connections=[
            TeamExpertConnection.of(shared, named=in_team)
            for row in rows
            if (shared := to_shared_credential(row))
        ],
        permissions=await permissions_of(user_id, standing),
    )


async def grant_connection(
    user_id: str,
    organization_id: str,
    team_id: str,
    expert_id: str,
    credential_id: str,
) -> None:
    """Give the expert one connection. One it already has stays as it is.

    Raises:
        NotFoundError: no such team or expert, or the connection isn't a live one
            of the team's or its organization's.
        NotAuthorizedError: *user_id* may not manage the team's experts.
    """
    place = ConnectionPlace(organization_id=organization_id, team_id=team_id)
    async with changing_team_experts(user_id, organization_id, team_id) as change:
        await change.lock_team()
        await change.expert(expert_id)
        rows = await granted_rows(place, [credential_id], change.tx)
        if not rows:
            raise NotFoundError(NOT_THE_TEAMS)
        given = await change.tx.expertcredential.create_many(
            data=[
                {
                    "expertId": expert_id,
                    "credentialId": credential_id,
                    "provider": rows[0].provider,
                }
            ],
            skip_duplicates=True,
        )
        if given:
            await change.record(
                "TEAM_EXPERT_CONNECTION_GRANTED",
                expert_id,
                credentialId=credential_id,
                provider=rows[0].provider,
                ownerType=str(rows[0].ownerType),
            )


async def revoke_connection(
    user_id: str,
    organization_id: str,
    team_id: str,
    expert_id: str,
    credential_id: str,
) -> None:
    """Take a connection away from the expert, whether or not it still exists.

    Raises:
        NotFoundError: no such team or expert, or it wasn't given that one.
        NotAuthorizedError: *user_id* may not manage the team's experts.
    """
    async with changing_team_experts(user_id, organization_id, team_id) as change:
        # So the expert isn't archived, hired again and given it anew in between.
        await change.lock_team()
        await change.lock_expert(expert_id)
        taken = await change.tx.expertcredential.delete_many(
            where={"expertId": expert_id, "credentialId": credential_id}
        )
        if taken == 0:
            raise NotFoundError("This expert doesn't have that connection.")
        # Or a routine would have it again as soon as somebody gives it back.
        for routine in await change.tx.expertroutine.find_many(
            where={"expertId": expert_id, "connectionIds": {"has": credential_id}}
        ):
            kept = [id for id in routine.connectionIds if id != credential_id]
            await change.tx.expertroutine.update(
                where={"id": routine.id}, data={"connectionIds": kept}
            )
        await change.record(
            "TEAM_EXPERT_CONNECTION_REVOKED", expert_id, credentialId=credential_id
        )
