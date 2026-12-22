"""The one library entry a team or organization keeps for a workflow it owns.

A workflow its team or organization owns (`backend.data.ownership`) has one
library entry where it lives, owned like it and with no ``userId``: everyone
there sees and runs that entry, and a member whose role there allows it
changes it. It sits in no folder, folders being a person's. Every other entry
is a person's own.
"""

import asyncio

import prisma
from prisma.enums import OwnerType
from prisma.models import AgentGraph, LibraryAgent
from prisma.types import LibraryAgentInclude, LibraryAgentWhereInput

from backend.data import ownership
from backend.util.exceptions import NotAuthorizedError, NotFoundError
from backend.util.json import SafeJson

SHARED_ENTRY_IN_FOLDER = (
    "A workflow your team or organization owns can't go in a personal folder"
)


async def may_use_entry(
    entry: LibraryAgent, user_id: str, action: ownership.SharedAction
) -> bool:
    """Whether *user_id* may do *action* with this library entry: it's theirs,
    or it's a team's or organization's and their role there allows it.

    Raises:
        NotAuthorizedError: it's shared where they are a member, and their
            role there refuses *action*.
    """
    if not ownership.is_shared(entry.ownerType):
        return entry.userId == user_id
    refusal = await ownership.shared_role_refusal(
        user_id, entry.organizationId, entry.teamId, action
    )
    if refusal in (ownership.NOT_A_MEMBER, ownership.NOT_IN_THE_TEAM):
        return False
    if refusal is not None:
        raise NotAuthorizedError(refusal)
    return True


async def deletable_entry_ids(entries: list[LibraryAgent], user_id: str) -> set[str]:
    """Which of *entries* *user_id* may delete, by the rules deleting one asks,
    read once per team or organization home: the entry is theirs, or shared
    where their role deletes it (`may_use_entry`), and in a team, whoever owns
    the entry, they are the team's admin (`live_resource_access_barrier`)."""
    places = list(
        {
            (entry.organizationId, entry.teamId)
            for entry in entries
            if ownership.is_shared(entry.ownerType)
            or (entry.userId == user_id and entry.teamId is not None)
        }
    )
    refusals = await asyncio.gather(
        *(
            ownership.shared_role_refusal(
                user_id, organization_id, team_id, ownership.SharedAction.DELETE
            )
            for organization_id, team_id in places
        )
    )
    allowed = {place for place, refusal in zip(places, refusals) if refusal is None}
    return {
        entry.id
        for entry in entries
        if (ownership.is_shared(entry.ownerType) or entry.userId == user_id)
        and (
            (entry.organizationId, entry.teamId) in allowed
            or (entry.teamId is None and not ownership.is_shared(entry.ownerType))
        )
    }


def entry_owner_where(entry: LibraryAgent) -> LibraryAgentWhereInput:
    """Pins a write to the owner the entry had when it was checked."""
    if ownership.is_shared(entry.ownerType):
        return {"userId": None, "ownerType": entry.ownerType}
    return {"userId": entry.userId}


async def shared_owner_here(
    tx: prisma.Prisma | None,
    graph_id: str,
    version: int,
    organization_id: str | None,
    team_id: str | None,
) -> OwnerType | None:
    """The owner of the graph version when its team or organization owns it
    and it lives in *organization_id* and *team_id*; None otherwise, when an
    entry for it there is a person's."""
    graph = await AgentGraph.prisma(tx).find_unique(
        where={"graphVersionId": {"id": graph_id, "version": version}}
    )
    if graph is None or not ownership.is_shared(graph.ownerType):
        return None
    if (graph.organizationId, graph.teamId) != (organization_id, team_id):
        return None
    return graph.ownerType


async def upsert_shared_entry(
    tx: prisma.Prisma,
    *,
    graph_id: str,
    version: int,
    owner_type: OwnerType,
    organization_id: str,
    team_id: str | None,
    scope_key: str,
    is_hidden: bool,
    settings: dict,
    include: LibraryAgentInclude,
) -> LibraryAgent:
    """Bring back, or create, the team's or organization's entry for this
    version where it lives. The caller holds the graph's attachment barrier,
    so two calls can't both create it."""
    existing = await LibraryAgent.prisma(tx).find_first(
        where={
            "userId": None,
            "agentGraphId": graph_id,
            "agentGraphVersion": version,
            "scopeKey": scope_key,
        }
    )
    if existing is not None:
        updated = await LibraryAgent.prisma(tx).update(
            where={"id": existing.id},
            data={
                "isDeleted": False,
                "isArchived": False,
                "isHidden": is_hidden,
                "useGraphIsActiveVersion": True,
            },
            include=include,
        )
        if updated is None:
            raise NotFoundError(f"Library agent #{existing.id} not found")
        return updated
    return await LibraryAgent.prisma(tx).create(
        data={
            "ownerType": owner_type,
            "isCreatedByUser": True,
            "isHidden": is_hidden,
            "useGraphIsActiveVersion": True,
            "scopeKey": scope_key,
            "organizationId": organization_id,
            **({"Team": {"connect": {"id": team_id}}} if team_id else {}),
            "AgentGraph": {
                "connect": {"graphVersionId": {"id": graph_id, "version": version}}
            },
            "settings": SafeJson(settings),
        },
        include=include,
    )
