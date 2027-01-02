"""The one library entry a team or organization keeps for a workflow it owns.

A workflow its team or organization owns (`backend.data.ownership`) has one
library entry where it lives, owned like it and with no ``userId``: everyone
there sees and runs that entry, and a member whose role there allows it
changes it. It sits in no folder, folders being a person's. A team also keeps
an entry for each marketplace workflow its experts have
(`keep_listing_for_team`). Every other entry is a person's own.
"""

import logging
from collections.abc import Iterable, Mapping

import prisma
from autogpt_libs.auth.models import RequestContext
from prisma.enums import OwnerType
from prisma.models import (
    AgentGraph,
    ExpertWorkflow,
    LibraryAgent,
    StoreListingVersion,
    TeamMember,
)
from prisma.types import (
    ExpertWhereInput,
    LibraryAgentInclude,
    LibraryAgentWhereInput,
)
from pydantic import BaseModel

from backend.api.features.library._add_to_library import (
    library_scope_key,
    marketplace_metadata,
)
from backend.api.features.library.model import parse_settings
from backend.data import ownership
from backend.data.expert_access import manages_team_experts, team_expert_standing
from backend.data.graph import GraphSettings
from backend.data.tenancy import lock_agent_graph_rows, roles_already_read
from backend.util.exceptions import NotAuthorizedError, NotFoundError
from backend.util.json import SafeJson

logger = logging.getLogger(__name__)

EXPERT_HAS_IT = (
    "One of the team's experts has this workflow. Only someone who manages "
    "the team's experts can hide it, archive it, make it a favorite or change "
    "its version or settings."
)
_TEAMS_EXPERT: ExpertWhereInput = {"ownerType": OwnerType.TEAM, "isArchived": False}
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


def usable_entries_where(user_id: str) -> LibraryAgentWhereInput:
    """Of the entries in a place *user_id* is in, those `may_use_entry` lets them
    open: their own, and those the place keeps for everyone. Never a colleague's own,
    such as a marketplace workflow added while that team was open."""
    return {"OR": [{"userId": user_id}, {"userId": None}]}


def is_usable_entry(entry: LibraryAgent, user_id: str) -> bool:
    """`usable_entries_where`, for an entry that was read already."""
    return entry.userId in (None, user_id)


async def deletable_entries(
    entries: list[LibraryAgent],
    user_id: str,
    memberships: Iterable[TeamMember] = (),
) -> dict[str, bool]:
    """Whether *user_id* may delete each of *entries*, by the rules deleting one asks:
    the entry is theirs, or shared where their role deletes it
    (`may_use_entry`), and in a team, whoever owns the entry, they are the
    team's admin (`live_resource_access_barrier`).

    The roles come from what the request has read already: its own scope's, and
    the caller's live team *memberships* when the page read them. Only places
    neither covers are read, together, in one query. If that read fails, the
    entries that needed it are left out: not checked, which is no reason to
    fail reading them."""
    places: set[ownership.Place] = {
        (entry.organizationId, entry.teamId)
        for entry in entries
        if ownership.is_shared(entry.ownerType)
        or (entry.userId == user_id and entry.teamId is not None)
    }
    team_roles = {membership.teamId: membership for membership in memberships}
    allowed: set[ownership.Place] = set()
    unread: set[ownership.Place] = set()
    for place in places:
        context = _roles_in(user_id, place, team_roles)
        if context is None:
            unread.add(place)
        elif ownership.may_delete(context):
            allowed.add(place)
    if unread:
        try:
            allowed |= await ownership.deletable_places(user_id, unread)
            unread = set()
        except Exception:
            logger.exception(
                f"Could not check whether user #{user_id} may delete library entries"
            )
    deletable: dict[str, bool] = {}
    for entry in entries:
        place = (entry.organizationId, entry.teamId)
        if not ownership.is_shared(entry.ownerType) and (
            entry.userId != user_id or entry.teamId is None
        ):
            deletable[entry.id] = entry.userId == user_id
        elif place not in unread:
            deletable[entry.id] = place in allowed
    return deletable


def _roles_in(
    user_id: str, place: ownership.Place, team_roles: Mapping[str, TeamMember]
) -> RequestContext | None:
    """*user_id*'s live roles in *place*, if they have been read already."""
    organization_id, team_id = place
    if organization_id is None:
        return None
    context = roles_already_read(user_id, organization_id, team_id)
    if context is not None or team_id is None or team_id not in team_roles:
        return context
    home = roles_already_read(user_id, organization_id, None)
    if home is None:
        return None
    membership = team_roles[team_id]
    return home.in_team(
        team_id,
        is_admin=membership.isAdmin,
        is_billing_manager=membership.isBillingManager,
    )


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


async def team_entry(
    tx: prisma.Prisma, library_agent_id: str, organization_id: str, team_id: str
) -> LibraryAgent | None:
    """The entry *library_agent_id* when the team owns it and it isn't
    deleted."""
    return await LibraryAgent.prisma(tx).find_first(
        where={
            "id": library_agent_id,
            "userId": None,
            "ownerType": OwnerType.TEAM,
            "organizationId": organization_id,
            "teamId": team_id,
            "isDeleted": False,
        }
    )


async def require_may_change(
    entry: LibraryAgent, user_id: str, tx: prisma.Prisma | None = None
) -> None:
    """An entry that one of a team's experts has is hidden, archived or
    favourited, for the whole team, only by who manages the team's experts. So
    are its version and settings changed, since the expert runs it with them.
    Asked under the shared tenancy locks the caller holds until its write is
    done, so a role taken away meanwhile is seen here or waits. In *tx*, when the
    caller writes in one: a save then takes no further connection.

    Raises:
        NotAuthorizedError: *user_id* doesn't.
    """
    if (
        entry.ownerType != OwnerType.TEAM
        or entry.organizationId is None
        or entry.teamId is None
        or not await ExpertWorkflow.prisma(tx).count(
            where={"libraryAgentId": entry.id, "Expert": {"is": _TEAMS_EXPERT}}
        )
    ):
        return
    standing = await team_expert_standing(
        user_id, entry.organizationId, entry.teamId, tx
    )
    if standing is None or not standing.may_manage:
        raise NotAuthorizedError(EXPERT_HAS_IT)


async def updatable_entries(
    entries: list[LibraryAgent], user_id: str
) -> dict[str, bool]:
    """Of *entries*, the shared ones, each with whether *user_id* may change its version
    and settings, by what a change asks: their role there, and whether they manage the
    team's experts when one of those has it (`require_may_change`). One read for all of
    them, and two for each place they are in. If one fails, they are all left out: not
    checked, which is no reason to fail reading them (`deletable_entries`)."""
    shared = [entry for entry in entries if ownership.is_shared(entry.ownerType)]
    if not shared:
        return {}
    try:
        return await _updatable(shared, user_id)
    except Exception:
        logger.exception(
            f"Could not check whether user #{user_id} may update library entries"
        )
        return {}


async def _updatable(shared: list[LibraryAgent], user_id: str) -> dict[str, bool]:
    experts_have = {
        row.libraryAgentId
        for row in await ExpertWorkflow.prisma().find_many(
            where={
                "libraryAgentId": {"in": [entry.id for entry in shared]},
                "Expert": {"is": _TEAMS_EXPERT},
            }
        )
    }
    may_edit: dict[ownership.Place, bool] = {}
    may_manage: dict[ownership.Place, bool] = {}
    for place in {(entry.organizationId, entry.teamId) for entry in shared}:
        organization_id, team_id = place
        refusal = await ownership.shared_role_refusal(
            user_id, organization_id, team_id, ownership.SharedAction.EDIT
        )
        may_edit[place] = refusal is None
        if may_edit[place] and organization_id is not None and team_id is not None:
            may_manage[place] = await manages_team_experts(
                user_id, organization_id, team_id
            )
    return {
        entry.id: may_edit[place]
        and (entry.id not in experts_have or may_manage.get(place, False))
        for entry in shared
        for place in [(entry.organizationId, entry.teamId)]
    }


class ExpertsEntry(BaseModel):
    """What a team's experts go on having of a workflow when its entries become one."""

    settings: GraphSettings
    # As in the row: whether the team's library shows it, and how.
    fields: dict[str, bool]


async def entry_experts_keep(
    tx: prisma.Prisma, entries: list[LibraryAgent]
) -> ExpertsEntry | None:
    """What stays of *entries* for one workflow, when they become one, for the team's
    experts that have some of them: the settings of the first that an expert has, asking
    first if any that an expert has does, and in the library's sight if any of those is.
    None when no expert has one of them."""
    rows = await ExpertWorkflow.prisma(tx).find_many(
        where={
            "libraryAgentId": {"in": [entry.id for entry in entries]},
            "Expert": {"is": _TEAMS_EXPERT},
        }
    )
    has_an_expert = {row.libraryAgentId for row in rows}
    theirs = [entry for entry in entries if entry.id in has_an_expert]
    if not theirs:
        return None
    settings = [parse_settings(entry.settings) for entry in theirs]
    asks = any(each.human_in_the_loop_safe_mode for each in settings)
    in_sight = any(not entry.isArchived and not entry.isHidden for entry in theirs)
    return ExpertsEntry(
        settings=settings[0].model_copy(update={"human_in_the_loop_safe_mode": asks}),
        fields={
            "isArchived": not in_sight and theirs[0].isArchived,
            "isHidden": not in_sight and theirs[0].isHidden,
            "isFavorite": any(entry.isFavorite for entry in theirs),
            "useGraphIsActiveVersion": theirs[0].useGraphIsActiveVersion,
        },
    )


async def keep_listing_for_team(
    tx: prisma.Prisma,
    listing: StoreListingVersion,
    *,
    organization_id: str,
    team_id: str,
) -> LibraryAgent:
    """The team's own entry for a marketplace workflow one of its experts has,
    brought back or created: it names no person, so it stays when whoever
    added it leaves. The team's members see, open and run it
    (`graph.graph_in_library_filter`). The caller holds the team's expert lock,
    so two calls can't both create it."""
    scope_key = library_scope_key(organization_id, team_id)
    existing = await LibraryAgent.prisma(tx).find_first(
        where={
            "userId": None,
            "agentGraphId": listing.agentGraphId,
            "agentGraphVersion": listing.agentGraphVersion,
            "scopeKey": scope_key,
        }
    )
    if existing is not None and not existing.isDeleted:
        return existing
    if existing is not None:
        revived = await LibraryAgent.prisma(tx).update(
            where={"id": existing.id},
            data={"isDeleted": False, "isArchived": False, "isHidden": False},
        )
        if revived is None:
            raise NotFoundError(f"Library agent #{existing.id} not found")
        return revived
    # Before the entry is written, which takes a weaker lock on the same rows:
    # two teams each holding that one would wait for each other at the install.
    await lock_agent_graph_rows(tx, listing.agentGraphId)
    metadata = marketplace_metadata(listing)
    return await LibraryAgent.prisma(tx).create(
        data={
            "ownerType": OwnerType.TEAM,
            "scopeKey": scope_key,
            "organizationId": organization_id,
            "Team": {"connect": {"id": team_id}},
            "AgentGraph": {
                "connect": {
                    "graphVersionId": {
                        "id": listing.agentGraphId,
                        "version": listing.agentGraphVersion,
                    }
                }
            },
            "name": metadata["name"],
            "description": metadata["description"],
            "imageUrl": metadata["imageUrl"],
            "settings": SafeJson(GraphSettings().model_dump()),
        }
    )
