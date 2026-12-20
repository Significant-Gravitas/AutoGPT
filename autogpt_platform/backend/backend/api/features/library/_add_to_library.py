"""Shared logic for adding store agents to a user's library.

Both `add_store_agent_to_library` and `add_store_agent_to_library_as_admin`
delegate to these helpers so the duplication-prone create/restore/dedup
logic lives in exactly one place.
"""

import logging

import prisma.errors
import prisma.models

import backend.api.features.library.model as library_model
import backend.data.graph as graph_db
from backend.api.features.store.store_listing_versions import (
    installable_store_version_where,
)
from backend.data.graph import GraphModel, GraphSettings
from backend.data.includes import library_agent_include
from backend.data.tenancy import tenancy_for_new_row
from backend.util.exceptions import NotFoundError
from backend.util.json import SafeJson
from backend.util.text_limits import MAX_GRAPH_NAME_LENGTH

from ._schedule_info import _fetch_schedule_info
from .exceptions import LibraryAgentInAnotherOrganizationError

logger = logging.getLogger(__name__)


def library_scope_key(organization_id: str | None, team_id: str | None) -> str:
    return f"{organization_id or '__personal__'}:{team_id or '__org__'}"


def _require_graph(
    store_listing_version: prisma.models.StoreListingVersion,
) -> prisma.models.AgentGraph:
    graph = store_listing_version.AgentGraph
    if not graph:
        raise NotFoundError(
            f"Store listing version {store_listing_version.id} has no graph"
        )
    return graph


async def resolve_store_version_for_library(
    store_listing_version_id: str,
    *,
    admin: bool,
    tx: prisma.Prisma | None = None,
) -> prisma.models.StoreListingVersion:
    """Look up an installable StoreListingVersion and its graph reference."""
    delegate = (
        prisma.models.StoreListingVersion.prisma(tx)
        if tx is not None
        else prisma.models.StoreListingVersion.prisma()
    )
    if admin:
        slv = await delegate.find_unique(
            where={"id": store_listing_version_id}, include={"AgentGraph": True}
        )
    else:
        slv = await delegate.find_first(
            where={
                "id": store_listing_version_id,
                **installable_store_version_where(),
            },
            include={"AgentGraph": True},
        )
    if not slv:
        raise NotFoundError(
            f"Store listing version {store_listing_version_id} not found or invalid"
        )
    _require_graph(slv)
    return slv


async def resolve_graph_model_for_library(
    store_listing_version: prisma.models.StoreListingVersion,
    user_id: str,
    *,
    admin: bool,
    tx: prisma.Prisma | None = None,
) -> GraphModel:
    """Resolve the graph for an already-validated marketplace version.

    `skip_access_check`: the agent isn't in the user's library yet, so
    `get_graph()` would deny; `resolve_store_version_for_library()` authorized.
    """
    ag = _require_graph(store_listing_version)

    if admin:
        graph_model = await graph_db.get_graph_as_admin(
            graph_id=ag.id, version=ag.version, user_id=user_id, client=tx
        )
    elif tx is None:
        graph_model = await graph_db.get_graph(
            graph_id=ag.id,
            version=ag.version,
            user_id=user_id,
            skip_access_check=True,
        )
    else:
        graph_model = await graph_db.get_graph_at_version(ag.id, ag.version, client=tx)
    if not graph_model:
        raise NotFoundError(f"Graph #{ag.id} v{ag.version} not found or accessible")
    return graph_model


async def resolve_graph_for_library(
    store_listing_version_id: str,
    user_id: str,
    *,
    admin: bool,
    tx: prisma.Prisma | None = None,
) -> tuple[GraphModel, prisma.models.StoreListingVersion]:
    """Look up a StoreListingVersion and resolve its graph.

    When ``admin=True``, uses ``get_graph_as_admin`` to bypass the marketplace
    APPROVED-only check.  Otherwise uses the regular ``get_graph``.

    Returns the resolved graph together with the StoreListingVersion, so callers
    can snapshot marketplace metadata without re-querying it.
    """
    slv = await resolve_store_version_for_library(
        store_listing_version_id, admin=admin, tx=tx
    )
    graph_model = await resolve_graph_model_for_library(slv, user_id, admin=admin)
    return graph_model, slv


def normalize_custom_name(custom_name: str | None) -> str | None:
    """Normalize an optional custom library entry name, ignoring blank strings."""
    if custom_name is None:
        return None
    normalized = custom_name.strip()
    if not normalized:
        return None
    if "\x00" in normalized:
        raise ValueError("Agent name must not contain NUL characters")
    if len(normalized) > MAX_GRAPH_NAME_LENGTH:
        raise ValueError(
            f"Agent name must be at most {MAX_GRAPH_NAME_LENGTH} characters"
        )
    return normalized


def _marketplace_metadata(
    store_listing_version: prisma.models.StoreListingVersion,
    *,
    custom_name: str | None = None,
) -> dict[str, str | None]:
    """Snapshot the marketplace listing's title/description/image.

    Returns the published ``name`` (or ``custom_name`` when non-blank),
    ``description`` and first image URL so a downloaded agent shows up in the
    library with the expected metadata.
    """
    resolved_name = normalize_custom_name(custom_name)
    return {
        "name": (
            resolved_name if resolved_name is not None else store_listing_version.name
        ),
        "description": store_listing_version.description,
        "imageUrl": (
            store_listing_version.imageUrls[0]
            if store_listing_version.imageUrls
            else None
        ),
    }


async def restore_existing_library_agent(
    store_listing_version: prisma.models.StoreListingVersion,
    user_id: str,
    *,
    organization_id: str | None = None,
    team_id: str | None = None,
    custom_name: str | None = None,
) -> library_model.LibraryAgent | None:
    """Restore and return an existing library entry without loading its graph.

    The entry is looked up in the exact organization/team scope the add
    targets (the user's personal org and its default team without
    ``organization_id``, as `add_graph_to_library` adds there), so an
    entry in another scope is never restored or re-tagged. One whose
    organization tag disagrees with that scope is left alone and
    ``LibraryAgentInAnotherOrganizationError`` raised.
    """
    marketplace = _marketplace_metadata(store_listing_version, custom_name=custom_name)
    ag = _require_graph(store_listing_version)
    if organization_id is None:
        organization_id, team_id = await tenancy_for_new_row(user_id, None)
    scope_key = library_scope_key(organization_id, team_id)

    client = prisma.models.LibraryAgent.prisma()
    where = {
        "userId_agentGraphId_agentGraphVersion_scopeKey": {
            "userId": user_id,
            "agentGraphId": ag.id,
            "agentGraphVersion": ag.version,
            "scopeKey": scope_key,
        }
    }
    existing = await client.find_unique(where=where)
    if existing is None:
        return None
    if organization_id is not None and existing.organizationId not in (
        None,
        organization_id,
    ):
        raise LibraryAgentInAnotherOrganizationError(
            "This agent is already in your library in another organization"
        )

    tenancy_update = (
        {"organizationId": organization_id, "teamId": team_id}
        if organization_id is not None
        else {}
    )
    restored = await client.update(
        where=where,
        data={
            "isDeleted": False,
            "isArchived": False,
            **marketplace,
            **tenancy_update,
        },
        include=library_agent_include(
            user_id, include_nodes=False, include_executions=False
        ),
    )
    if restored is None:
        return None

    schedule_info = await _fetch_schedule_info(
        user_id, graph_id=ag.id, exact_scope=True
    )
    return library_model.LibraryAgent.from_db(
        restored,
        schedule_info=schedule_info,
    )


async def add_graph_to_library(
    graph_model: GraphModel,
    user_id: str,
    store_listing_version: prisma.models.StoreListingVersion,
    *,
    tx: prisma.Prisma | None = None,
    organization_id: str | None = None,
    team_id: str | None = None,
    custom_name: str | None = None,
) -> library_model.LibraryAgent:
    """Check existing / restore soft-deleted / create new LibraryAgent.

    The standalone path preserves the established create-then-update behavior.
    When a transaction client is supplied, an upsert keeps the library write
    atomic with the caller's other writes; catching a uniqueness error inside
    PostgreSQL's transaction would leave that transaction aborted.
    """
    marketplace = _marketplace_metadata(store_listing_version, custom_name=custom_name)
    settings_json = SafeJson(GraphSettings().model_dump())
    _include = library_agent_include(
        user_id, include_nodes=False, include_executions=False
    )
    # Only an explicit tenancy re-tags an existing entry; the default one
    # merely picks the scope to add to.
    explicit_tenancy = organization_id is not None
    # A transactional caller resolves the tenancy before its transaction.
    if tx is None:
        organization_id, team_id = await tenancy_for_new_row(
            user_id, organization_id, team_id
        )
    elif organization_id is None:
        raise ValueError(
            "A library entry added in a transaction needs its organization "
            "resolved before the transaction"
        )
    create_data, update_data = await _library_agent_payloads(
        graph_model,
        user_id,
        settings_json,
        marketplace,
        organization_id=organization_id,
        team_id=team_id,
        retag=explicit_tenancy,
    )

    if tx is not None:
        added_agent = await _upsert_library_agent(
            tx, graph_model, user_id, create_data, update_data, _include
        )
    else:
        added_agent = await _create_or_restore_library_agent(
            graph_model, user_id, create_data, update_data, _include
        )

    logger.debug(
        f"Added graph #{graph_model.id} v{graph_model.version} "
        f"for store listing version #{store_listing_version.id} "
        f"to library for user #{user_id}"
    )
    schedule_info = await _fetch_schedule_info(
        user_id, graph_id=graph_model.id, exact_scope=True
    )
    return library_model.LibraryAgent.from_db(
        added_agent,
        schedule_info=schedule_info,
    )


async def _library_agent_payloads(
    graph_model: GraphModel,
    user_id: str,
    settings_json: SafeJson,
    marketplace: dict[str, str | None],
    *,
    organization_id: str,
    team_id: str | None = None,
    retag: bool = False,
) -> tuple[dict, dict]:
    """Create/update payloads for the entry in the given organization/team.

    The tenancy is resolved by the caller (``add_graph_to_library`` for its
    non-transactional path, the transaction's owner otherwise), so nothing
    here reads outside a caller's transaction. ``retag`` also writes it onto
    an existing entry.
    """
    create_data = {
        "User": {"connect": {"id": user_id}},
        "AgentGraph": {
            "connect": {
                "graphVersionId": {
                    "id": graph_model.id,
                    "version": graph_model.version,
                }
            }
        },
        "isCreatedByUser": False,
        "useGraphIsActiveVersion": False,
        "settings": settings_json,
        "name": marketplace["name"],
        "description": marketplace["description"],
        "imageUrl": marketplace["imageUrl"],
        "scopeKey": library_scope_key(organization_id, team_id),
        "organizationId": organization_id,
        **({"Team": {"connect": {"id": team_id}}} if team_id else {}),
    }
    update_data = {
        "isDeleted": False,
        "isArchived": False,
        "name": marketplace["name"],
        "description": marketplace["description"],
        "imageUrl": marketplace["imageUrl"],
        **({"organizationId": organization_id, "teamId": team_id} if retag else {}),
    }
    return create_data, update_data


def _library_agent_where(graph_model: GraphModel, user_id: str, scope_key: str) -> dict:
    return {
        "userId_agentGraphId_agentGraphVersion_scopeKey": {
            "userId": user_id,
            "agentGraphId": graph_model.id,
            "agentGraphVersion": graph_model.version,
            "scopeKey": scope_key,
        }
    }


async def _upsert_library_agent(
    tx: prisma.Prisma,
    graph_model: GraphModel,
    user_id: str,
    create_data: dict,
    update_data: dict,
    include: dict,
) -> prisma.models.LibraryAgent:
    return await prisma.models.LibraryAgent.prisma(tx).upsert(
        where=_library_agent_where(graph_model, user_id, create_data["scopeKey"]),
        data={"create": create_data, "update": update_data},
        include=include,
    )


async def _create_or_restore_library_agent(
    graph_model: GraphModel,
    user_id: str,
    create_data: dict,
    update_data: dict,
    include: dict,
) -> prisma.models.LibraryAgent:
    try:
        return await prisma.models.LibraryAgent.prisma().create(
            data=create_data,
            include=include,
        )
    except prisma.errors.UniqueViolationError:
        added_agent = await prisma.models.LibraryAgent.prisma().update(
            where=_library_agent_where(graph_model, user_id, create_data["scopeKey"]),
            data=update_data,
            include=include,
        )
        if added_agent is None:
            raise NotFoundError(
                f"LibraryAgent for graph #{graph_model.id} "
                f"v{graph_model.version} not found after UniqueViolationError"
            )
        return added_agent
