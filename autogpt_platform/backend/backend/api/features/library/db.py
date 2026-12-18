import asyncio
import itertools
import logging
from collections.abc import Mapping
from typing import Any, Literal, LiteralString, NoReturn, Optional, cast

import fastapi
import prisma.enums
import prisma.errors
import prisma.models
import prisma.types
import pydantic
import sentry_sdk
from starlette.datastructures import Headers

import backend.api.features.store.image_gen as store_image_gen
import backend.api.features.store.media as store_media
import backend.data.graph as graph_db
import backend.data.integrations as integrations_db
from backend.api.features.library.exceptions import (
    FolderAlreadyExistsError,
    FolderValidationError,
    LibraryAgentInAnotherOrganizationError,
)
from backend.api.features.orgs.db import is_active_member, resolve_member_tenancy
from backend.api.features.store.store_listing_versions import (
    installable_store_version_where,
)
from backend.api.utils.validation_errors import bounded_validation_errors
from backend.data.db import get_database_schema, transaction
from backend.data.execution import get_graph_execution
from backend.data.expert_attribution import resolve_attributable_expert
from backend.data.graph import GraphSettings
from backend.data.includes import (
    AGENT_PRESET_INCLUDE,
    LIBRARY_FOLDER_INCLUDE,
    MAX_NODE_INPUT_OUTPUT_FETCH,
    library_agent_include,
)
from backend.data.model import CredentialsMetaInput, GraphInput
from backend.data.tenancy import (
    organization_filter,
    resource_role_refusal,
    tenancy_for_new_row,
    writable_organization_ids,
)
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.integrations.webhooks.graph_lifecycle_hooks import (
    before_graph_activate,
    clear_unowned_auto_credentials,
    on_graph_deactivate,
)
from backend.util.clients import get_scheduler_client
from backend.util.exceptions import (
    InvalidInputError,
    MissingConfigError,
    NotAuthorizedError,
    NotFoundError,
)
from backend.util.json import SafeJson
from backend.util.json import dumps as json_dumps
from backend.util.json import loads as json_loads
from backend.util.models import Pagination
from backend.util.product_analytics import track_listing_added_to_library
from backend.util.settings import Config
from backend.util.sql import escape_like
from backend.util.text_limits import (
    MAX_INSTRUCTIONS_LENGTH,
    MAX_LONG_NAME_LENGTH,
    MAX_NAME_LENGTH,
)
from backend.util.url_redaction import mask_credential

from . import model as library_model
from ._add_to_library import (
    add_graph_to_library,
    resolve_graph_model_for_library,
    resolve_store_version_for_library,
    restore_existing_library_agent,
)
from ._schedule_info import _fetch_schedule_info
from .embeddings import schedule_library_agent_embedding

logger = logging.getLogger(__name__)
config = Config()
integration_creds_manager = IntegrationCredentialsManager()

# What `create_preset` and `update_preset` will store. Bounded here rather than
# on `LibraryAgentPresetCreatable`, because `LibraryAgentPreset` reads stored
# rows through that model: a bound on it would make a row already over the
# bound unreadable. The text bounds are the graph's own, because
# `save_as_preset` and the legacy-trigger migration name a preset after its
# graph, so anything a graph can carry has to be storable here. How MANY
# inputs a preset holds is bounded by the read cap instead
# (`check_preset_input_count`), so a stored preset always comes back whole.
MAX_PRESET_INPUT_BYTES = 256 * 1024
MAX_PRESET_INPUT_VALUES = 5_000
MAX_PRESETS_PER_PAGE = 100
MAX_PRESET_NAME_LENGTH = MAX_LONG_NAME_LENGTH
MAX_PRESET_DESCRIPTION_LENGTH = MAX_INSTRUCTIONS_LENGTH


async def _fetch_execution_counts(user_id: str, graph_ids: list[str]) -> dict[str, int]:
    """Fetch execution counts per graph in a single batched query."""
    if not graph_ids:
        return {}
    rows = await prisma.models.AgentGraphExecution.prisma().group_by(
        by=["agentGraphId"],
        where={
            "userId": user_id,
            "agentGraphId": {"in": graph_ids},
            "isDeleted": False,
        },
        count=True,
    )
    return {
        row["agentGraphId"]: int((row.get("_count") or {}).get("_all") or 0)
        for row in rows
    }


async def list_library_agents(
    user_id: str,
    search_term: Optional[str] = None,
    published: Optional[bool] = None,
    favorite: Optional[bool] = None,
    sort_by: library_model.LibraryAgentSort = library_model.LibraryAgentSort.UPDATED_AT,
    page: int = 1,
    page_size: int = 50,
    include_executions: bool = False,
    folder_id: Optional[str] = None,
    include_root_only: bool = False,
    is_hidden: Optional[bool] = None,
    organization_id: Optional[str] = None,
    include_nodes: bool = False,
    folder_ids: list[str] | None = None,
) -> library_model.LibraryAgentResponse:
    """
    Retrieves a paginated list of LibraryAgent records for a given user.

    Args:
        user_id: The ID of the user whose LibraryAgents we want to retrieve.
        search_term: Optional string to filter agents by name/description.
        published: Allows filtering by marketplace publish status;
            `True` -> only published agents, `False` -> only unpublished agents.
        sort_by: Sorting field (createdAt, updatedAt, isFavorite, isCreatedByUser).
        page: Current page (1-indexed).
        page_size: Number of items per page.
        folder_id: Filter by folder ID. If provided, only returns agents in this folder.
        folder_ids: Only returns agents in one of these folders.
        include_root_only: If True, only returns agents without a folder (root-level).
        include_executions: Whether to include execution data for status calculation.
            Defaults to False for performance (UI fetches status separately).
            Set to True when accurate status/metrics are needed (e.g., agent generator).
        include_nodes: Whether to load graph nodes. Defaults to False for
            performance (the main library page fetches node-derived data
            separately). Set to True when node-derived fields are needed in the
            listing itself — e.g. ``has_external_trigger`` / ``trigger_setup_info``,
            which are False/None without nodes (used by the copilot to recognise
            webhook-trigger agents without re-reading the full graph).

    Returns:
        A LibraryAgentResponse containing the list of agents and pagination details.

    Raises:
        DatabaseError: If there is an issue fetching from Prisma.
    """
    logger.debug(
        f"Fetching library agents for user_id={user_id}, "
        f"search_term={repr(search_term)}, "
        f"sort_by={sort_by}, page={page}, page_size={page_size}"
    )

    if page < 1 or page_size < 1:
        logger.warning(f"Invalid pagination: page={page}, page_size={page_size}")
        raise InvalidInputError("Invalid pagination input")

    if search_term and len(search_term.strip()) > 100:
        logger.warning(f"Search term too long: {repr(search_term)}")
        raise InvalidInputError("Search term is too long")

    where_clause: prisma.types.LibraryAgentWhereInput = {
        "userId": user_id,
        "isDeleted": False,
        "isArchived": False,
    }
    # Library entries are personal bookmarks (per-user favorites/folders),
    # so org context scopes rather than shares: the caller's own rows in
    # the active org, plus untagged pre-backfill rows. Nested in AND so it
    # can't collide with the search OR-clause below.
    if organization_id is not None:
        where_clause["AND"] = [
            {
                "OR": [
                    {"organizationId": organization_id},
                    {"organizationId": None},
                ]
            }
        ]

    # Apply folder filter (skip when searching — search spans all folders)
    if folder_id is not None and not search_term:
        where_clause["folderId"] = folder_id
    elif folder_ids is not None and not search_term:
        where_clause["folderId"] = {"in": folder_ids}
    elif include_root_only and not search_term:
        where_clause["folderId"] = None

    # Apply isHidden filter
    if is_hidden is not None:
        where_clause["isHidden"] = is_hidden

    # Build search filter if applicable
    if search_term:
        pattern = escape_like(search_term)
        # Match both the snapshotted marketplace name/description (shown on the
        # card for downloaded agents) and the underlying graph's own values, so
        # searching the displayed title always finds the agent.
        where_clause["OR"] = [
            {"name": {"contains": pattern, "mode": "insensitive"}},
            {"description": {"contains": pattern, "mode": "insensitive"}},
            {
                "AgentGraph": {
                    "is": {"name": {"contains": pattern, "mode": "insensitive"}}
                }
            },
            {
                "AgentGraph": {
                    "is": {"description": {"contains": pattern, "mode": "insensitive"}}
                }
            },
        ]

    # Filter by favorite status
    if favorite is not None:
        where_clause["isFavorite"] = favorite

    # By graph, as a single read reports it: the entry follows every save of a
    # listed graph, so its own version may never have been submitted.
    if published is not None:
        listed = await _listed_graph_ids(where_clause)
        where_clause["agentGraphId"] = (
            {"in": listed} if published else {"not_in": listed}
        )

    order_by: (
        prisma.types.LibraryAgentOrderByInput
        | list[prisma.types.LibraryAgentOrderByInput]
        | None
    ) = None

    if sort_by == library_model.LibraryAgentSort.CREATED_AT:
        # The id breaks ties, so paging by offset neither skips nor repeats.
        order_by = [{"createdAt": "asc"}, {"id": "asc"}]
    elif sort_by == library_model.LibraryAgentSort.UPDATED_AT:
        order_by = {"updatedAt": "desc"}
    elif sort_by == library_model.LibraryAgentSort.LAST_RUN:
        # lastRunAt desc with never-run agents last, ordered by updatedAt among
        # themselves. Prisma Python's types omit the nulls option, but the query
        # engine honors it at runtime.
        order_by = cast(
            list[prisma.types.LibraryAgentOrderByInput],
            [
                {"lastRunAt": {"sort": "desc", "nulls": "last"}},
                {"updatedAt": "desc"},
            ],
        )

    async def page_with_execution_counts() -> (
        tuple[list[prisma.models.LibraryAgent], dict[str, int]]
    ):
        """The page, then its graphs' run counts, beside the total and the
        schedules: the counts need only the page."""
        agents = await prisma.models.LibraryAgent.prisma().find_many(
            where=where_clause,
            include=library_agent_include(
                user_id,
                include_nodes=include_nodes,
                include_executions=include_executions,
            ),
            order=order_by,
            skip=(page - 1) * page_size,
            take=page_size,
        )
        graph_ids = [a.agentGraphId for a in agents if a.agentGraphId]
        return agents, await _fetch_execution_counts(user_id, graph_ids)

    (library_agents, execution_counts), agent_count, schedule_info = (
        await asyncio.gather(
            page_with_execution_counts(),
            prisma.models.LibraryAgent.prisma().count(where=where_clause),
            _fetch_schedule_info(user_id),
        )
    )

    logger.debug(f"Retrieved {len(library_agents)} library agents for user #{user_id}")

    # Only pass valid agents to the response
    valid_library_agents: list[library_model.LibraryAgent] = []

    for agent in library_agents:
        try:
            library_agent = library_model.LibraryAgent.from_db(
                agent,
                execution_count_override=execution_counts.get(agent.agentGraphId),
                schedule_info=schedule_info,
            )
            valid_library_agents.append(library_agent)
        except Exception as e:
            # Skip this agent if there was an error
            logger.error(f"Error parsing LibraryAgent #{agent.id} from DB item: {e}")
            continue

    # Return the response with only valid agents
    return library_model.LibraryAgentResponse(
        agents=valid_library_agents,
        pagination=Pagination(
            total_items=agent_count,
            total_pages=(agent_count + page_size - 1) // page_size,
            current_page=page,
            page_size=page_size,
        ),
    )


async def _listed_graph_ids(where: prisma.types.LibraryAgentWhereInput) -> list[str]:
    """The graphs among these library entries with a live, approved listing."""
    entries = await prisma.models.LibraryAgent.prisma().find_many(
        where=where, distinct=["agentGraphId"]
    )
    listings = await prisma.models.StoreListing.prisma().find_many(
        where={
            "agentGraphId": {"in": [entry.agentGraphId for entry in entries]},
            "isDeleted": False,
            "hasApprovedVersion": True,
        }
    )
    return [listing.agentGraphId for listing in listings]


async def list_favorite_library_agents(
    user_id: str,
    search_term: Optional[str] = None,
    page: int = 1,
    page_size: int = 50,
) -> library_model.LibraryAgentResponse:
    """
    Retrieves a paginated list of favorite LibraryAgent records for a given user.

    Searching uses the same matching as `list_library_agents`, so the Favorites
    tab finds favorites that have not been paged in yet.

    Args:
        user_id: The ID of the user whose favorite LibraryAgents we want to retrieve.
        search_term: Optional string to filter favorites by name/description.
        page: Current page (1-indexed).
        page_size: Number of items per page.

    Returns:
        A LibraryAgentResponse containing the list of favorite agents and pagination details.

    Raises:
        DatabaseError: If there is an issue fetching from Prisma.
    """
    return await list_library_agents(
        user_id=user_id,
        search_term=search_term,
        favorite=True,
        sort_by=library_model.LibraryAgentSort.UPDATED_AT,
        page=page,
        page_size=page_size,
    )


async def get_library_agent(id: str, user_id: str) -> library_model.LibraryAgent:
    """
    Get a specific agent from the user's library.

    Args:
        id: ID of the library agent to retrieve.
        user_id: ID of the authenticated user.

    Returns:
        The requested LibraryAgent.

    Raises:
        NotFoundError: If the specified agent or its graph relation does not exist.
        DatabaseError: If there's an error during retrieval.
    """
    library_agent = await prisma.models.LibraryAgent.prisma().find_first(
        where={
            "id": id,
            "userId": user_id,
            "isDeleted": False,
        },
        include=library_agent_include(user_id),
    )

    if not library_agent:
        raise NotFoundError(f"Library agent #{id} not found")

    if not library_agent.AgentGraph:
        raise NotFoundError(f"Agent graph for library agent #{id} not found")

    store_listing, schedule_info, sub_graphs = await asyncio.gather(
        _fetch_store_listing(library_agent.AgentGraph.id),
        _fetch_schedule_info(user_id, graph_id=library_agent.AgentGraph.id),
        graph_db.get_sub_graphs(library_agent.AgentGraph),
    )

    return library_model.LibraryAgent.from_db(
        library_agent,
        sub_graphs=sub_graphs,
        store_listing=store_listing,
        schedule_info=schedule_info,
    )


async def _fetch_store_listing(graph_id: str) -> prisma.models.StoreListing | None:
    # Keyed on the graph, not its version: the owner's library agent follows
    # every save, and a later version is still the listed agent.
    return await prisma.models.StoreListing.prisma().find_first(
        where={
            "agentGraphId": graph_id,
            "isDeleted": False,
            "hasApprovedVersion": True,
        },
        include={"ActiveVersion": True, "CreatorProfile": True},
    )


async def get_library_agent_by_store_version_id(
    store_listing_version_id: str,
    user_id: str,
) -> library_model.LibraryAgent | None:
    """
    Get the library agent metadata for a given store listing version ID and user ID.
    """
    logger.debug(
        f"Getting library agent for store listing ID: {store_listing_version_id}"
    )

    store_listing_version = (
        await prisma.models.StoreListingVersion.prisma().find_unique(
            where={"id": store_listing_version_id},
        )
    )
    if not store_listing_version:
        logger.warning(f"Store listing version not found: {store_listing_version_id}")
        raise NotFoundError(
            f"Store listing version {store_listing_version_id} not found or invalid"
        )

    # Check if user already has this agent
    agent = await prisma.models.LibraryAgent.prisma().find_first(
        where={
            "userId": user_id,
            "agentGraphId": store_listing_version.agentGraphId,
            "agentGraphVersion": store_listing_version.agentGraphVersion,
            "isDeleted": False,
        },
        include=library_agent_include(user_id),
    )
    if not agent:
        return None
    schedule_info = await _fetch_schedule_info(user_id, graph_id=agent.agentGraphId)
    return library_model.LibraryAgent.from_db(agent, schedule_info=schedule_info)


async def get_library_agent_organizations(
    user_id: str, library_agent_ids: list[str]
) -> dict[str, str | None]:
    """The organization of each of the user's live library agents among these ids.

    Deleted entries and ids that aren't the user's are left out.
    """
    if not library_agent_ids:
        return {}
    rows = await prisma.models.LibraryAgent.prisma().find_many(
        where={"id": {"in": library_agent_ids}, "userId": user_id, "isDeleted": False}
    )
    return {row.id: row.organizationId for row in rows}


async def get_library_agent_organizations_by_any_id(
    user_id: str, agent_ids: list[str]
) -> dict[str, list[str | None]]:
    """The organization of every live library entry of the user's that each id
    names, as the entry's own id or as its graph's, in one read of the tags.

    Ids that name none are left out.
    """
    if not agent_ids:
        return {}
    rows = await prisma.models.LibraryAgent.prisma().find_many(
        where={
            "userId": user_id,
            "isDeleted": False,
            "OR": [{"id": {"in": agent_ids}}, {"agentGraphId": {"in": agent_ids}}],
        }
    )
    wanted = set(agent_ids)
    organizations: dict[str, list[str | None]] = {}
    for row in rows:
        for agent_id in wanted.intersection((row.id, row.agentGraphId)):
            organizations.setdefault(agent_id, []).append(row.organizationId)
    return organizations


async def get_library_agent_id_by_graph_id(
    user_id: str, graph_id: str, organization_id: str | None = None
) -> str | None:
    """Id-only lookup for building deep links (e.g. the expert run post) —
    no relation includes, no schedule info, unlike the full getter below.

    An archived entry counts. With ``organization_id`` only an entry in that
    organization or an untagged one does, as an External API call sees them.
    """
    where: prisma.types.LibraryAgentWhereInput = {
        "agentGraphId": graph_id,
        "userId": user_id,
        "isDeleted": False,
    }
    if organization_id is not None:
        where["OR"] = [{"organizationId": organization_id}, {"organizationId": None}]
    agent = await prisma.models.LibraryAgent.prisma().find_first(where=where)
    return agent.id if agent else None


async def get_library_agent_refs_by_graph_ids(
    user_id: str, graph_ids: list[str], *, include_deleted: bool = False
) -> list[library_model.LibraryAgentRef]:
    """Resolve display name + id for the given graphs in one query.

    Batched counterpart to :func:`get_library_agent_id_by_graph_id`, for
    callers (e.g. the morning briefing) that need to label a known handful
    of runs and would otherwise page through the whole library.

    ``@@unique([userId, agentGraphId, agentGraphVersion])`` allows several
    rows per graph, so exactly one ref per graph is returned — the newest
    version — instead of whichever row the DB happened to return last.

    With ``include_deleted`` a graph whose every library row was removed
    still resolves to its last name, marked ``is_deleted``; a live row
    always wins over a removed one.
    """
    if not graph_ids:
        return []
    where: prisma.types.LibraryAgentWhereInput = {
        "userId": user_id,
        "agentGraphId": {"in": graph_ids},
    }
    if not include_deleted:
        where["isDeleted"] = False
    agents = await prisma.models.LibraryAgent.prisma().find_many(
        where=where,
        order=[{"isDeleted": "desc"}, {"agentGraphVersion": "asc"}],
    )
    newest_by_graph = {
        agent.agentGraphId: library_model.LibraryAgentRef(
            id=agent.id,
            graph_id=agent.agentGraphId,
            name=agent.name or "",
            image_url=agent.imageUrl,
            is_deleted=agent.isDeleted,
        )
        for agent in agents
    }
    return list(newest_by_graph.values())


async def get_library_agent_by_graph_id(
    user_id: str,
    graph_id: str,
    graph_version: Optional[int] = None,
    include_archived: bool = False,
) -> library_model.LibraryAgent | None:
    filter: prisma.types.LibraryAgentWhereInput = {
        "agentGraphId": graph_id,
        "userId": user_id,
        "isDeleted": False,
    }
    if not include_archived:
        filter["isArchived"] = False
    if graph_version is not None:
        filter["agentGraphVersion"] = graph_version

    agent = await prisma.models.LibraryAgent.prisma().find_first(
        where=filter,
        include=library_agent_include(user_id),
    )
    if not agent:
        return None

    assert agent.AgentGraph  # make type checker happy
    # Include sub-graphs so we can make a full credentials input schema
    sub_graphs, schedule_info = await asyncio.gather(
        graph_db.get_sub_graphs(agent.AgentGraph),
        _fetch_schedule_info(user_id, graph_id=agent.agentGraphId),
    )
    return library_model.LibraryAgent.from_db(
        agent, sub_graphs=sub_graphs, schedule_info=schedule_info
    )


async def add_generated_agent_image(
    graph: graph_db.GraphBaseMeta,
    user_id: str,
    library_agent_id: str,
) -> Optional[prisma.models.LibraryAgent]:
    """
    Generates an image for the specified LibraryAgent and updates its record.
    """
    graph_id = graph.id

    # Use .jpeg here since we are generating JPEG images
    filename = f"agent_{graph_id}.jpeg"
    try:
        if not (image_url := await store_media.check_media_exists(user_id, filename)):
            # Generate agent image as JPEG
            image = await store_image_gen.generate_agent_image(graph, user_id)

            # Create UploadFile with the correct filename and content_type
            image_file = fastapi.UploadFile(
                file=image,
                filename=filename,
                headers=Headers({"content-type": "image/jpeg"}),
            )

            image_url = await store_media.upload_media(
                user_id=user_id, file=image_file, use_file_name=True
            )
    except Exception as e:
        logger.warning(f"Error generating and uploading agent image: {e}")
        return None

    return await prisma.models.LibraryAgent.prisma().update(
        where={"id": library_agent_id},
        data={"imageUrl": image_url},
    )


async def create_library_agent(
    graph: graph_db.GraphModel,
    user_id: str,
    hitl_safe_mode: bool = True,
    create_library_agents_for_sub_graphs: bool = True,
    folder_id: str | None = None,
    is_hidden: bool = False,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> list[library_model.LibraryAgent]:
    """
    Adds an agent to the user's library (LibraryAgent table).

    Args:
        agent: The agent/Graph to add to the library.
        user_id: The user to whom the agent will be added.
        hitl_safe_mode: Whether HITL blocks require manual review (default True).
            It seeds a new entry only; an existing entry keeps its settings.
        create_library_agents_for_sub_graphs: If True, creates LibraryAgent records for sub-graphs as well.

    Returns:
        The newly created LibraryAgent records.
        If the graph has sub-graphs, the parent graph will always be the first entry in the list.

    Raises:
        NotFoundError: If the specified agent does not exist.
        DatabaseError: If there's an error during creation or if image generation fails.
    """
    logger.info(
        f"Creating library agent for graph #{graph.id} v{graph.version}; user:<redacted>"
    )

    # Authorization: FK only checks existence, not ownership.
    # Verify the folder belongs to this user to prevent cross-user nesting.
    if folder_id:
        await get_folder(folder_id, user_id)

    # Library entries are the ADDING user's bookmarks: their tenancy is the
    # adder's active org (not the graph publisher's org — tagging with the
    # publisher's org would hide a marketplace add from the user's own org
    # context), or their personal org without one.
    # Read before the fallback below fills organization_id in.
    org_named = bool(organization_id)
    organization_id, team_id = await tenancy_for_new_row(
        user_id, organization_id, team_id
    )

    graph_entries = (
        [graph, *graph.sub_graphs] if create_library_agents_for_sub_graphs else [graph]
    )

    async with transaction() as tx:
        library_agents = await asyncio.gather(
            *(
                prisma.models.LibraryAgent.prisma(tx).upsert(
                    where={
                        "userId_agentGraphId_agentGraphVersion": {
                            "userId": user_id,
                            "agentGraphId": graph_entry.id,
                            "agentGraphVersion": graph_entry.version,
                        }
                    },
                    data={
                        "create": prisma.types.LibraryAgentCreateInput(
                            isCreatedByUser=(user_id == graph.user_id),
                            isHidden=is_hidden,
                            useGraphIsActiveVersion=True,
                            User={"connect": {"id": user_id}},
                            organizationId=organization_id,
                            **(
                                {"Team": {"connect": {"id": team_id}}}
                                if team_id
                                else {}
                            ),
                            AgentGraph={
                                "connect": {
                                    "graphVersionId": {
                                        "id": graph_entry.id,
                                        "version": graph_entry.version,
                                    }
                                }
                            },
                            settings=SafeJson(
                                GraphSettings(
                                    human_in_the_loop_safe_mode=hitl_safe_mode,
                                ).model_dump()
                            ),
                            **(
                                {"Folder": {"connect": {"id": folder_id}}}
                                if folder_id and graph_entry is graph
                                else {}
                            ),
                        ),
                        "update": {
                            "isDeleted": False,
                            "isArchived": False,
                            "isHidden": is_hidden,
                            "useGraphIsActiveVersion": True,
                            # Re-adding under a different active org re-tags the
                            # row — and resets the team alongside it, since a
                            # stale team from the previous org would point
                            # across tenants. A caller naming no org leaves
                            # both as they are.
                            **(
                                {
                                    "organizationId": organization_id,
                                    "Team": (
                                        {"connect": {"id": team_id}}
                                        if team_id
                                        else {"disconnect": True}
                                    ),
                                }
                                if org_named
                                else {}
                            ),
                            # Settings are the user's: restoring an entry keeps
                            # them, as the marketplace re-add does.
                            **(
                                {"Folder": {"connect": {"id": folder_id}}}
                                if folder_id and graph_entry is graph
                                else {}
                            ),
                        },
                    },
                    include=library_agent_include(
                        user_id, include_nodes=False, include_executions=False
                    ),
                )
                for graph_entry in graph_entries
            )
        )

    # Generate images for the main graph and sub-graphs, and refresh the
    # library-agent embedding so the create-time similarity gate can find
    # this agent next time the user describes a goal.
    for agent, graph in zip(library_agents, graph_entries):
        asyncio.create_task(add_generated_agent_image(graph, user_id, agent.id))
        schedule_library_agent_embedding(agent.id, user_id, graph)

    schedule_info = await _fetch_schedule_info(user_id)
    return [
        library_model.LibraryAgent.from_db(agent, schedule_info=schedule_info)
        for agent in library_agents
    ]


async def update_agent_version_in_library(
    user_id: str,
    agent_graph_id: str,
    agent_graph_version: int,
    *,
    library_agent_id: Optional[str] = None,
    organization_ids: Optional[frozenset[str | None]] = None,
) -> library_model.LibraryAgent:
    """
    Updates the agent version in the library for any agent owned by the user.

    Args:
        user_id: Owner of the LibraryAgent.
        agent_graph_id: The agent graph's ID to update.
        agent_graph_version: The new version of the agent graph.
        library_agent_id: The entry to move; without it, the user's first
            entry for the graph.
        organization_ids: Confine the change to entries tagged with these
            organizations (None for untagged ones), so that a call acting in
            one organization moves only its own entry and removes none of
            another's, and onto none of the user's own versions outside them.

    Raises:
        DatabaseError: If there's an error with the update.
        NotFoundError: If no library agent is found for this user and agent,
            or the target version doesn't exist or is another user's that
            isn't approved in the marketplace.
        LibraryAgentInAnotherOrganizationError: If the target version is in
            the user's library in an organization outside ``organization_ids``.
        NotAuthorizedError: If the target version is one of the user's own,
            outside ``organization_ids``.
    """
    logger.debug(
        f"Updating agent version in library for user #{user_id}, "
        f"agent #{agent_graph_id} v{agent_graph_version}"
    )
    entry: prisma.types.LibraryAgentWhereInput = {
        "userId": user_id,
        "agentGraphId": agent_graph_id,
    }
    if library_agent_id is not None:
        entry["id"] = library_agent_id
    if organization_ids is not None:
        entry["AND"] = [
            cast(
                prisma.types.LibraryAgentWhereInput,
                organization_filter(organization_ids),
            )
        ]
    async with transaction() as tx:
        await _assert_target_version(
            tx, user_id, agent_graph_id, agent_graph_version, organization_ids
        )
        library_agent = await prisma.models.LibraryAgent.prisma(tx).find_first_or_raise(
            where=entry
        )

        # An entry is unique per user, graph and version, so one already on
        # the target version gives way; another organization's isn't this
        # call's to remove.
        conflicts = await prisma.models.LibraryAgent.prisma(tx).find_many(
            where={
                "userId": user_id,
                "agentGraphId": agent_graph_id,
                "agentGraphVersion": agent_graph_version,
                "id": {"not": library_agent.id},
            }
        )
        if organization_ids is not None and any(
            conflict.organizationId not in organization_ids for conflict in conflicts
        ):
            raise LibraryAgentInAnotherOrganizationError(
                f"Version {agent_graph_version} of this agent is already in your "
                "library in another organization"
            )
        if conflicts:
            await prisma.models.LibraryAgent.prisma(tx).delete_many(
                where={"id": {"in": [conflict.id for conflict in conflicts]}}
            )

        lib = await prisma.models.LibraryAgent.prisma(tx).update(
            where={"id": library_agent.id},
            data={
                "AgentGraph": {
                    "connect": {
                        "graphVersionId": {
                            "id": agent_graph_id,
                            "version": agent_graph_version,
                        }
                    },
                },
            },
            include=library_agent_include(user_id),
        )

    if lib is None:
        raise NotFoundError(
            f"Failed to update library agent for {agent_graph_id} v{agent_graph_version}"
        )

    sub_graphs = (
        await graph_db.get_sub_graphs(lib.AgentGraph) if lib.AgentGraph else None
    )
    schedule_info = await _fetch_schedule_info(user_id, graph_id=agent_graph_id)
    library_agent = library_model.LibraryAgent.from_db(
        lib, sub_graphs=sub_graphs, schedule_info=schedule_info
    )

    # Re-embed so name/description/instructions changes are reflected in
    # similarity search results before the next create-time gate runs.
    assert lib.AgentGraph is not None  # for type checker
    schedule_library_agent_embedding(library_agent.id, user_id, lib.AgentGraph)

    return library_agent


async def create_graph_in_library(
    graph: graph_db.Graph,
    user_id: str,
    folder_id: str | None = None,
    is_hidden: bool = False,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> tuple[graph_db.GraphModel, library_model.LibraryAgent]:
    """Create a new graph and add it to the user's library.

    Without ``organization_id`` the graph and its library entry go to the
    user's personal org.

    A graph ID belonging to somebody else makes the new graph a copy of
    theirs, such as one Otto saves from the JSON of their workflow: the
    sub-graph nodes it inherited that name one of the user's own graphs are
    blanked, and ones the user added are kept (see
    `graph_db.clear_sub_graph_refs_owned_by`).
    """
    if await graph_db.graph_owner_id(graph.id) not in (None, user_id):
        await graph_db.clear_sub_graph_refs_owned_by(
            graph, user_id, edited_from=graph.id
        )
    graph.version = 1
    graph_model = graph_db.make_graph_model(graph, user_id)
    graph_model.reassign_ids(user_id=user_id, reassign_graph_id=True)

    # Validate credentials (and clean stale optional ones) BEFORE
    # persisting so a credential issue can't leave the graph and library
    # agent half-saved. Raises GraphActivationError for the caller to map
    # to a user-friendly response.
    if graph_model.is_active:
        graph_model = await before_graph_activate(graph_model, user_id=user_id)
    else:
        await clear_unowned_auto_credentials(graph_model, user_id)

    # Resolved once, so the graph and its library entry can't land in
    # different orgs.
    organization_id, team_id = await tenancy_for_new_row(
        user_id, organization_id, team_id
    )
    created_graph = await graph_db.create_graph(
        graph_model, user_id, organization_id=organization_id, team_id=team_id
    )

    library_agents = await create_library_agent(
        graph=created_graph,
        user_id=user_id,
        create_library_agents_for_sub_graphs=False,
        folder_id=folder_id,
        is_hidden=is_hidden,
        organization_id=organization_id,
        team_id=team_id,
    )

    return created_graph, library_agents[0]


async def update_graph_in_library(
    graph: graph_db.Graph,
    user_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
    move_webhook_presets: bool = True,
) -> tuple[graph_db.GraphModel, library_model.LibraryAgent]:
    """Create a new version of an existing graph and update the library entry.

    ``organization_id``/``team_id`` tag the new version; without them it joins
    the org and team of the graph's newest version, if the user still belongs
    there, and otherwise goes to the user's personal org and its default team
    (``resolve_default_tenancy``, or ``create_graph``'s own fallback when the
    graph has no org, as one made before orgs has none). The library entry
    moves with it, so the version's org lists it.
    A call acting in ``organization_id`` may only version a graph whose
    versions are all the user's, within the organizations it may change
    (``writable_organization_ids``), and moves only their library entries and
    webhook presets.
    ``move_webhook_presets`` False leaves the user's webhook presets on the
    versions they run now.
    A graph ID belonging to somebody else is saved as the caller's own copy.
    """
    if await graph_db.graph_owner_id(graph.id) not in (None, user_id):
        return await fork_graph_in_library(
            graph,
            user_id,
            forked_from_version=graph.version,
            organization_id=organization_id,
            team_id=team_id,
        )

    organization_ids = (
        await writable_organization_ids(user_id, organization_id)
        if organization_id is not None
        else None
    )
    if organization_ids is not None:
        await graph_db.assert_graph_within(graph.id, user_id, organization_ids)

    existing_versions = await graph_db.get_graph_all_versions(graph.id, user_id)
    current_active_version = (
        next((v for v in existing_versions if v.is_active), None)
        if existing_versions
        else None
    )
    graph.version = (
        max(v.version for v in existing_versions) + 1 if existing_versions else 1
    )
    if organization_id is None and existing_versions:
        # A caller naming no org, such as a chat in the web app: the version
        # stays where the graph lives, which the personal org may not be.
        newest = max(existing_versions, key=lambda v: v.version)
        organization_id, team_id = await resolve_member_tenancy(
            user_id, newest.organization_id, newest.team_id
        )

    graph_model = graph_db.make_graph_model(graph, user_id)
    graph_model.reassign_ids(user_id=user_id, reassign_graph_id=False)

    # Validate BEFORE persisting so a credential issue can't leave the new
    # version half-saved. Raises GraphActivationError for the caller.
    if graph_model.is_active:
        graph_model = await before_graph_activate(graph_model, user_id=user_id)
    else:
        await clear_unowned_auto_credentials(graph_model, user_id)

    created_graph = await graph_db.create_graph(
        graph_model, user_id, organization_id=organization_id, team_id=team_id
    )

    library_agent = await get_library_agent_by_graph_id(
        user_id, created_graph.id, include_archived=True
    )
    if not library_agent:
        raise NotFoundError(f"Library agent not found for graph {created_graph.id}")

    library_agent = await update_agent_version_in_library(
        user_id,
        created_graph.id,
        created_graph.version,
        organization_ids=organization_ids,
    )
    # Here, not in update_agent_version_in_library: that also moves an entry
    # onto someone else's marketplace version, whose org it must never take.
    library_agent = await _move_entry_to_version_tenancy(library_agent, created_graph)

    if created_graph.is_active:
        await graph_db.set_graph_active_version(
            graph_id=created_graph.id,
            version=created_graph.version,
            user_id=user_id,
        )
        if current_active_version:
            await on_graph_deactivate(current_active_version, user_id=user_id)

        # Migrate webhook-attached presets to the new version so that
        # existing webhook URLs continue to trigger the latest agent version.
        # This path is only reached from the CoPilot/Otto agent-update
        # flow, which has no user-facing channel for skipped-preset warnings,
        # so the migration result is intentionally discarded here. Skipped
        # presets are surfaced on the interactive graph-activation endpoints
        # (update_graph / set_graph_active_version) instead. A moved preset
        # keeps its org and team, which its webhook shares; its runs go where
        # the user may run (resolve_member_tenancy in add_graph_execution).
        if move_webhook_presets and created_graph.webhook_input_node:
            await migrate_webhook_presets_to_new_version(
                user_id=user_id,
                new_graph=created_graph,
                organization_ids=organization_ids,
            )

    return created_graph, library_agent


async def _move_entry_to_version_tenancy(
    entry: library_model.LibraryAgent, version: graph_db.GraphModel
) -> library_model.LibraryAgent:
    """Give a library entry the org and team of the version it now runs.

    Moving to another org also takes it out of a folder of the old one, whose
    folder tree the new org doesn't show. Only while the entry still runs
    *version*: a newer save that moved it on has tagged it for its own.
    """
    organization_id, team_id = version.organization_id, version.team_id
    if not organization_id or (entry.organization_id, entry.team_id) == (
        organization_id,
        team_id,
    ):
        return entry
    leaves_folder = False
    if entry.folder_id and entry.organization_id != organization_id:
        folder = await prisma.models.LibraryFolder.prisma().find_unique(
            where={"id": entry.folder_id}
        )
        leaves_folder = folder is None or folder.organizationId not in (
            None,
            organization_id,
        )
    moved = await prisma.models.LibraryAgent.prisma().update_many(
        where={"id": entry.id, "agentGraphVersion": version.version},
        data={
            "organizationId": organization_id,
            "teamId": team_id,
            **({"folderId": None} if leaves_folder else {}),
        },
    )
    if not moved:
        return entry
    return entry.model_copy(
        update={
            "organization_id": organization_id,
            "team_id": team_id,
            **({"folder_id": None, "folder_name": None} if leaves_folder else {}),
        }
    )


async def fork_graph_in_library(
    graph: graph_db.Graph,
    user_id: str,
    forked_from_version: int,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> tuple[graph_db.GraphModel, library_model.LibraryAgent]:
    """Save *graph* as a new graph in the user's library, forked from version
    *forked_from_version* of the graph ID it carries, which belongs to
    somebody else.

    Sub-graph nodes it inherited that name one of the user's own graphs are
    blanked; ones the user added are kept (see `create_graph_in_library`).
    """
    logger.info(
        f"Saving graph {graph.id} v{forked_from_version} as a fork for user {user_id}"
    )
    graph.forked_from_id = graph.id
    graph.forked_from_version = forked_from_version
    source = await graph_db.get_graph(
        graph.id, forked_from_version, user_id, include_subgraphs=True
    )
    # The caller sends the sub-graphs; only those of the copied version have a source.
    copied = {(sub.id, sub.version) for sub in source.sub_graphs} if source else set()
    graph_db.record_copy_sources(
        sub for sub in graph.sub_graphs if (sub.id, sub.version) in copied
    )
    graph.name = graph_db.fork_name(graph.name)
    return await create_graph_in_library(
        graph, user_id, organization_id=organization_id, team_id=team_id
    )


async def _assert_target_version(
    tx: prisma.Prisma,
    user_id: str,
    graph_id: str,
    version: int,
    organization_ids: Optional[frozenset[str | None]],
) -> None:
    """Refuse a graph version the user may not point a library entry at.

    Any of their own, within *organization_ids* when given: running the entry
    runs that version, billed where the entry is. Of another user's, a
    marketplace agent's, only one that adding it to the library would install
    (the same predicate): a version in the library that was ever submitted can
    be read, run and forked, so pointing at a pending or rejected one would
    unlock it. A refused version of another user's answers as a missing one
    does, so neither shows which versions exist.
    """
    not_found = NotFoundError(f"Graph #{graph_id} v{version} not found")
    target = await prisma.models.AgentGraph.prisma(tx).find_unique(
        where={"graphVersionId": {"id": graph_id, "version": version}}
    )
    if target is None:
        raise not_found
    if target.userId != user_id:
        installable = await prisma.models.StoreListingVersion.prisma(tx).find_first(
            where={
                "agentGraphId": graph_id,
                "agentGraphVersion": version,
                **installable_store_version_where(),
            }
        )
        if installable is None:
            raise not_found
        return
    if organization_ids is not None and target.organizationId not in organization_ids:
        raise NotAuthorizedError(
            f"Version {version} of this agent is in another organization; "
            "choose it with a credential for that organization"
        )


async def update_library_agent(
    library_agent_id: str,
    user_id: str,
    auto_update_version: Optional[bool] = None,
    graph_version: Optional[int] = None,
    is_favorite: Optional[bool] = None,
    is_archived: Optional[bool] = None,
    is_hidden: Optional[bool] = None,
    is_deleted: Optional[Literal[False]] = None,
    settings: Optional[GraphSettings] = None,
    folder_id: Optional[str] = None,
    organization_ids: Optional[frozenset[str | None]] = None,
) -> library_model.LibraryAgent:
    """
    Updates the specified LibraryAgent record.

    Args:
        library_agent_id: The ID of the LibraryAgent to update.
        user_id: The owner of this LibraryAgent.
        auto_update_version: Whether the agent should auto-update to active version.
        graph_version: Specific graph version to update to.
        is_favorite: Whether this agent is marked as a favorite.
        is_archived: Whether this agent is archived.
        settings: User-specific settings for this library agent.
        folder_id: Folder ID to move agent to (None to skip).
        organization_ids: With ``graph_version``, the organizations whose
            entries the change may touch; see ``update_agent_version_in_library``.

    Returns:
        The updated LibraryAgent.

    Raises:
        NotFoundError: If the specified LibraryAgent does not exist.
        DatabaseError: If there's an error in the update operation.
    """
    logger.debug(
        f"Updating library agent {library_agent_id} for user {user_id} with "
        f"auto_update_version={auto_update_version}, graph_version={graph_version}, "
        f"is_favorite={is_favorite}, is_archived={is_archived}, settings={settings}"
    )
    update_fields: prisma.types.LibraryAgentUpdateManyMutationInput = {}
    if auto_update_version is not None:
        update_fields["useGraphIsActiveVersion"] = auto_update_version
    if is_favorite is not None:
        update_fields["isFavorite"] = is_favorite
    if is_archived is not None:
        update_fields["isArchived"] = is_archived
    if is_hidden is not None:
        update_fields["isHidden"] = is_hidden
    if is_deleted is not None:
        if is_deleted is True:
            raise RuntimeError(
                "Use delete_library_agent() to (soft-)delete library agents"
            )
        update_fields["isDeleted"] = is_deleted
    if settings is not None:
        existing_agent = await get_library_agent(id=library_agent_id, user_id=user_id)
        current_settings_dict = (
            existing_agent.settings.model_dump() if existing_agent.settings else {}
        )
        new_settings = settings.model_dump(exclude_unset=True)
        merged_settings = {**current_settings_dict, **new_settings}
        update_fields["settings"] = SafeJson(merged_settings)
    if folder_id is not None:
        # Authorization: FK only checks existence, not ownership.
        # Verify the folder belongs to this user to prevent cross-user nesting.
        await get_folder(folder_id, user_id)
        update_fields["folderId"] = folder_id

    # If graph_version is provided, update to that specific version
    if graph_version is not None:
        # Apply any other field updates first so they aren't lost
        if update_fields:
            await prisma.models.LibraryAgent.prisma().update_many(
                where={"id": library_agent_id, "userId": user_id},
                data=update_fields,
            )
        # Get the current agent to find its graph_id
        agent = await get_library_agent(id=library_agent_id, user_id=user_id)
        # Update to the specified version using existing function
        return await update_agent_version_in_library(
            user_id=user_id,
            agent_graph_id=agent.graph_id,
            agent_graph_version=graph_version,
            library_agent_id=library_agent_id,
            organization_ids=organization_ids,
        )

    # Otherwise, just update the simple fields
    if not update_fields:
        raise ValueError("No values were passed to update")

    n_updated = await prisma.models.LibraryAgent.prisma().update_many(
        where={"id": library_agent_id, "userId": user_id},
        data=update_fields,
    )
    if n_updated < 1:
        raise NotFoundError(f"Library agent {library_agent_id} not found")

    return await get_library_agent(
        id=library_agent_id,
        user_id=user_id,
    )


async def delete_library_agent(
    library_agent_id: str, user_id: str, soft_delete: bool = True
) -> None:
    # First get the agent to find the graph_id for cleanup
    library_agent = await prisma.models.LibraryAgent.prisma().find_unique(
        where={"id": library_agent_id}, include={"AgentGraph": True}
    )

    if not library_agent or library_agent.userId != user_id:
        raise NotFoundError(f"Library agent #{library_agent_id} not found")

    graph_id = library_agent.agentGraphId

    # Clean up everything that drives this agent BEFORE deleting it, so
    # nothing keeps firing against a half-deleted agent (schedules, webhooks,
    # and the trigger agents that exist solely to run it).
    await _cleanup_schedules_for_graph(graph_id=graph_id, user_id=user_id)
    await _cleanup_webhooks_for_graph(graph_id=graph_id, user_id=user_id)
    # A trigger agent is a hidden agent whose graph runs this (action) agent
    # via an AgentExecutorBlock; once the action agent is gone it has no
    # purpose and is never shown on its own, so it must be cleaned up too.
    # Skip when deleting a hidden agent — triggers don't have triggers, which
    # also bounds the recursion at one level.
    if not library_agent.isHidden:
        await _cleanup_trigger_agents_for_graph(
            action_graph_id=graph_id, user_id=user_id, soft_delete=soft_delete
        )

    # Delete the library agent after cleanup
    if soft_delete:
        deleted_count = await prisma.models.LibraryAgent.prisma().update_many(
            where={"id": library_agent_id, "userId": user_id},
            data={"isDeleted": True},
        )
    else:
        deleted_count = await prisma.models.LibraryAgent.prisma().delete_many(
            where={"id": library_agent_id, "userId": user_id}
        )

    if deleted_count < 1:
        raise NotFoundError(f"Library agent #{library_agent_id} not found")


async def _cleanup_trigger_agents_for_graph(
    action_graph_id: str, user_id: str, soft_delete: bool
) -> None:
    """Delete hidden trigger agents that exist only to drive the given action
    agent.

    Trigger agents reference their action (parent) agent via an
    AgentExecutorBlock ``graph_id``. When the action agent is deleted they're
    orphaned — and since they're never listed on their own, they'd linger
    invisibly. Delete each trigger whose ONLY AgentExecutorBlock sink is the
    deleted action agent; keep any trigger that also drives a different agent.
    """
    triggers = await prisma.models.LibraryAgent.prisma().find_many(
        where=_trigger_agent_where(user_id, action_graph_id),
    )

    for trigger in triggers:
        if await _trigger_targets_other_graph(
            trigger_graph_id=trigger.agentGraphId,
            trigger_graph_version=trigger.agentGraphVersion,
            action_graph_id=action_graph_id,
            user_id=user_id,
        ):
            logger.info(
                "Keeping trigger agent %s — it drives agents other than %s",
                trigger.id,
                action_graph_id,
            )
            continue
        try:
            await delete_library_agent(
                library_agent_id=trigger.id,
                user_id=user_id,
                soft_delete=soft_delete,
            )
            logger.info(
                "Deleted trigger agent %s orphaned by action agent %s",
                trigger.id,
                action_graph_id,
            )
        except NotFoundError:
            # Already gone (e.g. concurrent delete) — nothing to do.
            pass


async def _trigger_targets_other_graph(
    trigger_graph_id: str,
    trigger_graph_version: int,
    action_graph_id: str,
    user_id: str,
) -> bool:
    """Whether the trigger agent drives any action agent OTHER than the one
    being deleted — i.e. has an AgentExecutorBlock whose ``graph_id`` is set
    and differs from ``action_graph_id``. Such triggers are kept; the deleted
    agent isn't their only sink. A node with no ``graph_id`` is malformed and
    doesn't count as a distinct target, so it never keeps an orphan alive."""
    executor_nodes = await prisma.models.AgentNode.prisma().find_many(
        where={
            "agentGraphId": trigger_graph_id,
            "agentGraphVersion": trigger_graph_version,
            "agentBlockId": _AGENT_EXECUTOR_BLOCK_ID,
            # Defense-in-depth: scope to the owner. The caller already found
            # this trigger under the same user, so this is belt-and-braces.
            "AgentGraph": {"is": {"userId": user_id}},
        },
    )
    targets = {dict(node.constantInput).get("graph_id") for node in executor_nodes}
    return any(target and target != action_graph_id for target in targets)


async def _cleanup_schedules_for_graph(graph_id: str, user_id: str) -> None:
    """
    Clean up all schedules for a specific graph and user.

    Args:
        graph_id: The ID of the graph
        user_id: The ID of the user
    """
    scheduler_client = get_scheduler_client()
    schedules = await scheduler_client.get_graph_execution_schedules(
        graph_id=graph_id, user_id=user_id
    )

    for schedule in schedules:
        try:
            await scheduler_client.delete_schedule(
                schedule_id=schedule.id, user_id=user_id
            )
            logger.info(f"Deleted schedule {schedule.id} for graph {graph_id}")
        except Exception:
            logger.exception(
                f"Failed to delete schedule {schedule.id} for graph {graph_id}"
            )


async def _cleanup_webhooks_for_graph(graph_id: str, user_id: str) -> None:
    """
    Clean up webhook connections for a specific graph and user.
    Unlinks webhooks from this graph and deletes them if no other triggers remain.

    Args:
        graph_id: The ID of the graph
        user_id: The ID of the user
    """
    # Find all webhooks that trigger nodes in this graph
    webhooks = await integrations_db.find_webhooks_by_graph_id(
        graph_id=graph_id, user_id=user_id
    )

    for webhook in webhooks:
        try:
            # Unlink webhook from this graph's nodes and presets
            await integrations_db.unlink_webhook_from_graph(
                webhook_id=webhook.id, graph_id=graph_id, user_id=user_id
            )
            logger.info(
                f"Unlinked webhook {mask_credential(webhook.id)} from graph {graph_id}"
            )
        except Exception:
            logger.exception(
                f"Failed to unlink webhook {mask_credential(webhook.id)} from graph {graph_id}"
            )


async def cleanup_graph_for_permanent_delete(graph_id: str, user_id: str) -> None:
    """Stop everything that drives the user's graph before it is permanently
    deleted: the same schedule, webhook and trigger-agent cleanup that
    `delete_library_agent` does for a library entry. The library entries and
    presets themselves are removed with the graph by
    `graph_db.delete_graph_permanently`."""
    await _cleanup_schedules_for_graph(graph_id=graph_id, user_id=user_id)
    await _cleanup_webhooks_for_graph(graph_id=graph_id, user_id=user_id)
    await _cleanup_trigger_agents_for_graph(
        action_graph_id=graph_id, user_id=user_id, soft_delete=False
    )


async def is_store_listing_version_available_for_install(
    store_listing_version_id: str,
    *,
    tx: prisma.Prisma | None = None,
    lock_rows: bool = False,
) -> bool:
    """Validate one exact marketplace version for a library install.

    Both the preflight and transactional revalidation use this query. The
    shared row lock blocks withdrawal while permitting concurrent installs of
    the same popular listing.
    """
    if lock_rows and tx is None:
        raise ValueError("lock_rows requires a transaction client")

    schema = get_database_schema()
    schema_prefix = f'"{schema}".' if schema != "public" else ""
    lock_clause = "FOR SHARE OF slv, sl" if lock_rows else ""
    query = cast(
        LiteralString,
        """
        SELECT slv.id
        FROM {schema_prefix}"StoreListingVersion" AS slv
        JOIN {schema_prefix}"StoreListing" AS sl
          ON sl.id = slv."storeListingId"
        WHERE slv.id = $1
          AND slv."isDeleted" = false
          AND slv."isAvailable" = true
          AND slv."submissionStatus" = 'APPROVED'
          AND sl."isDeleted" = false
        {lock_clause}
        """.format(
            schema_prefix=schema_prefix, lock_clause=lock_clause
        ),
    )
    client = tx if tx is not None else prisma.get_client()
    rows = await client.query_raw(query, store_listing_version_id)
    return bool(rows)


async def add_store_agent_to_library(
    store_listing_version_id: str,
    user_id: str,
    *,
    track_listing_added: bool = True,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> library_model.LibraryAgent:
    """Adds a marketplace agent to the user's library.

    ``track_listing_added`` sends ``listing_added_to_library`` on a first-time
    add. Pass ``False`` when the system installs the agent on the user's
    behalf (an expert's preloads or workflows), which is not the user adding
    a listing.

    With ``organization_id`` a new entry is tagged with it (and ``team_id``),
    and an existing entry in another organization raises
    ``LibraryAgentInAnotherOrganizationError`` rather than being restored.

    See also: `add_store_agent_to_library_as_admin()` which uses
    `get_graph_as_admin` to bypass marketplace status checks for admin review.
    """
    return await _add_store_agent_to_library(
        store_listing_version_id,
        user_id,
        tx=None,
        track_listing_added=track_listing_added,
        organization_id=organization_id,
        team_id=team_id,
    )


async def add_store_agent_to_library_in_transaction(
    store_listing_version_id: str,
    user_id: str,
    tx: prisma.Prisma,
    *,
    organization_id: str,
    team_id: str | None,
) -> library_model.LibraryAgent:
    """Add a marketplace agent using the caller's transaction.

    Sends no ``listing_added_to_library``: the caller may still roll back, and
    the upsert cannot tell a first-time add from a restore. The caller resolves
    the tenancy (``tenancy_for_new_row``) before opening the transaction.
    """
    return await _add_store_agent_to_library(
        store_listing_version_id,
        user_id,
        tx=tx,
        track_listing_added=False,
        organization_id=organization_id,
        team_id=team_id,
    )


async def _add_store_agent_to_library(
    store_listing_version_id: str,
    user_id: str,
    *,
    tx: prisma.Prisma | None,
    track_listing_added: bool,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> library_model.LibraryAgent:
    logger.debug(
        "Adding agent from store listing version #%s to library for user #%s",
        store_listing_version_id,
        user_id,
    )
    store_listing_version = await resolve_store_version_for_library(
        store_listing_version_id, admin=False, tx=tx
    )
    if tx is None:
        # The transactional path upserts instead, so an existing entry is
        # restored atomically with the caller's other writes.
        existing = await restore_existing_library_agent(
            store_listing_version, user_id, organization_id=organization_id
        )
        if existing is not None:
            return existing
    graph_model = await resolve_graph_model_for_library(
        store_listing_version, user_id, admin=False, tx=tx
    )
    library_agent = await add_graph_to_library(
        graph_model,
        user_id,
        store_listing_version,
        tx=tx,
        organization_id=organization_id,
        team_id=team_id,
    )
    if track_listing_added:
        track_listing_added_to_library(
            user_id=user_id,
            store_listing_version_id=store_listing_version.id,
            graph_id=graph_model.id,
            library_agent_id=library_agent.id,
        )
    return library_agent


async def add_store_agent_to_library_as_admin(
    store_listing_version_id: str, user_id: str
) -> library_model.LibraryAgent:
    """Admin variant that uses `get_graph_as_admin` to bypass marketplace
    APPROVED-only checks, allowing admins to add pending agents for review."""
    logger.warning(
        f"ADMIN adding agent from store listing version "
        f"#{store_listing_version_id} to library for user #{user_id}"
    )
    store_listing_version = await resolve_store_version_for_library(
        store_listing_version_id, admin=True
    )
    existing = await restore_existing_library_agent(store_listing_version, user_id)
    if existing is not None:
        return existing
    graph_model = await resolve_graph_model_for_library(
        store_listing_version, user_id, admin=True
    )
    return await add_graph_to_library(graph_model, user_id, store_listing_version)


##############################################
############ Folder DB Functions #############
##############################################

FOLDER_LIMIT_HIT = "Library folder limit reached"

MAX_FOLDER_DEPTH = 32
MAX_FOLDERS_PER_USER = 1_000


async def list_folders(
    user_id: str,
    parent_id: Optional[str] = None,
    include_relations: bool = True,
    organization_id: Optional[str] = None,
) -> list[library_model.LibraryFolder]:
    """
    Lists folders for a user, optionally filtered by parent.

    Args:
        user_id: The ID of the user.
        parent_id: If provided, only returns folders with this parent.
                   If None, returns root-level folders.
        include_relations: Whether to include agent and subfolder relations for counts.

    Returns:
        A list of LibraryFolder objects.
    """
    logger.debug(f"Listing folders for user #{user_id}, parent_id={parent_id}")

    folders = await _fetch_user_folders(
        user_id,
        extra_where={"parentId": parent_id},
        include_relations=include_relations,
        organization_id=organization_id,
    )

    return [
        library_model.LibraryFolder.from_db(
            folder,
            agent_count=len(folder.LibraryAgents) if folder.LibraryAgents else 0,
            subfolder_count=len(folder.Children) if folder.Children else 0,
        )
        for folder in folders
    ]


async def get_folder_tree(
    user_id: str,
    organization_id: Optional[str] = None,
) -> list[library_model.LibraryFolderTree]:
    """
    Gets the full folder tree for a user.

    Args:
        user_id: The ID of the user.

    Returns:
        A list of LibraryFolderTree objects (root folders with nested children).
    """
    logger.debug(f"Getting folder tree for user #{user_id}")

    # Fetch all folders for the user
    all_folders = await _fetch_user_folders(user_id, organization_id=organization_id)

    # Build a map of folder ID to folder data
    folder_map: dict[str, library_model.LibraryFolderTree] = {
        folder.id: library_model.LibraryFolderTree(
            **library_model.LibraryFolder.from_db(
                folder,
                agent_count=len(folder.LibraryAgents) if folder.LibraryAgents else 0,
                subfolder_count=len(folder.Children) if folder.Children else 0,
            ).model_dump(),
            children=[],
        )
        for folder in all_folders
    }

    # Build the tree structure; a folder stored deeper than MAX_FOLDER_DEPTH
    # (from before the limit, or two racing moves) is listed at the top level.
    depths = _folder_depths({f.id: f.parentId for f in all_folders})
    root_folders: list[library_model.LibraryFolderTree] = []
    for folder in all_folders:
        tree_folder = folder_map[folder.id]
        # A loop in stored parentage numbers one folder past the cap and the next
        # from 1, so only a parent exactly one level up keeps the nesting bounded.
        if (
            folder.parentId
            and folder.parentId in folder_map
            and depths[folder.id] <= MAX_FOLDER_DEPTH
            and depths[folder.parentId] == depths[folder.id] - 1
        ):
            folder_map[folder.parentId].children.append(tree_folder)
        else:
            root_folders.append(tree_folder)

    return root_folders


async def _fetch_user_folders(
    user_id: str,
    extra_where: Optional[prisma.types.LibraryFolderWhereInput] = None,
    include_relations: bool = True,
    organization_id: Optional[str] = None,
) -> list[prisma.models.LibraryFolder]:
    """
    Shared helper to fetch folders for a user with consistent query params.

    Args:
        user_id: The ID of the user.
        extra_where: Additional where-clause filters to merge in.
        include_relations: Whether to include LibraryAgents and Children relations
            (used to derive counts via len(); Prisma Python has no _count include).

    Returns:
        A list of raw Prisma LibraryFolder records.
    """
    where_clause: prisma.types.LibraryFolderWhereInput = {
        "userId": user_id,
        "isDeleted": False,
    }
    if extra_where:
        where_clause.update(extra_where)
    if organization_id is not None:
        # Orgless rows, written before folders carried an org, show under every
        # org of their owner only (userId is always in the where).
        where_clause["AND"] = [
            {"OR": [{"organizationId": organization_id}, {"organizationId": None}]}
        ]

    return await prisma.models.LibraryFolder.prisma().find_many(
        where=where_clause,
        order={"createdAt": "asc"},
        include=LIBRARY_FOLDER_INCLUDE if include_relations else None,
    )


async def get_folder(
    folder_id: str,
    user_id: str,
) -> library_model.LibraryFolder:
    """
    Gets a single folder by ID.

    Args:
        folder_id: The ID of the folder.
        user_id: The ID of the user (for ownership verification).

    Returns:
        The LibraryFolder object.

    Raises:
        NotFoundError: If the folder doesn't exist or doesn't belong to the user.
    """
    folder = await prisma.models.LibraryFolder.prisma().find_first(
        where={
            "id": folder_id,
            "userId": user_id,
            "isDeleted": False,
        },
        include=LIBRARY_FOLDER_INCLUDE,
    )

    if not folder:
        raise NotFoundError(f"Folder #{folder_id} not found")

    return library_model.LibraryFolder.from_db(
        folder,
        agent_count=len(folder.LibraryAgents) if folder.LibraryAgents else 0,
        subfolder_count=len(folder.Children) if folder.Children else 0,
    )


async def create_folder(
    user_id: str,
    name: str,
    parent_id: Optional[str] = None,
    icon: Optional[str] = None,
    color: Optional[str] = None,
    organization_id: Optional[str] = None,
    team_id: Optional[str] = None,
) -> library_model.LibraryFolder:
    """
    Creates a new folder for the user.

    Args:
        user_id: The ID of the user.
        name: The folder name.
        parent_id: Optional parent folder ID.
        icon: Optional icon identifier.
        color: Optional hex color code.
        organization_id, team_id: Tenancy to tag the folder with; without
            them the user's personal org and its default team. A folder in a
            parent that has an org takes the parent's org and team instead,
            so a caller naming a team nests only in that team's folders, and
            any other caller only where the user can still act: an active
            member of the parent's org and team, with a role that covers the
            library. The web app names neither.

    Returns:
        The created LibraryFolder.

    Raises:
        FolderAlreadyExistsError: If a folder with this name already exists.
        FolderValidationError: If the folder would be nested too deep, or the
            user already has MAX_FOLDERS_PER_USER folders.
        NotFoundError: If the parent folder doesn't exist, or is in another
            org or team than the one given.
        NotAuthorizedError: If no team is given and the user isn't an active
            member of the parent's org or team, or has a role there that
            doesn't cover the library.
    """
    _check_folder_write(
        library_model.FolderCreateRequest,
        name=name,
        icon=icon,
        color=color,
        parent_id=parent_id,
    )
    logger.debug(f"Creating folder '{name}' for user #{user_id}")

    # Authorization: FK only checks existence, not ownership.
    # Verify the parent belongs to this user to prevent cross-user nesting.
    if parent_id:
        parent = await get_folder(parent_id, user_id)
        if parent.organization_id:
            # Folder trees are read per org, so a folder in another org than
            # its parent's would drop out of the parent's tree. The parent's
            # team comes along, so it has to be one the caller can write to.
            if (organization_id and organization_id != parent.organization_id) or (
                team_id and team_id != parent.team_id
            ):
                raise NotFoundError(f"Folder #{parent_id} not found")
            if not team_id:
                # A caller naming the parent's team was checked as its request
                # was resolved; one naming less takes the parent's place on
                # trust, so the user has to work there still.
                await _assert_can_act_in(
                    user_id, parent.organization_id, parent.team_id
                )
            organization_id, team_id = parent.organization_id, parent.team_id

        depths = await _get_folder_depths(user_id)
        if depths.get(parent_id, 0) >= MAX_FOLDER_DEPTH:
            _log_limit_hit(
                user_id, "folder_depth", depths.get(parent_id, 0) + 1, MAX_FOLDER_DEPTH
            )
            raise FolderValidationError(
                f"Folders cannot be nested more than {MAX_FOLDER_DEPTH} levels deep"
            )

    live_folders = await prisma.models.LibraryFolder.prisma().count(
        where={"userId": user_id, "isDeleted": False}
    )
    if live_folders >= MAX_FOLDERS_PER_USER:
        _log_limit_hit(user_id, "folder_count", live_folders, MAX_FOLDERS_PER_USER)
        raise FolderValidationError(
            f"You can have at most {MAX_FOLDERS_PER_USER:,} folders. "
            "Delete the ones you no longer need to make room."
        )

    organization_id, team_id = await tenancy_for_new_row(
        user_id, organization_id, team_id
    )
    # Build data dict conditionally - don't include Parent key if no parent_id
    create_data: dict = {
        "name": name,
        "User": {"connect": {"id": user_id}},
        "organizationId": organization_id,
    }
    if icon is not None:
        create_data["icon"] = icon
    if color is not None:
        create_data["color"] = color
    if parent_id:
        create_data["Parent"] = {"connect": {"id": parent_id}}
    if team_id is not None:
        create_data["Team"] = {"connect": {"id": team_id}}

    try:
        folder = await prisma.models.LibraryFolder.prisma().create(data=create_data)
    except prisma.errors.UniqueViolationError:
        raise FolderAlreadyExistsError(
            "A folder with this name already exists in this location"
        )

    return library_model.LibraryFolder.from_db(folder)


async def _assert_can_act_in(
    user_id: str, organization_id: str, team_id: str | None
) -> None:
    """Refuse unless the user is an active member of *organization_id*, and of
    team *team_id* in it when one is given, with a role there that covers the
    library: the check a request naming them gets."""
    if not await is_active_member(user_id, organization_id, team_id):
        where = "team" if team_id else "organization"
        raise NotAuthorizedError(
            f"You're no longer a member of the {where} this folder is in"
        )
    if reason := await resource_role_refusal(user_id, organization_id, team_id):
        raise NotAuthorizedError(reason)


async def create_folder_with_unique_name(
    user_id: str,
    base_name: str,
    parent_id: Optional[str] = None,
    icon: Optional[str] = None,
    color: Optional[str] = None,
) -> library_model.LibraryFolder:
    """
    Creates a folder, appending (2), (3), etc. if name exists, and shortening
    the name so the suffix stays within the name limit.

    Args:
        user_id: The ID of the user.
        base_name: The base folder name.
        parent_id: Optional parent folder ID.
        icon: Optional icon identifier.
        color: Optional hex color code.

    Returns:
        The created LibraryFolder.
    """
    for i in itertools.count():
        if i == 0:
            name = base_name
        else:
            suffix = f" ({i + 1})"
            name = base_name[: MAX_NAME_LENGTH - len(suffix)] + suffix
        try:
            return await create_folder(
                user_id=user_id,
                name=name,
                parent_id=parent_id,
                icon=icon,
                color=color,
            )
        except FolderAlreadyExistsError:
            continue

    raise RuntimeError("Unreachable")


async def update_folder(
    folder_id: str,
    user_id: str,
    name: Optional[str] = None,
    icon: Optional[str] = None,
    color: Optional[str] = None,
) -> library_model.LibraryFolder:
    """
    Updates a folder's properties.

    Args:
        folder_id: The ID of the folder to update.
        user_id: The ID of the user.
        name: New folder name.
        icon: New icon identifier.
        color: New hex color code.

    Returns:
        The updated LibraryFolder.

    Raises:
        NotFoundError: If the folder doesn't exist.
        DatabaseError: If there's a database error.
    """
    _check_folder_write(
        library_model.FolderUpdateRequest, name=name, icon=icon, color=color
    )
    logger.debug(f"Updating folder #{folder_id} for user #{user_id}")

    # Authorization: update uses where={"id": ...} without userId,
    # so we must verify ownership first.
    await get_folder(folder_id, user_id)

    update_data: prisma.types.LibraryFolderUpdateInput = {}
    if name is not None:
        update_data["name"] = name
    if icon is not None:
        update_data["icon"] = icon
    if color is not None:
        update_data["color"] = color

    if not update_data:
        return await get_folder(folder_id, user_id)

    try:
        folder = await prisma.models.LibraryFolder.prisma().update(
            where={"id": folder_id},
            data=update_data,
            include=LIBRARY_FOLDER_INCLUDE,
        )
    except prisma.errors.UniqueViolationError:
        raise FolderAlreadyExistsError(
            "A folder with this name already exists in this location"
        )

    if not folder:
        raise NotFoundError(f"Folder #{folder_id} not found")

    return library_model.LibraryFolder.from_db(
        folder,
        agent_count=len(folder.LibraryAgents) if folder.LibraryAgents else 0,
        subfolder_count=len(folder.Children) if folder.Children else 0,
    )


async def move_folder(
    folder_id: str,
    user_id: str,
    target_parent_id: Optional[str],
) -> library_model.LibraryFolder:
    """
    Moves a folder to a new parent.

    Args:
        folder_id: The ID of the folder to move.
        user_id: The ID of the user.
        target_parent_id: The target parent ID (None for root).

    Returns:
        The moved LibraryFolder.

    Raises:
        FolderValidationError: If the move is invalid.
        NotFoundError: If the folder doesn't exist.
        DatabaseError: If there's a database error.
    """
    _check_folder_write(
        library_model.FolderMoveRequest, target_parent_id=target_parent_id
    )
    logger.debug(f"Moving folder #{folder_id} to parent #{target_parent_id}")

    # Authorization: update uses where={"id": ...} without userId,
    # so we must verify ownership first.
    await get_folder(folder_id, user_id)

    # Authorization: FK only checks existence, not ownership.
    # Verify the target parent belongs to this user to prevent cross-user nesting.
    if target_parent_id:
        await get_folder(target_parent_id, user_id)

    # Validate no circular reference
    if target_parent_id:
        if await _is_descendant_of(target_parent_id, folder_id, user_id):
            raise FolderValidationError("Cannot move folder into its own descendant")

        # The deepest folder of the moved subtree must stay within the limit
        depths = await _get_folder_depths(user_id)
        subtree_height = await _subtree_height(folder_id, user_id)
        if depths.get(target_parent_id, 0) + subtree_height > MAX_FOLDER_DEPTH:
            _log_limit_hit(
                user_id,
                "folder_depth",
                depths.get(target_parent_id, 0) + subtree_height,
                MAX_FOLDER_DEPTH,
            )
            raise FolderValidationError(
                f"Folders cannot be nested more than {MAX_FOLDER_DEPTH} levels deep"
            )

    try:
        folder = await prisma.models.LibraryFolder.prisma().update(
            where={"id": folder_id},
            data={
                "parentId": target_parent_id,
            },
            include=LIBRARY_FOLDER_INCLUDE,
        )
    except prisma.errors.UniqueViolationError:
        raise FolderAlreadyExistsError(
            "A folder with this name already exists in this location"
        )

    if not folder:
        raise NotFoundError(f"Folder #{folder_id} not found")

    return library_model.LibraryFolder.from_db(
        folder,
        agent_count=len(folder.LibraryAgents) if folder.LibraryAgents else 0,
        subfolder_count=len(folder.Children) if folder.Children else 0,
    )


def _check_folder_write(
    model: type[pydantic.BaseModel], **supplied: Optional[str]
) -> None:
    """Hold a folder write to its own request model's rules, whichever caller
    makes it, so a field added to that model is checked here too."""
    try:
        model(**supplied)
    except pydantic.ValidationError as e:
        raise FolderValidationError(
            "; ".join(
                f"{'.'.join(str(part) for part in error['loc'])}: {error['msg']}"
                for error in bounded_validation_errors(e)
            )
        ) from None


def _log_limit_hit(user_id: str, limit: str, measured: int, cap: int) -> None:
    """Report a folder cap the user just hit. ERROR is the only level the backend's
    Sentry integration turns into an event, and the text is fixed so hits group."""
    logger.error(
        FOLDER_LIMIT_HIT,
        extra={"user_id": user_id, "limit": limit, "measured": measured, "cap": cap},
    )


async def _get_folder_depths(user_id: str) -> dict[str, int]:
    """Map each of the user's folders to its nesting depth (1 for a root folder)."""
    all_folders = await prisma.models.LibraryFolder.prisma().find_many(
        where={"userId": user_id, "isDeleted": False},
    )
    return _folder_depths({f.id: f.parentId for f in all_folders})


def _folder_depths(parent_map: dict[str, str | None]) -> dict[str, int]:
    """Depth of each folder in an ID -> parent ID map (a missing parent is the top).

    Walks each parent chain once, in a loop.
    """
    depths: dict[str, int] = {}
    for folder_id in parent_map:
        # Walk up to the first ancestor of known depth, then number the path top down
        path: list[str] = []
        visited: set[str] = set()
        current_id: str | None = folder_id
        while (
            current_id
            and current_id in parent_map
            and current_id not in depths
            and current_id not in visited  # cycle guard
        ):
            visited.add(current_id)
            path.append(current_id)
            current_id = parent_map[current_id]

        depth = depths.get(current_id, 0) if current_id else 0
        for path_id in reversed(path):
            depth += 1
            depths[path_id] = depth

    return depths


async def _is_descendant_of(
    folder_id: str,
    potential_ancestor_id: str,
    user_id: str,
) -> bool:
    """
    Check if folder_id is a descendant of (or equal to) potential_ancestor_id.

    Fetches all user folders in a single query and walks the parent chain
    in memory to avoid N database round-trips.

    Args:
        folder_id: The ID of the folder to check.
        potential_ancestor_id: The ID of the potential ancestor.
        user_id: The ID of the user.

    Returns:
        True if folder_id is a descendant of (or equal to) potential_ancestor_id.
    """
    all_folders = await prisma.models.LibraryFolder.prisma().find_many(
        where={"userId": user_id, "isDeleted": False},
    )
    parent_map = {f.id: f.parentId for f in all_folders}

    visited: set[str] = set()
    current_id: str | None = folder_id
    while current_id:
        if current_id == potential_ancestor_id:
            return True
        if current_id in visited:
            break  # cycle detected
        visited.add(current_id)
        current_id = parent_map.get(current_id)

    return False


async def delete_folder(
    folder_id: str,
    user_id: str,
    soft_delete: bool = True,
) -> None:
    """
    Deletes a folder and all its contents (cascade).

    Args:
        folder_id: The ID of the folder to delete.
        user_id: The ID of the user.
        soft_delete: If True, soft-deletes; otherwise hard-deletes.

    Raises:
        NotFoundError: If the folder doesn't exist.
        DatabaseError: If there's a database error.
    """
    logger.debug(f"Deleting folder #{folder_id} for user #{user_id}")

    # Authorization: verify folder exists and belongs to user.
    await get_folder(folder_id, user_id)

    # Collect all folder IDs (target + descendants) — single query, in-memory walk
    descendant_ids = await _get_descendant_folder_ids(folder_id, user_id)
    all_folder_ids = [folder_id] + descendant_ids

    async with transaction() as tx:
        if soft_delete:
            # Move agents to root so they aren't lost when the folder is deleted
            await prisma.models.LibraryAgent.prisma(tx).update_many(
                where={
                    "folderId": {"in": all_folder_ids},
                    "userId": user_id,
                },
                data={"folderId": None},
            )

            # Soft-delete all folders
            await prisma.models.LibraryFolder.prisma(tx).update_many(
                where={
                    "id": {"in": all_folder_ids},
                    "userId": user_id,
                },
                data={"isDeleted": True},
            )
        else:
            # Move agents to root (or could hard-delete them)
            await prisma.models.LibraryAgent.prisma(tx).update_many(
                where={
                    "folderId": {"in": all_folder_ids},
                    "userId": user_id,
                },
                data={"folderId": None},
            )

            # Hard-delete folders (children first due to FK constraints)
            for fid in reversed(all_folder_ids):
                await prisma.models.LibraryFolder.prisma(tx).delete(where={"id": fid})


async def _subtree_height(folder_id: str, user_id: str) -> int:
    """How many levels the subtree rooted at ``folder_id`` occupies, itself included.

    Walked level by level rather than read off ``_folder_depths``, which numbers a
    loop's folders in walk order: inside one, a folder's own number can exceed its
    descendants' and the difference then understates the subtree by any amount.
    """
    all_folders = await prisma.models.LibraryFolder.prisma().find_many(
        where={"userId": user_id, "isDeleted": False},
    )

    children_map: dict[str, list[str]] = {}
    for folder in all_folders:
        if folder.parentId:
            children_map.setdefault(folder.parentId, []).append(folder.id)

    height = 0
    level = [folder_id]
    seen = {folder_id}
    while level:
        height += 1
        level = [
            child
            for parent in level
            for child in children_map.get(parent, [])
            if child not in seen  # a loop stops at its own length
        ]
        seen.update(level)

    return height


async def _get_descendant_folder_ids(
    folder_id: str,
    user_id: str,
) -> list[str]:
    """
    Get all descendant folder IDs in a single query + in-memory walk,
    same approach as _is_descendant_of to avoid N recursive DB round-trips.

    Args:
        folder_id: The ID of the parent folder.
        user_id: The ID of the user.

    Returns:
        A list of descendant folder IDs.
    """
    all_folders = await prisma.models.LibraryFolder.prisma().find_many(
        where={"userId": user_id, "isDeleted": False},
    )

    # Build children map: parent_id -> [child_ids]
    children_map: dict[str, list[str]] = {}
    for f in all_folders:
        if f.parentId:
            children_map.setdefault(f.parentId, []).append(f.id)

    # Walk the tree in memory
    result: list[str] = []
    visited: set[str] = set()
    stack = list(children_map.get(folder_id, []))
    while stack:
        current = stack.pop()
        if current in visited:
            continue  # cycle guard
        visited.add(current)
        result.append(current)
        stack.extend(children_map.get(current, []))

    return result


async def bulk_move_agents_to_folder(
    agent_ids: list[str],
    folder_id: Optional[str],
    user_id: str,
    organization_id: Optional[str] = None,
) -> list[library_model.LibraryAgent]:
    """
    Moves multiple library agents to a folder.

    Args:
        agent_ids: The IDs of the library agents. Graph IDs are also accepted
            and move every library entry of that graph.
        folder_id: The target folder ID (None for root).
        user_id: The ID of the user.
        organization_id: If set, only entries of this organization, or
            untagged ones, are found.

    Returns:
        The moved LibraryAgents.

    Raises:
        NotFoundError: If any agent or the folder doesn't exist. Nothing is
            moved in that case.
        DatabaseError: If there's a database error.
    """
    logger.debug(f"Bulk moving {len(agent_ids)} agents to folder #{folder_id}")

    # Authorization: folderId is set directly, FK only checks existence
    # not ownership, so verify the folder belongs to the user.
    if folder_id:
        await get_folder(folder_id, user_id)

    if not agent_ids:
        return []

    # A graph ID can name the graph's entries in several organizations.
    in_organization = (
        [
            cast(
                prisma.types.LibraryAgentWhereInput,
                organization_filter({organization_id, None}),
            )
        ]
        if organization_id is not None
        else None
    )

    # Resolve every ID before writing, so an unknown one moves nothing.
    # Archived agents can be moved; deleted ones can't.
    where: prisma.types.LibraryAgentWhereInput = {
        "userId": user_id,
        "isDeleted": False,
        "OR": [
            {"id": {"in": agent_ids}},
            {"agentGraphId": {"in": agent_ids}},
        ],
    }
    if in_organization:
        where["AND"] = in_organization
    matches = await prisma.models.LibraryAgent.prisma().find_many(where=where)
    found = {a.id for a in matches} | {a.agentGraphId for a in matches}
    missing = [i for i in dict.fromkeys(agent_ids) if i not in found]
    if missing:
        raise NotFoundError(
            f"Workflows not found in your library: {', '.join(missing)}"
        )

    to_move = [a for a in matches if a.folderId != folder_id]
    if not to_move:
        return []

    # Move and read back in one transaction with the same filter, so the
    # returned list is exactly what this call moved. The organization is
    # checked again because an entry can be re-tagged after the lookup.
    scope: prisma.types.LibraryAgentWhereInput = {
        "id": {"in": [a.id for a in to_move]},
        "userId": user_id,
        "isDeleted": False,
    }
    if in_organization:
        scope["AND"] = in_organization
    async with transaction() as tx:
        await prisma.models.LibraryAgent.prisma(tx).update_many(
            where=scope,
            data={"folderId": folder_id},
        )
        agents = await prisma.models.LibraryAgent.prisma(tx).find_many(
            where=scope,
            include=library_agent_include(
                user_id, include_nodes=False, include_executions=False
            ),
        )

    schedule_info = await _fetch_schedule_info(user_id)
    return [
        library_model.LibraryAgent.from_db(agent, schedule_info=schedule_info)
        for agent in agents
    ]


def collect_tree_ids(
    nodes: list[library_model.LibraryFolderTree],
    visited: set[str] | None = None,
) -> list[str]:
    """Collect all folder IDs from a folder tree."""
    if visited is None:
        visited = set()
    ids: list[str] = []
    for n in nodes:
        if n.id in visited:
            continue
        visited.add(n.id)
        ids.append(n.id)
        ids.extend(collect_tree_ids(n.children, visited))
    return ids


async def get_root_agent_summaries(
    user_id: str,
    organization_id: Optional[str] = None,
) -> list[dict[str, str | None]]:
    """Get a lightweight list of root-level agents (folderId IS NULL)."""
    all_agents: list[library_model.LibraryAgent] = []
    for page in itertools.count(1):
        resp = await list_library_agents(
            user_id=user_id,
            include_root_only=True,
            page=page,
            organization_id=organization_id,
        )
        all_agents.extend(resp.agents)
        if page >= resp.pagination.total_pages:
            break
    return [
        {"id": a.id, "name": a.name, "description": a.description} for a in all_agents
    ]


_FOLDER_AGENTS_PAGE_SIZE = 250
_FOLDER_AGENTS_MAX_PAGES = 8


async def get_folder_agents_map(
    user_id: str, folder_ids: list[str], organization_id: Optional[str] = None
) -> dict[str, list[dict[str, str | None]]]:
    """Get a lightweight list of agents (id, name, description) per folder.

    Pages through the agents in the requested folders once and groups them by
    folder, so the number of queries follows the number of agents, not of
    folders; it stops after ``_FOLDER_AGENTS_MAX_PAGES`` pages. Creation order
    has an id tiebreak, so offset paging neither skips nor repeats.
    """
    agents_map: dict[str, list[dict[str, str | None]]] = {
        folder_id: [] for folder_id in folder_ids
    }
    if not agents_map:
        return agents_map
    for page in range(1, _FOLDER_AGENTS_MAX_PAGES + 1):
        resp = await list_library_agents(
            user_id=user_id,
            sort_by=library_model.LibraryAgentSort.CREATED_AT,
            page=page,
            page_size=_FOLDER_AGENTS_PAGE_SIZE,
            organization_id=organization_id,
            folder_ids=list(agents_map),
        )
        for agent in resp.agents:
            if agent.folder_id in agents_map:
                agents_map[agent.folder_id].append(
                    {
                        "id": agent.id,
                        "name": agent.name,
                        "description": agent.description,
                    }
                )
        if page >= resp.pagination.total_pages:
            break
    else:
        logger.warning(
            f"get_folder_agents_map for user {user_id} hit its "
            f"{_FOLDER_AGENTS_MAX_PAGES}-page cap across {len(agents_map)} "
            "folder(s); some folders' agents may be missing"
        )
    return agents_map


##############################################
########### Presets DB Functions #############
##############################################


async def list_presets(
    user_id: str,
    page: int,
    page_size: int,
    graph_id: Optional[str] = None,
    expert_id: str | None = None,
    filter_by_expert: bool = False,
    organization_id: Optional[str] = None,
) -> library_model.LibraryAgentPresetResponse:
    """
    Retrieves a paginated list of AgentPresets for the specified user.

    Args:
        user_id: The user ID whose presets are being retrieved.
        page: The current page index (1-based).
        page_size: Number of items to retrieve per page.
        graph_id: Agent Graph ID to filter by.
        expert_id: Expert ID to match when expert filtering is enabled.
        filter_by_expert: Whether to filter by the exact expert scope. This allows
            ``None`` to select Otto presets instead of disabling the filter.

    Returns:
        A LibraryAgentPresetResponse containing a list of presets and pagination info.

    Raises:
        DatabaseError: If there's a database error during the operation.
    """
    logger.debug(
        f"Fetching presets for user #{user_id}, page={page}, page_size={page_size}"
    )

    if page < 1 or page_size < 1:
        logger.warning(
            "Invalid pagination input: page=%d, page_size=%d", page, page_size
        )
        raise InvalidInputError("Invalid pagination parameters")
    # Capped here rather than per route, so every caller is covered.
    if page_size > MAX_PRESETS_PER_PAGE:
        raise InvalidInputError(
            f"At most {MAX_PRESETS_PER_PAGE} presets per page, got {page_size}"
        )

    query_filter: prisma.types.AgentPresetWhereInput = {
        "userId": user_id,
        "isDeleted": False,
    }
    if graph_id:
        query_filter["agentGraphId"] = graph_id
    if filter_by_expert:
        query_filter["expertId"] = expert_id
    if organization_id is not None:
        # Own rows in this org, plus rows created before org tagging.
        query_filter["AND"] = [
            {"OR": [{"organizationId": organization_id}, {"organizationId": None}]}
        ]

    presets_records, total_items = await asyncio.gather(
        prisma.models.AgentPreset.prisma().find_many(
            where=query_filter,
            skip=(page - 1) * page_size,
            take=page_size,
            include=AGENT_PRESET_INCLUDE,
        ),
        prisma.models.AgentPreset.prisma().count(where=query_filter),
    )
    total_pages = (total_items + page_size - 1) // page_size

    presets = [
        library_model.LibraryAgentPreset.from_db(preset) for preset in presets_records
    ]

    return library_model.LibraryAgentPresetResponse(
        presets=presets,
        pagination=Pagination(
            total_items=total_items,
            total_pages=total_pages,
            current_page=page,
            page_size=page_size,
        ),
    )


async def get_preset(
    user_id: str, preset_id: str
) -> library_model.LibraryAgentPreset | None:
    """
    Retrieves a single AgentPreset by its ID for a given user.

    Args:
        user_id: The user that owns the preset.
        preset_id: The ID of the preset.

    Returns:
        A LibraryAgentPreset if it exists and matches the user, otherwise None.

    Raises:
        DatabaseError: If there's a database error during the fetch.
    """
    logger.debug(f"Fetching preset #{preset_id} for user #{user_id}")
    preset = await prisma.models.AgentPreset.prisma().find_unique(
        where={"id": preset_id},
        include=AGENT_PRESET_INCLUDE,
    )
    if not preset or preset.userId != user_id or preset.isDeleted:
        return None
    return library_model.LibraryAgentPreset.from_db(preset)


async def _resolve_private_expert_tenancy_or_not_found(
    user_id: str,
    expert_id: str,
    not_found_message: str,
) -> tuple[str, str | None]:
    """Map only an inaccessible private expert to the caller's 404 contract."""
    from backend.api.features.experts import experts_db

    try:
        return await experts_db.resolve_private_expert_tenancy(user_id, expert_id)
    except experts_db.ExpertNotFoundError as e:
        raise NotFoundError(not_found_message) from e
    except experts_db.ExpertPrivateTenancyNotFoundError as e:
        raise MissingConfigError(
            "Your expert workspace is still being set up. Try again shortly."
        ) from e


async def create_preset(
    user_id: str,
    preset: library_model.LibraryAgentPresetCreatable,
    *,
    webhook_id: str | None = None,
    expert_id: str | None = None,
) -> library_model.LibraryAgentPreset:
    """
    Creates a new AgentPreset for a user.

    Args:
        user_id: The ID of the user creating the preset.
        preset: The preset data used for creation.
        webhook_id: Internal-only; not part of the public request model. Only
            trusted callers (the setup-trigger flow, legacy migration) pass a
            webhook they provisioned for the caller.
        expert_id: Expert attribution resolved by a trusted caller. The active
            owned expert is revalidated here — atomically with preset
            persistence — and forces personal tenancy; runs fired by the preset
            inherit it.

    Returns:
        The newly created LibraryAgentPreset.

    Raises:
        DatabaseError: If there's a database error in creating the preset.
    """
    logger.debug(
        f"Creating preset ({repr(preset.name)}) for user #{user_id}",
    )
    check_preset_text(preset.name, preset.description)
    # Fast preflight; the count that actually gates the write is re-run
    # locked, immediately before the insert, below.
    await check_preset_count(user_id)
    # A preset may only reference a graph the caller can access (owned, or in
    # their library and submitted); get_graph() enforces that, None if not.
    # The preset then inherits the graph's org/team (resource-follows-parent)
    # where the caller belongs to it, and their own otherwise, resolved here
    # so callers can't forget it.
    graph = await graph_db.get_graph(
        preset.graph_id, preset.graph_version, user_id=user_id
    )
    if not graph:
        raise NotFoundError(
            f"Graph #{preset.graph_id} v{preset.graph_version} "
            "not found or not accessible"
        )

    webhook = None
    # Refuse to attach a webhook the caller doesn't own
    if webhook_id:
        webhook = await integrations_db.get_webhook(webhook_id)
        if webhook.user_id != user_id:
            raise NotFoundError(f"Webhook #{mask_credential(webhook_id)} not found")

    if expert_id:
        organization_id, team_id = await _resolve_private_expert_tenancy_or_not_found(
            user_id,
            expert_id,
            f"Expert #{expert_id} not found",
        )
        if (
            webhook_id
            and webhook is not None
            and (webhook.organization_id, webhook.team_id) != (organization_id, team_id)
        ):
            raise NotFoundError(f"Webhook #{mask_credential(webhook_id)} not found")
    else:
        organization_id, team_id = await resolve_member_tenancy(
            user_id, graph.organization_id, graph.team_id
        )
    organization_id, team_id = await tenancy_for_new_row(
        user_id, organization_id, team_id
    )

    create_input = prisma.types.AgentPresetCreateInput(
        userId=user_id,
        organizationId=organization_id,
        name=preset.name,
        description=preset.description,
        agentGraphId=preset.graph_id,
        agentGraphVersion=preset.graph_version,
        isActive=preset.is_active,
        webhookId=webhook_id,
        InputPresets={
            "create": preset_input_rows(
                {**preset.inputs, **preset.credentials}, user_id=user_id
            ),
        },
    )
    if team_id:
        create_input["teamId"] = team_id
    # Locked so two concurrent creates can't both pass check_preset_count and
    # both insert, landing the account over MAX_PRESETS_PER_USER.
    async with transaction() as tx:
        await _lock_preset_creation(tx, user_id)
        await check_preset_count(user_id, tx=tx)
        if expert_id:
            # Re-resolve under a row lock so an archive or ownership change
            # landing between the tenancy check above and this write can't be
            # persisted. Experts are private and owner-only here, so a failed
            # re-check is a not-found rather than a silently dropped
            # attribution.
            attributed_expert_id = await resolve_attributable_expert(
                tx,
                user_id,
                expert_id,
                lock_for_update=True,
            )
            if attributed_expert_id is None:
                raise NotFoundError(f"Expert #{expert_id} not found")
            create_input["expertId"] = attributed_expert_id
        new_preset = await prisma.models.AgentPreset.prisma(tx).create(
            data=create_input,
            include=AGENT_PRESET_INCLUDE,
        )
    return library_model.LibraryAgentPreset.from_db(new_preset)


async def create_preset_from_graph_execution(
    user_id: str,
    create_request: library_model.LibraryAgentPresetCreatableFromGraphExecution,
) -> library_model.LibraryAgentPreset:
    """
    Creates a new AgentPreset from an AgentGraphExecution.

    Params:
        user_id: The ID of the user creating the preset.
        create_request: The data used for creation.

    Returns:
        The newly created LibraryAgentPreset.

    Raises:
        DatabaseError: If there's a database error in creating the preset.
    """
    graph_exec_id = create_request.graph_execution_id
    graph_execution = await get_graph_execution(user_id, graph_exec_id)
    if not graph_execution:
        raise NotFoundError(f"Graph execution #{graph_exec_id} not found")

    # Sanity check: credential inputs must be available if required for this preset
    if graph_execution.credential_inputs is None:
        graph = await graph_db.get_graph(
            graph_id=graph_execution.graph_id,
            version=graph_execution.graph_version,
            user_id=graph_execution.user_id,
            include_subgraphs=True,
        )
        if not graph:
            raise NotFoundError(
                f"Graph #{graph_execution.graph_id} not found or accessible"
            )
        elif len(graph.regular_credentials_inputs) > 0:
            raise ValueError(
                f"Graph execution #{graph_exec_id} can't be turned into a preset "
                "because it was run before this feature existed "
                "and so the input credentials were not saved."
            )

    logger.debug(
        f"Creating preset for user #{user_id} from graph execution #{graph_exec_id}",
    )
    return await create_preset(
        user_id=user_id,
        preset=library_model.LibraryAgentPresetCreatable(
            inputs=graph_execution.inputs,
            credentials=graph_execution.credential_inputs or {},
            graph_id=graph_execution.graph_id,
            graph_version=graph_execution.graph_version,
            name=create_request.name,
            description=create_request.description,
            is_active=create_request.is_active,
        ),
        # A preset built from an expert-attributed run keeps the attribution.
        expert_id=graph_execution.expert_id,
    )


async def update_preset(
    user_id: str,
    preset_id: str,
    inputs: Optional[GraphInput] = None,
    credentials: Optional[dict[str, CredentialsMetaInput]] = None,
    name: Optional[str] = None,
    description: Optional[str] = None,
    is_active: Optional[bool] = None,
) -> library_model.LibraryAgentPreset:
    """
    Updates an existing AgentPreset for a user.

    Args:
        user_id: The ID of the user updating the preset.
        preset_id: The ID of the preset to update.
        inputs: New inputs object to set on the preset.
        credentials: New credentials to set on the preset.
        name: New name for the preset.
        description: New description for the preset.
        is_active: New active status for the preset.

    Returns:
        The updated LibraryAgentPreset.

    Raises:
        DatabaseError: If there's a database error in updating the preset.
        NotFoundError: If attempting to update a non-existent preset.
    """
    current = await get_preset(user_id, preset_id)  # assert ownership
    if not current:
        raise NotFoundError(f"Preset #{preset_id} not found for user #{user_id}")
    logger.debug(
        f"Updating preset #{preset_id} ({repr(current.name)}) for user #{user_id}",
    )
    check_preset_text(name, description)

    expert_tenancy: tuple[str, str | None] | None = None
    if current.expert_id:
        expert_tenancy = await _resolve_private_expert_tenancy_or_not_found(
            user_id,
            current.expert_id,
            f"Preset #{preset_id} not found",
        )

    async with transaction() as tx:
        update_data: prisma.types.AgentPresetUpdateInput = {}
        if expert_tenancy is not None:
            organization_id, team_id = expert_tenancy
            update_data["organizationId"] = organization_id
            update_data["teamId"] = team_id
        if name:
            update_data["name"] = name
        # "" empties the description; only None leaves it as it was.
        if description is not None:
            update_data["description"] = description
        if is_active is not None:
            update_data["isActive"] = is_active
        if inputs is not None or credentials is not None:
            # Either may be empty: no credentials needed, or every input cleared.
            if inputs is None or credentials is None:
                raise ValueError(
                    "Preset inputs and credentials must be provided together"
                )
            # Locked so two concurrent replacements of the same preset can't
            # both pass the count below, then each delete and insert without
            # seeing the other's rows — leaving more than the cap.
            await _lock_preset_row(tx, preset_id)
            # A caller's view of InputPresets is capped at the read bound
            # (AGENT_PRESET_INCLUDE), so a preset already PAST it can't be
            # replaced from that view — delete_many below would drop whatever
            # the read never surfaced. At the bound exactly, the read still
            # returns every row, so this matches check_preset_input_count's
            # own ">" rather than refusing the boundary it allows writing.
            stored_row_count = await prisma.models.AgentNodeExecutionInputOutput.prisma(
                tx
            ).count(where={"agentPresetId": preset_id})
            if stored_row_count > MAX_NODE_INPUT_OUTPUT_FETCH:
                raise InvalidInputError(
                    f"Preset #{preset_id} holds {stored_row_count} inputs and "
                    "credentials, past what a read returns; its inputs can't "
                    "be replaced through this endpoint"
                )
            update_data["InputPresets"] = {
                "create": preset_input_rows(
                    {**inputs, **stored_credential_inputs(credentials)},
                    user_id=user_id,
                ),
            }
            # Existing InputPresets must be deleted, in a separate query
            await prisma.models.AgentNodeExecutionInputOutput.prisma(tx).delete_many(
                where={"agentPresetId": preset_id}
            )

        updated = await prisma.models.AgentPreset.prisma(tx).update(
            where={"id": preset_id},
            data=update_data,
            include=AGENT_PRESET_INCLUDE,
        )
    if not updated:
        raise RuntimeError(f"AgentPreset #{preset_id} vanished while updating")
    return library_model.LibraryAgentPreset.from_db(updated)


MAX_PRESETS_PER_USER = 1000


# A caller with a side effect of its own calls these before it, so a value
# this would refuse never reaches a webhook registration.
def check_preset_text(name: Optional[str], description: Optional[str]) -> None:
    for field_name, value, max_length in (
        ("name", name, MAX_PRESET_NAME_LENGTH),
        ("description", description, MAX_PRESET_DESCRIPTION_LENGTH),
    ):
        if len(value or "") > max_length:
            raise InvalidInputError(
                f"Preset {field_name} is too long: "
                f"at most {max_length} characters are allowed"
            )


def preset_input_rows(
    entries: Mapping[str, object], *, user_id: str
) -> list[prisma.types.AgentNodeExecutionInputOutputCreateWithoutRelationsInput]:
    """One row per name, bounded here rather than at each caller."""
    check_preset_inputs(entries, user_id=user_id)
    return [
        prisma.types.AgentNodeExecutionInputOutputCreateWithoutRelationsInput(
            name=name, data=SafeJson(data)
        )
        for name, data in entries.items()
    ]


def check_preset_inputs(entries: Mapping[str, object], *, user_id: str) -> None:
    """The bounds on what one preset's inputs may be: how many, how big, and how
    many JSON values they hold."""
    check_preset_input_count(entries)
    # A list of values with the names beside it: the encoder json_dumps falls
    # back to drops an _sa key. Less the byte two arrays hold over the object.
    payload = json_dumps(list(entries.values()))
    payload_bytes = len(payload.encode()) + len(json_dumps(list(entries)).encode()) - 1
    if payload_bytes > MAX_PRESET_INPUT_BYTES:
        _refuse_preset_inputs(
            "bytes",
            user_id=user_id,
            measured=payload_bytes,
            limit=MAX_PRESET_INPUT_BYTES,
        )
    # Counted from the serialized payload, so a model counts as the JSON the
    # row stores rather than as the one object it is here.
    values = _json_value_count(json_loads(payload))
    if values > MAX_PRESET_INPUT_VALUES:
        _refuse_preset_inputs(
            "values",
            user_id=user_id,
            measured=values,
            limit=MAX_PRESET_INPUT_VALUES,
        )


def check_preset_input_count(entries: Mapping[str, object]) -> None:
    """Refuse a preset with more named inputs than one read brings back."""
    if len(entries) > MAX_NODE_INPUT_OUTPUT_FETCH:
        raise InvalidInputError(
            f"A preset takes at most {MAX_NODE_INPUT_OUTPUT_FETCH} inputs and "
            f"credentials together; got {len(entries)}"
        )


def _json_value_count(data: object) -> int:
    """How many values JSON data holds, containers included."""
    count, pending = 0, [data]
    while pending:
        value = pending.pop()
        count += 1
        if isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    return count


def stored_credential_inputs(
    credentials: Mapping[str, CredentialsMetaInput],
) -> dict[str, object]:
    """The shape an updated preset stores its credentials in, so a caller's
    bound check counts what the write will hold rather than the model."""
    return {
        key: creds_meta.model_dump(exclude_none=True)
        for key, creds_meta in credentials.items()
    }


def _refuse_preset_inputs(
    unit: Literal["bytes", "values"], *, user_id: str, measured: int, limit: int
) -> NoReturn:
    """Log the hit before refusing it: Sentry's logging integration raises an
    event at ERROR and above. The inputs are the user's, so only sizes go."""
    with sentry_sdk.isolation_scope() as scope:
        # A request-scoped integration has attached the request body to this
        # event already, and `send_default_pii` does not gate it.
        scope.add_event_processor(_without_request_content)
        logger.error(
            f"Refused a preset's inputs: over the {unit} bound",
            extra={
                "json_fields": {
                    "user_id": user_id,
                    "measured": measured,
                    "limit": limit,
                }
            },
        )
    raise InvalidInputError(
        f"A preset's inputs hold at most {limit:,} {unit}, got {measured:,}"
    )


def _without_request_content(event: Any, hint: Any) -> Any:
    """Drop what a request-scoped integration put on the event, so a refusal
    carries its sizes and the user's id alone. Runs after it, being added later."""
    request = event.get("request")
    if request:
        for key in ("data", "query_string", "cookies"):
            request.pop(key, None)
    return event


async def check_preset_count(user_id: str, tx: prisma.Prisma | None = None) -> None:
    """Refuse a new preset once the user holds `MAX_PRESETS_PER_USER`.

    Pass `tx` from inside `_lock_preset_creation`'s transaction so the count
    and the insert it gates serialize per user.
    """
    held = await prisma.models.AgentPreset.prisma(tx).count(
        where={"userId": user_id, "isDeleted": False}
    )
    if held >= MAX_PRESETS_PER_USER:
        raise InvalidInputError(
            f"An account holds at most {MAX_PRESETS_PER_USER} presets; "
            "delete one to save another"
        )


async def _lock_preset_creation(tx: prisma.Prisma, user_id: str) -> None:
    # execute_raw, not query_raw: pg_advisory_xact_lock returns void,
    # which Prisma cannot deserialize as a result column.
    await tx.execute_raw(
        "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
        f"preset-creation:{user_id}",
    )


async def _lock_preset_row(tx: prisma.Prisma, preset_id: str) -> None:
    """Row lock on the AgentPreset, held through update_preset's count,
    delete and insert so two concurrent input replacements serialize."""
    schema = get_database_schema()
    schema_prefix = f'"{schema}".' if schema != "public" else ""
    await tx.query_raw(
        cast(
            LiteralString,
            f'SELECT "id" FROM {schema_prefix}"AgentPreset" WHERE "id" = $1 FOR UPDATE',
        ),
        preset_id,
    )


async def set_preset_webhook(
    user_id: str, preset_id: str, webhook_id: str | None
) -> library_model.LibraryAgentPreset:
    current = await prisma.models.AgentPreset.prisma().find_unique(
        where={"id": preset_id},
        include=AGENT_PRESET_INCLUDE,
    )
    if not current or current.userId != user_id:
        raise NotFoundError(f"Preset #{preset_id} not found")

    # Refuse to attach a webhook the caller doesn't own
    update_data: prisma.types.AgentPresetUpdateInput = (
        {"Webhook": {"connect": {"id": webhook_id}}}
        if webhook_id
        else {"Webhook": {"disconnect": True}}
    )
    if webhook_id:
        webhook = await integrations_db.get_webhook(webhook_id)
        if webhook.user_id != user_id:
            raise NotFoundError(f"Webhook #{mask_credential(webhook_id)} not found")
        if current.expertId:
            organization_id, team_id = (
                await _resolve_private_expert_tenancy_or_not_found(
                    user_id,
                    current.expertId,
                    f"Preset #{preset_id} not found",
                )
            )
            if (webhook.organization_id, webhook.team_id) != (
                organization_id,
                team_id,
            ):
                raise NotFoundError(f"Webhook #{mask_credential(webhook_id)} not found")
            update_data["organizationId"] = organization_id
            update_data["Team"] = (
                {"connect": {"id": team_id}} if team_id else {"disconnect": True}
            )

    updated = await prisma.models.AgentPreset.prisma().update(
        where={"id": preset_id},
        data=update_data,
        include=AGENT_PRESET_INCLUDE,
    )
    if not updated:
        raise RuntimeError(f"AgentPreset #{preset_id} vanished while updating")
    return library_model.LibraryAgentPreset.from_db(updated)


async def migrate_webhook_presets_to_new_version(
    user_id: str,
    new_graph: graph_db.GraphModel,
    *,
    organization_ids: Optional[frozenset[str | None]] = None,
) -> library_model.WebhookPresetMigrationResult:
    """
    Migrates webhook-attached presets for a graph to a newly activated version.

    When a new agent version is activated (i.e. becomes the live version),
    presets with webhooks that were pinned to an older version are updated
    to point to the new active version, so that existing webhook URLs
    continue to trigger the latest agent version.

    A preset is only migrated when the new version's trigger is the *same block*
    as the trigger of the version the preset is currently pinned to. The block
    id determines the provider, webhook type and resource/event formats the
    webhook was registered for, so an identical block id guarantees the existing
    webhook still matches. If the new version swaps or reconfigures the trigger
    (e.g. v1 used a Telegram trigger, v2 uses a GitHub trigger, or a GitHub "on
    PR" trigger becomes a GitHub "on issue" trigger), migrating the preset would
    feed events from the old webhook into an incompatible trigger node, silently
    breaking the integration. Such presets are left pinned to their current
    version (where their webhook still works) and flagged for reconfiguration.

    Presets pinned to a newer version than the new one (e.g. manually pinned to
    a future/specific version) are intentionally left untouched.

    Only migrates presets that:
    - Belong to the user
    - Are attached to a webhook (webhookId is not null)
    - Are not deleted
    - Are for the given graph and pinned to a strictly older version
    - Are pinned to a version whose trigger block matches the new version's

    Args:
        user_id: The owner of the presets.
        new_graph: The newly activated graph version to migrate presets to.
        organization_ids: Confine the migration to presets tagged with these
            organizations (None for untagged ones).

    Returns:
        The migration outcome: the number of presets migrated and the presets
        that were skipped (left pinned) because the new trigger is incompatible.
    """
    new_trigger_node = new_graph.webhook_input_node
    if not (new_trigger_node and new_trigger_node.block.webhook_config):
        # New version has no webhook trigger to migrate presets onto.
        return library_model.WebhookPresetMigrationResult()

    in_organizations = (
        [
            cast(
                prisma.types.AgentPresetWhereInput,
                organization_filter(organization_ids),
            )
        ]
        if organization_ids is not None
        else None
    )
    candidates_where: prisma.types.AgentPresetWhereInput = {
        "userId": user_id,
        "agentGraphId": new_graph.id,
        "agentGraphVersion": {"lt": new_graph.version},
        "webhookId": {"not": None},
        "isDeleted": False,
    }
    if in_organizations:
        candidates_where["AND"] = in_organizations
    candidates = await prisma.models.AgentPreset.prisma().find_many(
        where=candidates_where
    )
    if not candidates:
        return library_model.WebhookPresetMigrationResult()

    # Resolve the trigger block of each pinned version once. A preset is
    # compatible only if its pinned version uses the same trigger block as the
    # new version — that's what guarantees the registered webhook still matches.
    old_trigger_by_version: dict[int, graph_db.NodeModel] = {}
    for version in {preset.agentGraphVersion for preset in candidates}:
        old_graph = await graph_db.get_graph(new_graph.id, version, user_id=user_id)
        if old_graph and (old_trigger_node := old_graph.webhook_input_node):
            old_trigger_by_version[version] = old_trigger_node

    compatible_ids = {
        preset.id
        for preset in candidates
        if (old_trigger := old_trigger_by_version.get(preset.agentGraphVersion))
        and old_trigger.block_id == new_trigger_node.block_id
    }

    skipped_presets: list[library_model.SkippedWebhookPreset] = []
    for preset in candidates:
        if preset.id in compatible_ids:
            continue
        old_trigger = old_trigger_by_version.get(preset.agentGraphVersion)
        logger.warning(
            f"Not migrating preset #{preset.id} for graph #{new_graph.id} to "
            f"v{new_graph.version}: its trigger block "
            f"({old_trigger.block_id if old_trigger else None}) "
            f"differs from the new trigger block ({new_trigger_node.block_id}). "
            f"Preset left pinned to v{preset.agentGraphVersion}; trigger needs "
            f"reconfiguration."
        )
        skipped_presets.append(
            library_model.SkippedWebhookPreset(
                id=preset.id,
                name=preset.name,
                pinned_version=preset.agentGraphVersion,
            )
        )

    if not compatible_ids:
        return library_model.WebhookPresetMigrationResult(
            skipped_presets=skipped_presets
        )

    # Each preset stores its trigger config under the key of its own pinned
    # version's trigger node, so the move is one bump and one re-key per old
    # version, in candidate order for a deterministic query.
    ids_by_old_version: dict[int, list[str]] = {}
    for preset in candidates:
        if preset.id in compatible_ids:
            ids_by_old_version.setdefault(preset.agentGraphVersion, []).append(
                preset.id
            )

    # reassign_ids() gives every node a new UUID when an agent is edited, so a
    # preset's stored `_node_input_mask_{old_prefix}` key would no longer match
    # the new version's trigger node at execution (the mask would be dropped and
    # the trigger would silently stop firing). Re-key the mask to the new node's
    # prefix, in the same transaction as the version bump: a preset pinned to the
    # new version with the old key is no longer a retry candidate, so a partial
    # write kills the trigger for good.
    count = 0
    async with transaction() as tx:
        for version, preset_ids in ids_by_old_version.items():
            # The bump demands the exact version the key was read at, so a preset
            # another activation moved meanwhile keeps the key that move gave it.
            version_where: prisma.types.AgentPresetWhereInput = {
                "id": {"in": preset_ids},
                "userId": user_id,
                "agentGraphVersion": version,
                "isDeleted": False,
            }
            if in_organizations:
                version_where["AND"] = in_organizations
            count += await prisma.models.AgentPreset.prisma(tx).update_many(
                where=version_where,
                data={"agentGraphVersion": new_graph.version},
            )
            # The old trigger node names the row, so no stored config is read; the
            # version scope keeps a preset bumped past it mid-move from being re-keyed.
            await prisma.models.AgentNodeExecutionInputOutput.prisma(tx).update_many(
                where={
                    "agentPresetId": {"in": preset_ids},
                    "name": library_model.node_input_mask_key(
                        old_trigger_by_version[version].id
                    ),
                    "AgentPreset": {"is": {"agentGraphVersion": new_graph.version}},
                },
                data={"name": library_model.node_input_mask_key(new_trigger_node.id)},
            )

    if count < len(compatible_ids):
        logger.warning(
            f"{len(compatible_ids) - count} webhook preset(s) of graph "
            f"#{new_graph.id} changed under this move and stay where they are "
            f"(user #{user_id}); the next activation moves them on"
        )

    if count > 0:
        logger.info(
            f"Migrated {count} webhook preset(s) for graph #{new_graph.id} "
            f"to version {new_graph.version} (user #{user_id})"
        )

    return library_model.WebhookPresetMigrationResult(
        migrated_count=count,
        skipped_presets=skipped_presets,
    )


async def delete_preset(user_id: str, preset_id: str) -> None:
    """
    Soft-deletes a preset by marking it as isDeleted = True.

    Args:
        user_id: The user that owns the preset.
        preset_id: The ID of the preset to delete.

    Raises:
        DatabaseError: If there's a database error during deletion.
    """
    logger.debug(f"Setting preset #{preset_id} for user #{user_id} to deleted")
    await prisma.models.AgentPreset.prisma().update_many(
        where={"id": preset_id, "userId": user_id},
        data={"isDeleted": True},
    )


async def fork_library_agent(
    library_agent_id: str,
    user_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> library_model.LibraryAgent:
    """
    Clones a library agent and its underyling graph and nodes (with new ids) for the given user.

    Args:
        library_agent_id: The ID of the library agent to fork.
        user_id: The ID of the user who owns the library agent.
        organization_id, team_id: Tenancy for the copy; without them the user's
            personal org.

    Returns:
        The forked parent (if it has sub-graphs) LibraryAgent.

    Raises:
        DatabaseError: If there's an error during the forking process.
    """
    logger.debug(f"Forking library agent {library_agent_id} for user {user_id}")

    # Fetch the original agent
    original_agent = await get_library_agent(library_agent_id, user_id)

    # Check if user owns the library agent
    # TODO: once we have open/closed sourced agents this needs to be enabled ~kcze
    # + update library/agents/[id]/page.tsx agent actions
    # if not original_agent.can_access_graph:
    #     raise DatabaseError(
    #         f"User {user_id} cannot access library agent graph {library_agent_id}"
    #     )

    # Fork the underlying graph and nodes. We activate after the fork rather
    # than before because the fork performs its own DB writes that we can't
    # easily roll back here. If activation fails the user gets a clear
    # GraphActivationError, but the forked graph row exists; callers should
    # surface that as a 400 to the user. The tenancy is resolved once, for the
    # graph and its library entry alike.
    organization_id, team_id = await tenancy_for_new_row(
        user_id, organization_id, team_id
    )
    new_graph = await graph_db.fork_graph(
        original_agent.graph_id,
        original_agent.graph_version,
        user_id,
        organization_id=organization_id,
        team_id=team_id,
    )
    new_graph = await before_graph_activate(new_graph, user_id=user_id)

    # Create a library agent for the new graph, preserving safe mode settings
    return (
        await create_library_agent(
            new_graph,
            user_id,
            hitl_safe_mode=original_agent.settings.human_in_the_loop_safe_mode,
            organization_id=organization_id,
            team_id=team_id,
        )
    )[0]


# ── Trigger agents ──────────────────────────────────────────────────

_AGENT_EXECUTOR_BLOCK_ID = "e189baac-8c20-45a1-94a7-55177ea42565"


def _trigger_agent_where(
    user_id: str, parent_graph_id: str
) -> prisma.types.LibraryAgentWhereInput:
    """Where-clause selecting a parent's trigger agents: the user's active,
    hidden agents whose graph runs the parent via an AgentExecutorBlock
    referencing its ``graph_id``. Shared by ``list_trigger_agents`` and the
    delete cascade so the derived relationship is defined in one place and
    can't drift between them."""
    return {
        "userId": user_id,
        "isHidden": True,
        "isDeleted": False,
        "isArchived": False,
        "AgentGraph": {
            "is": {
                "Nodes": {
                    "some": {
                        "agentBlockId": _AGENT_EXECUTOR_BLOCK_ID,
                        "constantInput": cast(
                            prisma.types.JsonFilter,
                            {
                                "path": ["graph_id"],
                                "equals": prisma.Json(parent_graph_id),
                            },
                        ),
                    }
                }
            }
        },
    }


async def list_trigger_agents(
    user_id: str,
    library_agent_id: str,
    *,
    parent_graph_id: Optional[str] = None,
) -> list[library_model.LibraryAgent]:
    """List trigger agents for the given parent library agent.

    Trigger agents are hidden LibraryAgents whose graph contains an
    AgentExecutorBlock node referencing the parent's graph_id. The
    relationship is derived from graph contents — no separate link
    table — so it stays consistent when triggers are edited.

    Pass ``parent_graph_id`` if the caller already has the parent
    loaded — skips the redundant ``get_library_agent`` lookup.
    """
    if parent_graph_id is None:
        parent = await get_library_agent(id=library_agent_id, user_id=user_id)
        parent_graph_id = parent.graph_id

    triggers, schedule_info = await asyncio.gather(
        prisma.models.LibraryAgent.prisma().find_many(
            where=_trigger_agent_where(user_id, parent_graph_id),
            include=library_agent_include(
                user_id, include_nodes=False, include_executions=False
            ),
        ),
        _fetch_schedule_info(user_id),
    )
    return [
        library_model.LibraryAgent.from_db(t, schedule_info=schedule_info)
        for t in triggers
    ]
