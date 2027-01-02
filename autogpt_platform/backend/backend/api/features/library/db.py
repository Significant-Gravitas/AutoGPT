import asyncio
import itertools
import json
import logging
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any, Literal, LiteralString, NoReturn, Optional, cast

import fastapi
import prisma.enums
import prisma.errors
import prisma.models
import prisma.types
import pydantic
import sentry_sdk
from prisma.enums import GrantCapability
from starlette.datastructures import Headers

import backend.api.features.store.image_gen as store_image_gen
import backend.api.features.store.media as store_media
import backend.data.graph as graph_db
import backend.data.integrations as integrations_db
import backend.data.ownership as ownership
from backend.api.features.graphs.run_access import runs_as_an_owner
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
from backend.data.checked_calls import after_the_check
from backend.data.db import get_database_schema, transaction
from backend.data.db_accessors import credit_db
from backend.data.execution import get_graph_execution
from backend.data.expert_attribution import resolve_attributable_expert
from backend.data.grants import (
    grant_covers_version,
    resolve_graph_grants,
    version_it_opens,
)
from backend.data.graph import GraphSettings
from backend.data.includes import (
    AGENT_PRESET_INCLUDE,
    LIBRARY_FOLDER_INCLUDE,
    MAX_NODE_INPUT_OUTPUT_FETCH,
    library_agent_include,
)
from backend.data.keyed_writes import answering_a_resend, created_once
from backend.data.model import CredentialsMetaInput, GraphInput
from backend.data.personal_scope import canonical_personal_scope, personal_org_ids
from backend.data.scoped_writes import checked_writes, refuse_without_access
from backend.data.tenancy import (
    agent_graph_attachment_barrier,
    agent_graph_view_barrier,
    get_user_team_ids,
    get_user_team_memberships,
    live_resource_access_barrier,
    organization_filter,
    tenancy_for_new_row,
    visibility_filter,
    writable_organization_ids,
)
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.integrations.webhooks.graph_lifecycle_hooks import (
    before_graph_activate,
    clear_unowned_auto_credentials,
    on_graph_deactivate,
)
from backend.util.background import spawn_background_task
from backend.util.clients import get_scheduler_client
from backend.util.exceptions import (
    InvalidInputError,
    MissingConfigError,
    NotAuthorizedError,
    NotFoundError,
)
from backend.util.json import SafeJson, sanitize_json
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
from . import shared_entries
from ._add_to_library import (
    add_graph_to_library,
    library_scope_key,
    resolve_graph_model_for_library,
    resolve_store_version_for_library,
    restore_existing_library_agent,
)
from ._schedule_info import _fetch_schedule_info
from .embeddings import schedule_library_agent_embedding
from .own_connections import own_connections_left_out, put_back
from .shared_entries import SHARED_ENTRY_IN_FOLDER

logger = logging.getLogger(__name__)

NOT_IN_LIBRARY = "This workflow is no longer in your library."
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


LibraryAgentScopeKey = tuple[str, int, str | None, str | None]


def _library_agent_scope_key(
    agent: prisma.models.LibraryAgent,
) -> LibraryAgentScopeKey:
    return (
        agent.agentGraphId,
        agent.agentGraphVersion,
        agent.organizationId,
        agent.teamId,
    )


def _sanitize_granted_library_agent(
    agent: library_model.LibraryAgent,
    source_graph: prisma.models.AgentGraph,
    organization_id: str,
    team_id: str | None,
) -> library_model.LibraryAgent:
    return agent.model_copy(
        update={
            "image_url": None,
            "creator_name": "Unknown",
            "creator_image_url": "",
            "created_at": source_graph.createdAt,
            "updated_at": source_graph.updatedAt or source_graph.createdAt,
            "last_run_at": None,
            "name": source_graph.name,
            "description": source_graph.description,
            "status": library_model.LibraryAgentStatus.COMPLETED,
            "new_output": False,
            "execution_count": 0,
            "success_rate": None,
            "avg_correctness_score": None,
            "recent_executions": [],
            "can_access_graph": False,
            "is_favorite": False,
            "folder_id": None,
            "folder_name": None,
            "organization_id": organization_id,
            "team_id": team_id,
            "is_hidden": False,
            "is_scheduled": False,
            "next_scheduled_run": None,
            "settings": GraphSettings(),
            "marketplace_listing": None,
            "store_listing_version_id": None,
        }
    )


async def _fetch_execution_counts(
    user_id: str, agents: list[prisma.models.LibraryAgent]
) -> dict[LibraryAgentScopeKey, int]:
    """Fetch execution counts per exact graph version and tenant scope."""
    scopes = {_library_agent_scope_key(agent) for agent in agents}
    if not scopes:
        return {}
    rows = await prisma.models.AgentGraphExecution.prisma().group_by(
        by=[
            "agentGraphId",
            "agentGraphVersion",
            "organizationId",
            "teamId",
        ],
        where={
            "userId": user_id,
            "isDeleted": False,
            "OR": [
                {
                    "agentGraphId": graph_id,
                    "agentGraphVersion": graph_version,
                    "organizationId": organization_id,
                    "teamId": team_id,
                }
                for graph_id, graph_version, organization_id, team_id in sorted(
                    scopes,
                    key=lambda scope: (
                        scope[0],
                        scope[1],
                        scope[2] or "",
                        scope[3] or "",
                    ),
                )
            ],
        },
        count=True,
    )
    return {
        (
            row["agentGraphId"],
            row["agentGraphVersion"],
            row.get("organizationId"),
            row.get("teamId"),
        ): int((row.get("_count") or {}).get("_all") or 0)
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
    team_id_restriction: str | None = None,
    folder_ids: list[str] | None = None,
    exact_scope: bool = False,
    library_agent_ids: list[str] | None = None,
    graph_ids: list[str] | None = None,
    exact_place: bool = False,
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
        library_agent_ids: Together with ``graph_ids``, restricts the listing to
            agents matching either an id or a graph id, before pagination.
        include_executions: Whether to include execution data for status calculation.
            Defaults to False for performance (UI fetches status separately).
            Set to True when accurate status/metrics are needed (e.g., agent generator).
        include_nodes: Whether to load graph nodes. Defaults to False for
            performance (the main library page fetches node-derived data
            separately). Set to True when node-derived fields are needed in the
            listing itself — e.g. ``has_external_trigger`` / ``trigger_setup_info``,
            which are False/None without nodes (used by the copilot to recognise
            webhook-trigger agents without re-reading the full graph).
        organization_id: List what the user can open in this organization: of
            the entries placed where they are (``visibility_filter``), their own
            and those the team or organization keeps
            (``shared_entries.usable_entries_where``); without it, only their own.
        team_id_restriction: With ``organization_id``, only entries in this
            team.
        exact_scope: With ``organization_id``, only the user's own entries
            tagged with exactly ``organization_id`` and ``team_id_restriction``
            (``None`` being the organization's home), as Favorites lists them.
        exact_place: With ``organization_id``, only entries in exactly
            ``team_id_restriction`` (``None`` being the organization's home).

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
        "isDeleted": False,
        "isArchived": False,
    }
    memberships: list[prisma.models.TeamMember] = []
    if organization_id is None:
        where_clause["userId"] = user_id
    elif exact_scope:
        where_clause["userId"] = user_id
        where_clause["organizationId"] = organization_id
        where_clause["teamId"] = team_id_restriction
    else:
        memberships = await get_user_team_memberships(user_id, organization_id)
        where_clause["AND"] = [
            visibility_filter(
                user_id,
                organization_id,
                [membership.teamId for membership in memberships],
                team_id_restriction=team_id_restriction,
            ),
            shared_entries.usable_entries_where(user_id),
        ]
        if exact_place:
            where_clause["AND"].append(
                {"organizationId": organization_id, "teamId": team_id_restriction}
            )
    # An id allow-list (e.g. an expert's installed workflows) narrows what the
    # user can see in the query, so page_size limits the allowed set.
    if library_agent_ids is not None or graph_ids is not None:
        where_clause["AND"] = [
            *where_clause.get("AND", []),
            {
                "OR": [
                    {"id": {"in": library_agent_ids or []}},
                    {"agentGraphId": {"in": graph_ids or []}},
                ]
            },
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

    # Filter by favorite status. A favorite is its owner's own flag, so only
    # the user's own entries are filtered by it, never a colleague's that the
    # organization can see.
    if favorite is not None:
        where_clause["isFavorite"] = favorite
        where_clause["userId"] = user_id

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

    async def page_with_page_reads() -> tuple[
        list[prisma.models.LibraryAgent],
        dict[LibraryAgentScopeKey, int],
        dict[tuple[str, int], str],
        dict[str, bool],
    ]:
        """The page, then its run counts, store versions and what the reader
        may delete, beside the total and the schedules: those need only the
        page."""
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
        execution_counts, store_version_ids, deletable = await asyncio.gather(
            _fetch_execution_counts(user_id, agents),
            _fetch_matching_store_version_ids(agents),
            shared_entries.deletable_entries(agents, user_id, memberships),
        )
        return agents, execution_counts, store_version_ids, deletable

    (
        (library_agents, execution_counts, store_version_ids, deletable),
        agent_count,
        schedule_info,
    ) = await asyncio.gather(
        page_with_page_reads(),
        prisma.models.LibraryAgent.prisma().count(where=where_clause),
        _fetch_schedule_info(user_id, exact_scope=True),
    )

    logger.debug(f"Retrieved {len(library_agents)} library agents for user #{user_id}")

    # Only pass valid agents to the response
    valid_library_agents: list[library_model.LibraryAgent] = []

    for agent in library_agents:
        try:
            library_agent = library_model.LibraryAgent.from_db(
                agent,
                execution_count_override=execution_counts.get(
                    _library_agent_scope_key(agent)
                ),
                schedule_info=schedule_info,
                store_listing_version_id=store_version_ids.get(
                    (agent.agentGraphId, agent.agentGraphVersion)
                ),
                can_delete=deletable.get(agent.id),
            )
            valid_library_agents.append(
                _as_its_reader_has_it(library_agent, agent, user_id)
            )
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
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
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
        organization_id, team_id_restriction: Only the user's own favorites
            tagged with exactly this organization and team (``None`` being the
            organization's home).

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
        organization_id=organization_id,
        team_id_restriction=team_id_restriction,
        exact_scope=True,
    )


async def get_library_agent(
    id: str,
    user_id: str,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
    exact_scope: bool = False,
) -> library_model.LibraryAgent:
    candidate = await prisma.models.LibraryAgent.prisma().find_unique(where={"id": id})
    if (
        candidate is None
        or candidate.isDeleted
        or (organization_id is not None and candidate.organizationId != organization_id)
        or (team_id_restriction is not None and candidate.teamId != team_id_restriction)
        or (
            exact_scope
            and (candidate.organizationId, candidate.teamId)
            != (organization_id, team_id_restriction)
        )
        or not await shared_entries.may_use_entry(
            candidate, user_id, ownership.SharedAction.VIEW
        )
    ):
        raise NotFoundError(f"Library agent #{id} not found")

    schedules: asyncio.Task[library_model.ScheduleInfo] | None = None
    try:
        async with live_resource_access_barrier(
            user_id,
            candidate.organizationId,
            candidate.teamId,
            "view",
        ) as allowed:
            if not allowed:
                raise NotAuthorizedError("Resource scope is inactive")
            # The schedules come from the scheduler, which can be slow: read
            # them beside the entry, not under the workflow's lock, whose
            # transaction holds a request slot while it is open. Started
            # before the entry is read again under that lock, so the two
            # overlap; an entry gone meanwhile costs one scheduler read.
            schedules = asyncio.create_task(
                _fetch_schedule_info(
                    user_id, graph_id=candidate.agentGraphId, exact_scope=True
                )
            )
            async with agent_graph_view_barrier(
                candidate.agentGraphId,
                user_id,
                candidate.organizationId,
                candidate.teamId,
            ):
                with_schedules = await _get_checked_library_agent(candidate, user_id)
        return with_schedules(await schedules)
    except BaseException:
        # Whichever step failed, a barrier's exit included, the scheduler's
        # read isn't left running.
        if schedules is not None:
            schedules.cancel()
        raise


async def _get_checked_library_agent(
    candidate: prisma.models.LibraryAgent, user_id: str
) -> Callable[[library_model.ScheduleInfo], library_model.LibraryAgent]:
    """
    The library entry *candidate*, read in full, if it is still the entry
    that was checked: the same owner, organization, team and workflow, and
    not deleted. Its schedules aren't read here (`get_library_agent`).

    Args:
        candidate: The entry as read before its checks.
        user_id: ID of the authenticated user.

    Returns:
        What makes the LibraryAgent from what was read, given its schedules.

    Raises:
        NotFoundError: If the entry changed since, or its graph relation does
            not exist.
        DatabaseError: If there's an error during retrieval.
    """
    organization_id, team_id = candidate.organizationId, candidate.teamId
    library_agent = await prisma.models.LibraryAgent.prisma().find_first(
        where={
            "id": candidate.id,
            **shared_entries.entry_owner_where(candidate),
            # A person's entry is pinned to its user only; this pins its type
            # too, as the shared ones' already is.
            "ownerType": candidate.ownerType,
            "isDeleted": False,
            "organizationId": organization_id,
            "teamId": team_id,
            "agentGraphId": candidate.agentGraphId,
        },
        include=library_agent_include(
            user_id,
            execution_scope=(organization_id, team_id),
        ),
    )

    if not library_agent:
        raise NotFoundError(f"Library agent #{candidate.id} not found")

    if not library_agent.AgentGraph:
        raise NotFoundError(f"Agent graph for library agent #{candidate.id} not found")

    (
        store_listing,
        store_version_ids,
        sub_graphs,
        deletable,
        updatable,
        settings,
    ) = await asyncio.gather(
        _fetch_store_listing(library_agent.AgentGraph.id),
        _fetch_matching_store_version_ids([library_agent]),
        graph_db.get_sub_graphs(library_agent.AgentGraph),
        shared_entries.deletable_entries([library_agent], user_id),
        shared_entries.updatable_entries([library_agent], user_id),
        settings_if_archived(library_agent, user_id),
    )

    def with_schedules(
        schedule_info: library_model.ScheduleInfo,
    ) -> library_model.LibraryAgent:
        shown = library_model.LibraryAgent.from_db(
            library_agent,
            sub_graphs=sub_graphs,
            store_listing=store_listing,
            schedule_info=schedule_info,
            store_listing_version_id=store_version_ids.get(
                (library_agent.agentGraphId, library_agent.agentGraphVersion)
            ),
            can_delete=deletable.get(library_agent.id),
            can_update=updatable.get(library_agent.id),
        )
        return shown.model_copy(update=settings) if settings else shown

    return with_schedules


async def settings_if_archived(
    entry: prisma.models.LibraryAgent, user_id: str
) -> dict[str, GraphSettings]:
    """The settings to show for an archived entry instead of its own: a run of its
    version takes those of a live one, if there is any."""
    if not entry.isArchived:
        return {}
    return {
        "settings": await graph_db.get_graph_settings(
            user_id,
            entry.agentGraphId,
            entry.agentGraphVersion,
            entry.organizationId,
            entry.teamId,
        )
    }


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
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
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
    where: prisma.types.LibraryAgentWhereInput = {
        "userId": user_id,
        "agentGraphId": store_listing_version.agentGraphId,
        "agentGraphVersion": store_listing_version.agentGraphVersion,
        "isDeleted": False,
    }
    if organization_id is not None:
        where["organizationId"] = organization_id
        where["teamId"] = team_id_restriction
    agent = await prisma.models.LibraryAgent.prisma().find_first(
        where=where,
        include=library_agent_include(
            user_id,
            execution_scope=(organization_id, team_id_restriction),
        ),
    )
    if not agent:
        return None
    schedule_info = await _fetch_schedule_info(
        user_id, graph_id=agent.agentGraphId, exact_scope=True
    )
    return library_model.LibraryAgent.from_db(agent, schedule_info=schedule_info)


async def get_library_agent_scopes(
    user_id: str, library_agent_ids: list[str]
) -> dict[str, tuple[str | None, str | None]]:
    """The organization and team of each of the user's live library agents
    among these ids.

    Deleted entries and ids that aren't the user's are left out.
    """
    if not library_agent_ids:
        return {}
    rows = await prisma.models.LibraryAgent.prisma().find_many(
        where={"id": {"in": library_agent_ids}, "userId": user_id, "isDeleted": False}
    )
    return {row.id: (row.organizationId, row.teamId) for row in rows}


async def get_library_agent_id_by_graph_id(
    user_id: str,
    graph_id: str,
    organization_id: str | None,
    team_id: str | None,
) -> str | None:
    """Id-only lookup for building deep links (e.g. the expert run post) —
    no relation includes, no schedule info, unlike the full getter below."""
    entries = await prisma.models.LibraryAgent.prisma().find_many(
        where={
            "agentGraphId": graph_id,
            # The user's own entry, or their team's or organization's one
            # there: whoever runs in this scope sees both.
            "OR": [{"userId": user_id}, {"userId": None}],
            "organizationId": organization_id,
            "teamId": team_id,
            "isDeleted": False,
        },
        order=graph_db.OLDEST_ENTRY_FIRST,
    )
    agent = graph_db.nearest_entry(entries, user_id)
    return agent.id if agent else None


async def get_library_agent_scopes_by_any_id(
    user_id: str, agent_ids: list[str]
) -> dict[str, list[tuple[str | None, str | None]]]:
    """The organization and team of every live library entry each id names,
    as the entry's own id or as its graph's, of those the user may reach:
    their own, and those a team or organization owns where they are an
    active member. One read of the tags, after one of their memberships.

    Ids that name none are left out.
    """
    if not agent_ids:
        return {}
    rows = await prisma.models.LibraryAgent.prisma().find_many(
        where={
            "isDeleted": False,
            "OR": [{"id": {"in": agent_ids}}, {"agentGraphId": {"in": agent_ids}}],
            "AND": [await _entries_reached_by(user_id)],
        }
    )
    wanted = set(agent_ids)
    scopes: dict[str, list[tuple[str | None, str | None]]] = {}
    for row in rows:
        for agent_id in wanted.intersection((row.id, row.agentGraphId)):
            scopes.setdefault(agent_id, []).append((row.organizationId, row.teamId))
    return scopes


async def get_library_agent_id_in_tenant(
    user_id: str,
    graph_id: str,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
) -> str | None:
    """Whether the user's library holds *graph_id*: an entry of their own, or
    one a team or organization owns where they are an active member. By the
    entry's id alone: no relation includes, no schedule info, unlike the full
    getter.

    An archived entry counts. With ``organization_id`` only an entry in that
    organization does, as an External API call sees them;
    with ``team_id_restriction`` too, only one in that team of it.
    """
    where: prisma.types.LibraryAgentWhereInput = {
        "agentGraphId": graph_id,
        "isDeleted": False,
        "AND": [await _entries_reached_by(user_id)],
    }
    if organization_id is not None:
        where["organizationId"] = organization_id
        if team_id_restriction is not None:
            where["teamId"] = team_id_restriction
    agent = await prisma.models.LibraryAgent.prisma().find_first(where=where)
    return agent.id if agent else None


async def _entries_reached_by(user_id: str) -> prisma.types.LibraryAgentWhereInput:
    """The library entries *user_id* may reach: their own, and those a team or
    organization owns, which name no user, where they are an active member."""
    organization_ids = await ownership.member_organization_ids(user_id)
    return {
        "OR": [
            {"userId": user_id},
            {"userId": None, "organizationId": {"in": organization_ids}},
        ]
    }


async def resolve_unique_library_agent_scope(
    user_id: str,
    graph_id: str,
    graph_version: int | None = None,
) -> tuple[str, str | None] | None:
    where: prisma.types.LibraryAgentWhereInput = {
        "userId": user_id,
        "agentGraphId": graph_id,
        "isDeleted": False,
        "isArchived": False,
    }
    if graph_version is not None:
        where["agentGraphVersion"] = graph_version
    agents = await prisma.models.LibraryAgent.prisma().find_many(where=where)
    scopes = {
        (agent.organizationId, agent.teamId)
        for agent in agents
        if agent.organizationId is not None
    }
    if len(scopes) != 1:
        return None
    return scopes.pop()


async def get_library_agent_refs_by_graph_ids(
    user_id: str,
    graph_ids: list[str],
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
    personal_only: bool = False,
    *,
    include_deleted: bool = False,
) -> list[library_model.LibraryAgentRef]:
    """Resolve display name + id for the given graphs in one query.

    Batched counterpart to :func:`get_library_agent_id_by_graph_id`, for
    callers (e.g. the morning briefing) that need to label a known handful
    of runs and would otherwise page through the whole library.

    One newest ref is returned per exact graph and tenant scope. The same
    marketplace graph can legitimately be installed into several teams.
    ``@@unique([userId, agentGraphId, agentGraphVersion])`` allows several
    rows per graph, so exactly one ref per graph is returned — the nearest
    entry (`graph.nearest_entry`), of several alike the newest version — instead of
    whichever row the DB happened to return last.

    With ``include_deleted`` a graph whose every library row was removed
    still resolves to its last name, marked ``is_deleted``; a live row
    always wins over a removed one.
    """
    if not graph_ids:
        return []
    where: prisma.types.LibraryAgentWhereInput = {
        "agentGraphId": {"in": graph_ids},
    }
    if organization_id is None:
        where["userId"] = user_id
        if personal_only:
            where["organizationId"] = {"in": await personal_org_ids(user_id)}
    else:
        team_ids = await get_user_team_ids(user_id, organization_id)
        where["AND"] = [
            visibility_filter(
                user_id,
                organization_id,
                team_ids,
                team_id_restriction=team_id_restriction,
            )
        ]
    if not include_deleted:
        where["isDeleted"] = False
    agents = await prisma.models.LibraryAgent.prisma().find_many(
        where=where,
        include={"AgentGraph": True},
        order=graph_db.OLDEST_ENTRY_FIRST,
    )
    agents.sort(
        key=lambda agent: (
            not shared_entries.is_usable_entry(agent, user_id),
            agent.isDeleted,
            *graph_db.nearest_entry_first(agent, user_id),
        )
    )
    newest_by_scope = {
        (agent.agentGraphId, agent.organizationId, agent.teamId): (
            _ref_of(agent, user_id)
        )
        # The last one for a graph stays.
        for agent in reversed(agents)
    }
    return list(newest_by_scope.values())


def _ref_of(
    entry: prisma.models.LibraryAgent, user_id: str
) -> library_model.LibraryAgentRef:
    """How *user_id* names and opens *entry*'s workflow. A teammate's own entry only
    lends the workflow's name: they can't open it, and its picture and the name it was
    given are the teammate's."""
    opens = shared_entries.is_usable_entry(entry, user_id)
    return library_model.LibraryAgentRef(
        id=entry.id if opens else None,
        graph_id=entry.agentGraphId,
        name=library_model.library_display_name(
            entry.name if opens else None,
            entry.AgentGraph.name if entry.AgentGraph else None,
        ),
        image_url=entry.imageUrl if opens else None,
        is_deleted=entry.isDeleted,
        organization_id=entry.organizationId,
        team_id=entry.teamId,
    )


def _as_its_reader_has_it(
    shown: library_model.LibraryAgent,
    entry: prisma.models.LibraryAgent,
    user_id: str,
) -> library_model.LibraryAgent:
    """*entry* as *user_id* sees it. What a teammate did with their own is theirs: its
    name, picture and description, its folder, its marks, when they added and last ran
    it. Nor does anybody run with a teammate's settings. Each is as a workflow has it
    without any."""
    if shared_entries.is_usable_entry(entry, user_id):
        return shown
    workflow = entry.AgentGraph
    return shown.model_copy(
        update={
            "settings": GraphSettings(),
            "image_url": None,
            "folder_id": None,
            "folder_name": None,
            "is_favorite": False,
            "is_hidden": False,
            "last_run_at": None,
            "name": (workflow and workflow.name) or "",
            "description": (workflow and workflow.description) or "",
            **(
                {
                    "created_at": workflow.createdAt,
                    "updated_at": workflow.updatedAt or workflow.createdAt,
                }
                if workflow
                else {}
            ),
        }
    )


async def get_library_agent_by_graph_id(
    user_id: str,
    graph_id: str,
    graph_version: Optional[int] = None,
    include_archived: bool = False,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
    include_granted: bool = False,
    exact_scope: bool = False,
    leave_out_teammates: bool = False,
    owner_of_version: Optional[int] = None,
) -> library_model.LibraryAgent | None:
    """The library entry for the workflow, the nearest one when several are in the
    organization and team (`graph.nearest_entry`).

    Args:
        leave_out_teammates: Never answer with a teammate's own entry: for a
            caller that runs the workflow, which nobody does through another
            person's entry.
        owner_of_version: Only the entry of whoever owns this version of the
            workflow (`_version_entry_owner`), at whatever version it is: the
            one that a save moves. The nearest one is what the user sees, and
            can be their own for a workflow that is the team's.
    """
    resolved_via_grant = False
    granted_graph: prisma.models.AgentGraph | None = None
    filter: prisma.types.LibraryAgentWhereInput = {
        "agentGraphId": graph_id,
        "isDeleted": False,
    }
    if organization_id is None:
        filter["userId"] = user_id
        if exact_scope:
            filter["organizationId"] = None
            filter["teamId"] = None
    elif exact_scope:
        filter["organizationId"] = organization_id
        filter["teamId"] = team_id_restriction
    else:
        team_ids = await get_user_team_ids(user_id, organization_id)
        filter["AND"] = [
            visibility_filter(
                user_id,
                organization_id,
                team_ids,
                team_id_restriction=team_id_restriction,
            )
        ]
    if not include_archived:
        filter["isArchived"] = False
    if graph_version is not None:
        filter["agentGraphVersion"] = graph_version
    if leave_out_teammates:
        filter["AND"] = [
            *filter.get("AND", []),
            {"OR": [{"userId": user_id}, {"userId": None}]},
        ]
    if owner_of_version is not None:
        owner = await _version_entry_owner(
            user_id, graph_id, owner_of_version, organization_id, team_id_restriction
        )
        filter = {**filter, **owner}

    agent = graph_db.nearest_entry(
        await prisma.models.LibraryAgent.prisma().find_many(
            where=filter, order=graph_db.OLDEST_ENTRY_FIRST
        ),
        user_id,
    )
    if not agent and include_granted and organization_id is not None:
        grants = await resolve_graph_grants(
            user_id,
            graph_id,
            capability=GrantCapability.VIEW,
            organization_id=organization_id,
            team_id_restriction=team_id_restriction,
        )
        if graph_version is not None:
            grants = [
                grant for grant in grants if grant_covers_version(grant, graph_version)
            ]

        for grant in grants:
            candidate = await prisma.models.AgentGraph.prisma().find_first(
                where=version_it_opens(grant),
                order={"version": "desc"},
            )
            if candidate is not None and graph_version in (None, candidate.version):
                granted_graph = candidate
                break

        if granted_graph is None:
            return None
        if leave_out_teammates and granted_graph.userId not in (user_id, None):
            return None

        resolved_via_grant = True

        granted_filter: prisma.types.LibraryAgentWhereInput = {
            "agentGraphId": graph_id,
            "agentGraphVersion": granted_graph.version,
            "userId": granted_graph.userId,
            "organizationId": granted_graph.organizationId,
            "isDeleted": False,
        }
        if not include_archived:
            granted_filter["isArchived"] = False
        agent = await prisma.models.LibraryAgent.prisma().find_first(
            where=granted_filter,
            include=library_agent_include(user_id, include_executions=False),
        )
    if not agent:
        return None

    agent = await prisma.models.LibraryAgent.prisma().find_first(
        where={
            "id": agent.id,
            "organizationId": agent.organizationId,
            "teamId": agent.teamId,
            "isDeleted": False,
        },
        include=library_agent_include(
            user_id,
            execution_scope=(agent.organizationId, agent.teamId),
        ),
    )
    if not agent:
        return None

    assert agent.AgentGraph  # make type checker happy
    # Include sub-graphs so we can make a full credentials input schema
    sub_graphs, schedule_info, updatable = await asyncio.gather(
        graph_db.get_sub_graphs(agent.AgentGraph),
        _fetch_schedule_info(user_id, graph_id=agent.agentGraphId, exact_scope=True),
        shared_entries.updatable_entries([agent], user_id),
    )
    result = library_model.LibraryAgent.from_db(
        agent,
        sub_graphs=sub_graphs,
        schedule_info=schedule_info,
        can_update=updatable.get(agent.id),
    )
    if resolved_via_grant:
        assert organization_id is not None
        assert granted_graph is not None
        return _sanitize_granted_library_agent(
            result,
            granted_graph,
            organization_id,
            team_id_restriction,
        )
    return _as_its_reader_has_it(result, agent, user_id)


async def add_generated_agent_image(
    graph: graph_db.GraphBaseMeta,
    user_id: str,
    library_agent_id: str,
    organization_id: str | None,
    team_id: str | None,
) -> Optional[prisma.models.LibraryAgent]:
    """
    Generates an image for the specified LibraryAgent and updates its record.
    """

    async def generate_and_attach() -> Optional[prisma.models.LibraryAgent]:
        exact_scope = {
            "id": library_agent_id,
            # The user's entry, or the one their team or organization keeps
            # for its workflow, which they just saved.
            "OR": [{"userId": user_id}, {"userId": None}],
            "organizationId": organization_id,
            "teamId": team_id,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "isDeleted": False,
        }
        current = await prisma.models.LibraryAgent.prisma().find_first(
            where=exact_scope
        )
        if current is None:
            return None

        # A thumbnail lives in the user's media like a submission's, so the
        # existence check finds it and a re-add doesn't spend another
        # generation from the user's daily allowance.
        filename = f"agent_{graph.id}.jpeg"
        image_url = await store_media.check_media_exists(user_id, filename)
        if image_url is None:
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

        updated = await prisma.models.LibraryAgent.prisma().update_many(
            where=exact_scope,
            data={"imageUrl": image_url},
        )
        if updated != 1:
            return None
        return await prisma.models.LibraryAgent.prisma().find_first(where=exact_scope)

    try:
        if not await credit_db().has_live_resource_access(
            user_id, organization_id, team_id, "create"
        ):
            return None
        return await generate_and_attach()
    except Exception as e:
        logger.warning(f"Error generating and uploading agent image: {e}")
        return None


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
    graph_entries = (
        [graph, *graph.sub_graphs] if create_library_agents_for_sub_graphs else [graph]
    )
    async with AsyncExitStack() as stack:
        for graph_id in sorted({entry.id for entry in graph_entries}):
            await stack.enter_async_context(agent_graph_attachment_barrier(graph_id))
        return await _create_library_agent_locked(
            graph,
            user_id,
            hitl_safe_mode=hitl_safe_mode,
            create_library_agents_for_sub_graphs=create_library_agents_for_sub_graphs,
            folder_id=folder_id,
            is_hidden=is_hidden,
            organization_id=organization_id,
            team_id=team_id,
        )


async def _create_library_agent_locked(
    graph: graph_db.GraphModel,
    user_id: str,
    hitl_safe_mode: bool = True,
    create_library_agents_for_sub_graphs: bool = True,
    folder_id: str | None = None,
    is_hidden: bool = False,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> list[library_model.LibraryAgent]:
    logger.info(
        f"Creating library agent for graph #{graph.id} v{graph.version}; user:<redacted>"
    )

    # Library entries are the ADDING user's bookmarks: their tenancy is the
    # adder's active org (not the graph publisher's org — tagging with the
    # publisher's org would hide a marketplace add from the user's own org
    # context). A caller naming no org adds the workflow where it lives while
    # the user works there, so a restored entry keeps its place, and anywhere
    # else in their personal org (`tenancy_for_new_row`).
    if organization_id is None:
        organization_id, team_id = await resolve_member_tenancy(
            user_id, graph.organization_id, graph.team_id
        )
    organization_id, team_id = await tenancy_for_new_row(
        user_id, organization_id, team_id
    )
    _, team_id = await canonical_personal_scope(organization_id, team_id)

    if folder_id:
        folder = await get_folder(
            folder_id,
            user_id,
            organization_id=organization_id,
            team_id_restriction=team_id,
        )
        if (folder.organization_id, folder.team_id) != (organization_id, team_id):
            raise FolderValidationError(
                "Agent and folder must have the same organization and team"
            )

    graph_entries = (
        [graph, *graph.sub_graphs] if create_library_agents_for_sub_graphs else [graph]
    )

    async with transaction() as tx:
        # A version its team or organization owns, here, gets their one entry
        # (`shared_entries`); any other gets the user's own.
        shared_owners = [
            await shared_entries.shared_owner_here(
                tx, graph_entry.id, graph_entry.version, organization_id, team_id
            )
            for graph_entry in graph_entries
        ]
        if any(shared_owners):
            await ownership.require_shared_role(
                user_id, organization_id, team_id, ownership.SharedAction.EDIT, tx
            )
            if folder_id:
                raise FolderValidationError(SHARED_ENTRY_IN_FOLDER)
        if graph.user_id == user_id:
            # A version shared here was found so by `shared_owner_here`.
            for graph_entry, shared_owner in zip(graph_entries, shared_owners):
                if shared_owner is not None:
                    continue
                current = await prisma.models.AgentGraph.prisma(tx).find_first(
                    where={
                        "id": graph_entry.id,
                        "version": graph_entry.version,
                        "userId": user_id,
                        "organizationId": organization_id,
                        "teamId": team_id,
                    }
                )
                if current is None:
                    raise NotFoundError(
                        f"Graph #{graph_entry.id} v{graph_entry.version} "
                        "is no longer owned in this workspace"
                    )
        settings = GraphSettings(
            human_in_the_loop_safe_mode=hitl_safe_mode,
        ).model_dump()
        include = library_agent_include(
            user_id, include_nodes=False, include_executions=False
        )
        library_agents = await asyncio.gather(
            *(
                (
                    shared_entries.upsert_shared_entry(
                        tx,
                        graph_id=graph_entry.id,
                        version=graph_entry.version,
                        owner_type=shared_owner,
                        organization_id=cast(str, organization_id),
                        team_id=team_id,
                        scope_key=library_scope_key(organization_id, team_id),
                        is_hidden=is_hidden,
                        settings=settings,
                        include=include,
                    )
                    if shared_owner is not None
                    else prisma.models.LibraryAgent.prisma(tx).upsert(
                        where={
                            "userId_agentGraphId_agentGraphVersion_scopeKey": {
                                "userId": user_id,
                                "agentGraphId": graph_entry.id,
                                "agentGraphVersion": graph_entry.version,
                                "scopeKey": library_scope_key(organization_id, team_id),
                            }
                        },
                        data={
                            "create": prisma.types.LibraryAgentCreateInput(
                                isCreatedByUser=(user_id == graph.user_id),
                                isHidden=is_hidden,
                                useGraphIsActiveVersion=True,
                                scopeKey=library_scope_key(organization_id, team_id),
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
                                settings=SafeJson(settings),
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
                                **(
                                    {"Folder": {"connect": {"id": folder_id}}}
                                    if folder_id and graph_entry is graph
                                    else {}
                                ),
                            },
                        },
                        include=include,
                    )
                )
                for graph_entry, shared_owner in zip(graph_entries, shared_owners)
            )
        )

    # Generate images for the main graph and sub-graphs, and refresh the
    # library-agent embedding so the create-time similarity gate can find
    # this agent next time the user describes a goal.
    for agent, graph in zip(library_agents, graph_entries):
        spawn_background_task(
            add_generated_agent_image(
                graph,
                user_id,
                agent.id,
                organization_id,
                team_id,
            ),
            name=f"library-agent-image:{agent.id}",
        )
        schedule_library_agent_embedding(
            agent.id,
            user_id,
            graph,
            organization_id,
            team_id,
        )

    schedule_info = await _fetch_schedule_info(user_id, exact_scope=True)
    return [
        library_model.LibraryAgent.from_db(agent, schedule_info=schedule_info)
        for agent in library_agents
    ]


async def update_agent_version_in_library(
    user_id: str,
    agent_graph_id: str,
    agent_graph_version: int,
    organization_id: str | None = None,
    team_id: str | None = None,
    library_agent_id: str | None = None,
    *,
    organization_ids: Optional[frozenset[str | None]] = None,
    version_tenancy: tuple[str, str | None] | None = None,
    extra_fields: Optional[prisma.types.LibraryAgentUpdateManyMutationInput] = None,
    settings: Optional[GraphSettings] = None,
    shared_entry: Optional[prisma.types.LibraryAgentWhereInput] = None,
) -> library_model.LibraryAgent:
    """
    Updates the agent version in the library for any agent owned by the user.

    Args:
        user_id: Owner of the LibraryAgent.
        agent_graph_id: The agent graph's ID to update.
        agent_graph_version: The new version of the agent graph.
        organization_id: Exact organization scope of the entry to update.
        team_id: Exact team scope of the entry to update; ``None`` means the
            organization-home scope.
        library_agent_id: The entry to move; without it, the user's oldest
            entry for the graph in that scope, one that isn't deleted first.
        organization_ids: Further confine the change to entries in these
            organizations, so that a call acting in one organization moves only
            its own entry and removes none of another's, and onto none of the
            user's own versions outside them.
        version_tenancy: The org and team a save of the entry's own workflow
            put the new version in, which the entry takes in the same write
            when it is elsewhere, as a workflow from before orgs is (an owned
            entry's tenancy is its version's,
            ``enforce_owned_library_agent_tenancy``). Never another user's
            marketplace version's, whose org an entry mustn't take.
        extra_fields: Other fields of the entry to write in the same
            transaction, so a refused version leaves them as they were.
        settings: Settings of the entry to save there too.
        shared_entry: The owner of ``library_agent_id`` when that is a team's or an
            organization's, which the user may change. It can be the entry a team
            keeps for a marketplace workflow, whose versions aren't the team's.

    When the entry takes the place of one that a team's expert has, it takes over what
    the expert has of it: the settings it runs the workflow with, and how the library
    shows it (`entry_experts_keep`). To send along something else, the user needs to
    manage the team's experts, as for changing the expert's entry itself.

    Raises:
        DatabaseError: If there's an error with the update.
        NotFoundError: If no library agent is found for this user and agent,
            or the target version doesn't exist or is another user's that
            isn't approved in the marketplace.
        LibraryAgentInAnotherOrganizationError: If the target version is in
            the user's library in an organization outside ``organization_ids``.
        NotAuthorizedError: If the target version is one of the user's own,
            outside ``organization_ids``, or if *settings* or *extra_fields*
            would change what a team's expert has and the user doesn't manage the
            team's experts. Nothing is changed then.
    """
    logger.debug(
        f"Updating agent version in library for user #{user_id}, "
        f"agent #{agent_graph_id} v{agent_graph_version}"
    )
    organization_id, team_id = await canonical_personal_scope(organization_id, team_id)
    scope_key = library_scope_key(organization_id, team_id)
    owner = shared_entry or await _version_entry_owner(
        user_id, agent_graph_id, agent_graph_version, organization_id, team_id
    )
    entry: prisma.types.LibraryAgentWhereInput = {
        **owner,
        "agentGraphId": agent_graph_id,
        "scopeKey": scope_key,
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
            tx,
            user_id,
            agent_graph_id,
            agent_graph_version,
            organization_ids,
            shared_place=(
                (organization_id, team_id) if shared_entry is not None else None
            ),
        )
        # The entry, and any it takes the place of, there or where it moves to.
        scopes = [scope_key]
        if version_tenancy is not None:
            scopes.append(library_scope_key(*version_tenancy))
        giving_way: prisma.types.LibraryAgentWhereInput = {
            **owner,
            "agentGraphId": agent_graph_id,
            "agentGraphVersion": agent_graph_version,
            "scopeKey": {"in": scopes},
        }
        await graph_db.lock_library_entries(tx, {"OR": [entry, giving_way]})
        library_agent = await prisma.models.LibraryAgent.prisma(tx).find_first(
            where=entry, order=[{"isDeleted": "asc"}, *graph_db.OLDEST_ENTRY_FIRST]
        )
        if library_agent is None:
            raise NotFoundError(NOT_IN_LIBRARY)
        tenancy = (library_agent.organizationId, library_agent.teamId)
        moved: prisma.types.LibraryAgentUpdateInput = {}
        if version_tenancy is not None and version_tenancy != tenancy:
            moved = await _entry_moved_to(
                library_agent,
                organization_id=version_tenancy[0],
                team_id=version_tenancy[1],
                client=tx,
            )
            tenancy = version_tenancy
            scope_key = library_scope_key(*version_tenancy)

        # An entry is unique per user, graph, version and scope, so one already
        # on the target version in the scope it ends up in gives way; another
        # organization's isn't this call's to remove.
        conflicts = await prisma.models.LibraryAgent.prisma(tx).find_many(
            where={
                **owner,
                "agentGraphId": agent_graph_id,
                "agentGraphVersion": agent_graph_version,
                "scopeKey": scope_key,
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
        base = library_model.parse_settings(library_agent.settings)
        sent = settings.model_dump(exclude_unset=True) if settings else {}
        experts = None
        if conflicts:
            staying = [library_agent, *(c for c in conflicts if not c.isDeleted)]
            experts = await shared_entries.entry_experts_keep(tx, staying)
            if experts is not None and (
                experts.settings.model_copy(update=sent) != experts.settings
                or any(
                    (extra_fields or {}).get(field, has) != has
                    for field, has in experts.fields.items()
                )
            ):
                for each in staying:
                    await shared_entries.require_may_change(each, user_id, tx)
            await _move_expert_workflows(tx, conflicts, library_agent.id)
            await prisma.models.LibraryAgent.prisma(tx).delete_many(
                where={"id": {"in": [conflict.id for conflict in conflicts]}}
            )

        if settings is not None or experts is not None:
            kept = (experts.settings if experts else base).model_copy(update=sent)
            extra_fields = {
                **(experts.fields if experts else {}),
                **(extra_fields or {}),
                "settings": SafeJson(kept.model_dump()),
            }
        if extra_fields:
            await prisma.models.LibraryAgent.prisma(tx).update_many(
                where={"id": library_agent.id, **owner},
                data=extra_fields,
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
                **moved,
            },
            include=library_agent_include(user_id, execution_scope=tenancy),
        )

    if lib is None:
        raise NotFoundError(
            f"Failed to update library agent for {agent_graph_id} v{agent_graph_version}"
        )

    sub_graphs = (
        await graph_db.get_sub_graphs(lib.AgentGraph) if lib.AgentGraph else None
    )
    schedule_info = await _fetch_schedule_info(
        user_id, graph_id=agent_graph_id, exact_scope=True
    )
    library_agent = library_model.LibraryAgent.from_db(
        lib, sub_graphs=sub_graphs, schedule_info=schedule_info
    )

    # Re-embed so name/description/instructions changes are reflected in
    # similarity search results before the next create-time gate runs.
    assert lib.AgentGraph is not None  # for type checker
    schedule_library_agent_embedding(
        library_agent.id,
        user_id,
        lib.AgentGraph,
        lib.organizationId,
        lib.teamId,
    )

    return library_agent


async def _version_entry_owner(
    user_id: str,
    graph_id: str,
    version: int,
    organization_id: str | None,
    team_id: str | None,
) -> prisma.types.LibraryAgentWhereInput:
    """Whose entry for the graph here moving to *version* changes: the team's
    or organization's own, when the version is theirs and lives here and the
    user's role there allows editing it, or else the user's own.

    Raises:
        NotAuthorizedError: the version is a team's or organization's here,
            and the user's role refuses editing it.
    """
    owner_type = await shared_entries.shared_owner_here(
        None, graph_id, version, organization_id, team_id
    )
    if owner_type is None:
        return {"userId": user_id}
    await ownership.require_shared_role(
        user_id, organization_id, team_id, ownership.SharedAction.EDIT
    )
    return {"userId": None, "ownerType": owner_type}


async def create_graph_in_library(
    graph: graph_db.Graph,
    user_id: str,
    folder_id: str | None = None,
    is_hidden: bool = False,
    organization_id: str | None = None,
    team_id: str | None = None,
    new_graph_id: str | None = None,
) -> tuple[graph_db.GraphModel, library_model.LibraryAgent]:
    """Without ``organization_id`` the graph goes, with its library entry, to
    the user's personal org and its default team (`tenancy_for_new_row`),
    looked up once for both, so they can't land in two workspaces.

    The graph is built and its credentials checked, refreshing a token that
    has expired, before its database writes and outside their barrier
    (`checked_writes`): only those writes run under the scope's locks.

    *new_graph_id*, minted by the caller once per workflow, is the new
    workflow's id: a resend of this call, made when its answer was lost,
    finds version 1 of it, saved by the caller, and answers with it and its
    library entry rather than saving a second workflow
    (`_library_entry_of_made_graph`). That is looked up before the graph is
    built, so a resend checks no credential and refreshes no token."""
    organization_id, team_id = await tenancy_for_new_row(
        user_id, organization_id, team_id
    )

    async def answer_with(
        made: graph_db.GraphModel,
    ) -> tuple[graph_db.GraphModel, library_model.LibraryAgent]:
        """What a send that finds the workflow made answers: it, and its
        library entry (`_library_entry_of_made_graph`)."""
        return made, await _library_entry_of_made_graph(
            made, user_id, folder_id, is_hidden, organization_id, team_id
        )

    if made := await _workflow_made(new_graph_id, user_id, organization_id, team_id):
        async with checked_writes(user_id, organization_id, team_id, "create"):
            return await answer_with(made)
    await refuse_without_access(user_id, organization_id, team_id, "create")
    graph_model = await _new_graph_model(graph, user_id, organization_id, new_graph_id)
    async with checked_writes(user_id, organization_id, team_id, "create"):
        try:
            return await _create_graph_in_library_locked(
                graph_model,
                user_id,
                folder_id,
                is_hidden,
                organization_id,
                team_id,
                # Its version 1's save key too: a send that missed the
                # lookup and finds version 1 saved since numbers its own
                # version 2, which the key then refuses.
                save_key=new_graph_id,
            )
        except prisma.errors.UniqueViolationError:
            # Another send of this workflow saved it first.
            made = await _workflow_made(new_graph_id, user_id, organization_id, team_id)
            if made is None:
                raise
            return await answer_with(made)


async def _workflow_made(
    graph_id: str | None,
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
) -> graph_db.GraphModel | None:
    """Version 1 of *graph_id*, saved by *user_id* in the organization and
    team: what a send of a create keyed by it made. None for no key."""
    if graph_id is None:
        return None
    return await _version_saved(
        graph_id, user_id, organization_id, team_id, {"version": 1}
    )


async def _library_entry_of_made_graph(
    graph: graph_db.GraphModel,
    user_id: str,
    folder_id: str | None,
    is_hidden: bool,
    organization_id: str | None,
    team_id: str | None,
) -> library_model.LibraryAgent:
    """The library entry of *graph*, version 1 of a workflow a send of this
    create saved: the workflow's entry as it stands, which a later save may
    have moved to its own version, and which a resend leaves there. Only
    where that send stopped before adding the entry is one added, as it
    would have been (`_library_entry_of_new_graph`)."""
    stored_org, stored_team = await canonical_personal_scope(organization_id, team_id)
    entry = await get_library_agent_by_graph_id(
        user_id,
        graph.id,
        include_archived=True,
        organization_id=stored_org,
        team_id_restriction=stored_team,
        exact_scope=True,
        owner_of_version=graph.version,
    )
    if entry is not None:
        return entry
    return await _library_entry_of_new_graph(
        graph, user_id, folder_id, is_hidden, organization_id, team_id, keyed=True
    )


async def _new_graph_model(
    graph: graph_db.Graph,
    user_id: str,
    organization_id: str | None,
    new_graph_id: str | None = None,
) -> graph_db.GraphModel:
    """The new graph a create saves, version 1, with ids of its own, its own
    id *new_graph_id* when given, and its credentials checked against the ones
    the user has in *organization_id*, where it is saved.

    A graph ID belonging to somebody else makes the new graph a copy of
    theirs, such as one Otto saves from the JSON of their workflow: the
    sub-graph nodes it inherited that name one of the user's own graphs are
    blanked, and ones the user added are kept (see
    `graph_db.clear_sub_graph_refs_owned_by`).

    Raises:
        GraphActivationError: a credential it needs is missing or unusable,
            checked before anything is saved, so a credential issue can't
            leave the graph and library agent half-saved.
    """
    if await graph_db.is_others_graph(graph.id, user_id):
        await graph_db.clear_sub_graph_refs_owned_by(
            graph, user_id, edited_from=graph.id
        )
    graph.version = 1
    graph_model = graph_db.make_graph_model(graph, user_id)
    graph_model.reassign_ids(
        user_id=user_id, reassign_graph_id=True, new_graph_id=new_graph_id
    )
    return await _with_credentials_checked(graph_model, user_id, organization_id)


async def _with_credentials_checked(
    graph_model: graph_db.GraphModel, user_id: str, organization_id: str | None
) -> graph_db.GraphModel:
    """*graph_model* with its credentials validated, and stale optional ones
    cleaned, as a save persists it: for an active graph, by the activation
    hook, which can refresh a token with its provider."""
    if graph_model.is_active:
        return await before_graph_activate(
            graph_model, user_id=user_id, organization_id=organization_id
        )
    await clear_unowned_auto_credentials(
        graph_model, user_id, organization_id=organization_id
    )
    return graph_model


async def _create_graph_in_library_locked(
    graph_model: graph_db.GraphModel,
    user_id: str,
    folder_id: str | None = None,
    is_hidden: bool = False,
    organization_id: str | None = None,
    team_id: str | None = None,
    save_key: str | None = None,
) -> tuple[graph_db.GraphModel, library_model.LibraryAgent]:
    """Save *graph_model*, under *save_key* when given, and add it to the
    user's library.

    ``organization_id``/``team_id`` tag both the graph and its library entry,
    which the user must be able to create resources in.
    """
    created_graph = await graph_db.create_graph(
        graph_model,
        user_id,
        organization_id=organization_id,
        team_id=team_id,
        save_key=save_key,
    )
    return created_graph, await _library_entry_of_new_graph(
        created_graph,
        user_id,
        folder_id,
        is_hidden,
        organization_id,
        team_id,
        keyed=save_key is not None,
    )


async def _library_entry_of_new_graph(
    graph: graph_db.GraphModel,
    user_id: str,
    folder_id: str | None,
    is_hidden: bool,
    organization_id: str | None,
    team_id: str | None,
    *,
    keyed: bool,
) -> library_model.LibraryAgent:
    """The library entry of a graph just saved, made or found as it is
    (`create_library_agent` is an upsert).

    The upsert reads, then inserts: another send of the same save, *keyed*,
    can insert the entry between the two, which refuses this one's insert on
    the entry's key. Asked again, the upsert finds that entry. An unkeyed
    save has no other send, so a refusal is raised."""

    async def entry() -> library_model.LibraryAgent:
        library_agents = await create_library_agent(
            graph=graph,
            user_id=user_id,
            create_library_agents_for_sub_graphs=False,
            folder_id=folder_id,
            is_hidden=is_hidden,
            organization_id=organization_id,
            team_id=team_id,
        )
        return library_agents[0]

    try:
        return await entry()
    except prisma.errors.UniqueViolationError:
        if not keyed:
            raise
        return await entry()


async def update_graph_in_library(
    graph: graph_db.Graph,
    user_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
    move_webhook_presets: bool = True,
    save_key: str | None = None,
) -> tuple[graph_db.GraphModel, library_model.LibraryAgent]:
    """Create a new version of an existing graph and update the library entry.

    ``organization_id``/``team_id`` select the exact library installation the
    version is saved for and tag the new version; without them it joins the
    org and team of the graph's newest version, if the user still belongs
    there, and otherwise their personal org and its default team
    (`_tenancy_of_graph`), where a graph in another workspace is refused.
    A call acting in ``organization_id`` may only version a graph whose
    versions are all the user's, within the organizations it may change
    (``writable_organization_ids``), and moves only that installation and
    the webhook presets in its scope.
    ``move_webhook_presets`` False leaves the user's webhook presets on the
    versions they run now.
    A graph ID belonging to somebody else is saved as the caller's own copy.
    Only for what Otto saves: a step sent without its connection gets it back
    (`own_connections_left_out`), so nobody could clear one here.

    The version is built and its credentials checked, refreshing a token that
    has expired, before its database writes and outside their barrier
    (`checked_writes`). The version it replaces gives up its webhooks after
    them: in a checked call, once the call's check has let go; anywhere else,
    at once (`after_the_check`). In a checked call, only the database writes
    run under the scope's locks.

    *save_key*, minted by the caller once per save, is stored on the version
    saved (``AgentGraph.saveKey``, unique per graph): a resend of this call,
    made when its answer was lost, finds that version and answers with it,
    finishing the library entry and the version's activation where the first
    send didn't get that far, rather than adding a second version. The
    version's number can't be the key: a clash on it is also what someone
    else's save looks like. A save of somebody else's graph, a copy, is a
    new workflow, keyed by the same *save_key* as its id.
    """
    if await graph_db.is_others_graph(graph.id, user_id):
        return await fork_graph_in_library(
            graph,
            user_id,
            forked_from_version=graph.version,
            organization_id=organization_id,
            team_id=team_id,
            new_graph_id=save_key,
        )

    if organization_id is None:
        # A caller naming no org, such as a chat in the web app: the version
        # stays where the graph lives, which the personal org may not be.
        # Resolved before the checks below, so they check where it is saved.
        organization_id, team_id = await _tenancy_of_graph(graph.id, user_id)

    saved = await _version_saved_under(
        graph.id, save_key, user_id, organization_id, team_id
    )
    if saved is not None:
        graph_model = saved
    else:
        await refuse_without_access(user_id, organization_id, team_id, "create")
        graph_model = graph_db.make_graph_model(graph, user_id)
        stored_ids = graph_model.reassign_ids(user_id=user_id, reassign_graph_id=False)
        # Otto saves here, and reads no connection of a step.
        left_out = await own_connections_left_out(
            graph_model, stored_ids, user_id, organization_id
        )
        graph_model = await _with_credentials_checked(
            graph_model, user_id, organization_id
        )
        # Only now, so that one that has to be connected again doesn't refuse the
        # save: the next run says so.
        put_back(graph_model, left_out)

    async def save(
        found: graph_db.GraphModel | None,
    ) -> tuple[graph_db.GraphModel, library_model.LibraryAgent]:
        """Save the version, or finish *found*, the one a send of this save
        stored (`_update_graph_in_library_locked`)."""
        return await _update_graph_in_library_locked(
            graph_model,
            user_id,
            organization_id,
            team_id,
            move_webhook_presets=move_webhook_presets,
            save_key=save_key,
            saved=found,
            asked_active=graph.is_active,
        )

    async with checked_writes(user_id, organization_id, team_id, "create"):
        async with agent_graph_attachment_barrier(graph.id):
            try:
                return await save(saved)
            except prisma.errors.UniqueViolationError:
                # Another send of this save stored the version first: this
                # one finds it, and finishes what that one may not have.
                saved = await _version_saved_under(
                    graph.id, save_key, user_id, organization_id, team_id
                )
                if saved is None:
                    raise
                return await save(saved)


async def _tenancy_of_graph(
    graph_id: str, user_id: str
) -> tuple[str | None, str | None]:
    """The org and team of *graph_id*'s newest version, where a save naming
    no org puts its version, while *user_id* is still an active member
    there, or else their own default (`resolve_member_tenancy`). The user's
    own versions are read first; a graph its team or organization owns has
    none of theirs, so it is read by id. What the user may do there the save
    checks. (None, None) for a new graph id, or a graph from before orgs."""
    own = await graph_db.get_graph_all_versions(graph_id, user_id, limit=1)
    if own:
        return await resolve_member_tenancy(
            user_id, own[0].organization_id, own[0].team_id
        )
    newest = await prisma.models.AgentGraph.prisma().find_first(
        where={"id": graph_id}, order={"version": "desc"}
    )
    if newest is None:
        return None, None
    return await resolve_member_tenancy(user_id, newest.organizationId, newest.teamId)


async def _version_saved_under(
    graph_id: str,
    save_key: str | None,
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
) -> graph_db.GraphModel | None:
    """The version of *graph_id* that *user_id* saved under *save_key* in the
    organization and team: what a send of a save keyed by it made. None for
    no key."""
    if save_key is None:
        return None
    return await _version_saved(
        graph_id, user_id, organization_id, team_id, {"saveKey": save_key}
    )


async def _version_saved(
    graph_id: str,
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    which: prisma.types.AgentGraphWhereInput,
) -> graph_db.GraphModel | None:
    """The version of *graph_id* *which* names that *user_id* saved in the
    organization and team, as the database stores them (a version is saved
    only in its graph's scope); None when there is none. A save naming no org
    is stored in the personal org (`create_graph`), so it is looked for there."""
    if organization_id is None:
        organization_id, team_id = await tenancy_for_new_row(user_id, None)
    organization_id, team_id = await canonical_personal_scope(organization_id, team_id)
    saved = await prisma.models.AgentGraph.prisma().find_first(
        where={
            "id": graph_id,
            "createdByUserId": user_id,
            "organizationId": organization_id,
            "teamId": team_id,
            **which,
        }
    )
    if saved is None:
        return None
    return await graph_db.get_graph(
        graph_id, saved.version, user_id=user_id, skip_access_check=True
    )


async def _update_graph_in_library_locked(
    graph_model: graph_db.GraphModel,
    user_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
    move_webhook_presets: bool = True,
    save_key: str | None = None,
    saved: graph_db.GraphModel | None = None,
    asked_active: bool = True,
) -> tuple[graph_db.GraphModel, library_model.LibraryAgent]:
    """Save *graph_model* as the graph's next version, under *save_key*, and
    point the library entry at it. *saved*, the version already saved under
    the key, is the one a send of this save made: it is pointed at, and
    activated, as it would have been, and nothing more is saved. Unless the
    workflow has moved on since: a later save added a newer version, or,
    for a save *asked_active*, another version was made active, as a
    rollback does. Then the entry and the active version stand, and the
    answer is this save's version alone."""
    organization_ids = (
        await writable_organization_ids(user_id, organization_id)
        if organization_id is not None
        else None
    )
    if organization_ids is not None:
        await graph_db.assert_graph_within(graph_model.id, user_id, organization_ids)

    existing_versions = await graph_db.get_graph_all_versions(
        graph_model.id,
        user_id,
        organization_id=organization_id,
        team_id=team_id,
    )

    newest = max((v.version for v in existing_versions), default=None)
    target_library_agent = await get_library_agent_by_graph_id(
        user_id,
        graph_model.id,
        include_archived=True,
        organization_id=organization_id,
        team_id_restriction=team_id,
        exact_scope=True,
        owner_of_version=newest,
    )
    if target_library_agent is None:
        raise NotFoundError(f"Library agent not found for graph {graph_model.id}")

    if saved is None:
        _numbered(graph_model, newest + 1 if newest is not None else 1)
        created_graph = await graph_db.create_graph(
            graph_model,
            user_id,
            organization_id=organization_id,
            team_id=team_id,
            save_key=save_key,
        )
    elif any(v.version > saved.version for v in existing_versions):
        # A resend that arrives after a later save: pointing the entry back
        # at this version, or activating it, would undo that save.
        return saved, target_library_agent
    elif (
        asked_active
        and not saved.is_active
        and any(v.is_active for v in existing_versions)
    ):
        # A resend that arrives after another version was made active, as a
        # rollback does: the save asked for its version active, as it was
        # until then, so pointing the entry back at it would undo the
        # rollback.
        return saved, target_library_agent
    else:
        created_graph = saved

    library_agent = await update_agent_version_in_library(
        user_id,
        created_graph.id,
        created_graph.version,
        organization_id=organization_id,
        team_id=team_id,
        library_agent_id=target_library_agent.id,
        organization_ids=organization_ids,
        version_tenancy=(
            (created_graph.organization_id, created_graph.team_id)
            if created_graph.organization_id
            else None
        ),
    )
    # The entry took the version's org and team with it above
    # (`version_tenancy`), so this moves nothing now; it stays only while a
    # stale save's guard lives here (`_move_entry_to_version_tenancy`).
    library_agent = await _move_entry_to_version_tenancy(library_agent, created_graph)

    if created_graph.is_active:
        # The active version other than this save's own. A resend whose first
        # send saved the version, active, and stopped before activating it
        # finds both active, and replaces the other one as that send would
        # have; after a first send that finished, there is none.
        replaced = next(
            (
                v
                for v in existing_versions
                if v.is_active and v.version != created_graph.version
            ),
            None,
        )
        await graph_db.set_graph_active_version(
            graph_id=created_graph.id,
            version=created_graph.version,
            user_id=user_id,
            organization_id=organization_id,
            team_id=team_id,
        )
        if replaced is not None:

            async def deactivate_the_replaced_version() -> None:
                await _deactivate_replaced_version(replaced, user_id)

            await after_the_check(deactivate_the_replaced_version)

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


def _numbered(graph_model: graph_db.GraphModel, version: int) -> None:
    """Give *graph_model* and its own nodes *version*; its sub-graphs keep
    their own. It stamps a version as `graph_db.make_graph_model` does when it
    builds the model, so a change to one belongs in the other."""
    graph_model.version = version
    for node in graph_model.nodes:
        node.graph_version = version


async def _deactivate_replaced_version(
    graph: graph_db.GraphModel, user_id: str
) -> None:
    """Deregister the webhooks of *graph*, a version a save has replaced: in
    a checked call, once the call's check has let go; anywhere else, at once,
    under the save's barriers (`after_the_check`). Only a legacy trigger node
    has a webhook of its own (`on_node_deactivate`): it is detached and its
    webhook pruned here. The save has been made, so a failure is logged, not
    raised, and leaves the webhook registered with its provider."""
    try:
        await on_graph_deactivate(graph, user_id=user_id)
    except Exception:
        logger.exception(
            f"Could not deactivate version {graph.version} of graph {graph.id} "
            "after a newer one was saved"
        )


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
    leaves_folder = await _leaves_folder(
        entry.folder_id, entry.organization_id, organization_id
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


async def _entry_moved_to(
    entry: prisma.models.LibraryAgent,
    *,
    organization_id: str,
    team_id: str | None,
    client: prisma.Prisma,
) -> prisma.types.LibraryAgentUpdateInput:
    """The columns that put *entry* in *organization_id* and *team_id*, out of
    a folder of its old org, as `_move_entry_to_version_tenancy` moves it."""
    moved: prisma.types.LibraryAgentUpdateInput = {
        "organizationId": organization_id,
        "Team": {"connect": {"id": team_id}} if team_id else {"disconnect": True},
    }
    if await _leaves_folder(
        entry.folderId, entry.organizationId, organization_id, client=client
    ):
        moved["Folder"] = {"disconnect": True}
    return moved


async def _leaves_folder(
    folder_id: str | None,
    from_organization_id: str | None,
    to_organization_id: str,
    client: prisma.Prisma | None = None,
) -> bool:
    """Whether an entry in *folder_id* moving from one org to another leaves
    its folder, which the new org's folder tree doesn't show."""
    if not folder_id or from_organization_id == to_organization_id:
        return False
    folder = await prisma.models.LibraryFolder.prisma(client).find_unique(
        where={"id": folder_id}
    )
    return folder is None or folder.organizationId != to_organization_id


async def fork_graph_in_library(
    graph: graph_db.Graph,
    user_id: str,
    forked_from_version: int,
    organization_id: str | None = None,
    team_id: str | None = None,
    new_graph_id: str | None = None,
) -> tuple[graph_db.GraphModel, library_model.LibraryAgent]:
    """Save *graph* as a new graph in the user's library, forked from version
    *forked_from_version* of the graph ID it carries, which belongs to
    somebody else, under *new_graph_id* when given (`create_graph_in_library`).

    Sub-graph nodes it inherited that name one of the user's own graphs are
    blanked; ones the user added are kept (see `create_graph_in_library`).
    """
    logger.info(
        f"Saving graph {graph.id} v{forked_from_version} as a fork for user {user_id}"
    )
    graph.forked_from_id = graph.id
    graph.forked_from_version = forked_from_version
    # Read in the organization the copy is saved in, where the caller sees it:
    # a teammate's workflow in one of their teams there, or one from the
    # marketplace in their library there. A read naming no org finds neither.
    source = await graph_db.get_graph(
        graph.id,
        forked_from_version,
        user_id,
        include_subgraphs=True,
        organization_id=organization_id,
    )
    # The caller sends the sub-graphs; only those of the copied version have a source.
    copied = {(sub.id, sub.version) for sub in source.sub_graphs} if source else set()
    graph_db.record_copy_sources(
        sub for sub in graph.sub_graphs if (sub.id, sub.version) in copied
    )
    graph.name = graph_db.fork_name(graph.name)
    return await create_graph_in_library(
        graph,
        user_id,
        organization_id=organization_id,
        team_id=team_id,
        new_graph_id=new_graph_id,
    )


async def _assert_target_version(
    tx: prisma.Prisma,
    user_id: str,
    graph_id: str,
    version: int,
    organization_ids: Optional[frozenset[str | None]],
    *,
    shared_place: ownership.Place | None = None,
) -> None:
    """Refuse a graph version the user may not point a library entry at. Which
    may go in depends on whose entry it is:

    - Their own: any version of theirs; and of another user's, a marketplace
      agent's, one that adding it to the library would install.
    - The one that the team or organization in *shared_place* keeps: a version
      that it owns itself, or a person's, the user's own included, that adding
      it to the library would install.

    A version in the library that was ever submitted can be read, run and
    forked, so pointing at a pending or rejected one would unlock it. Running
    the entry runs the version, billed where the entry is, so the user's own
    versions are also limited to *organization_ids* when given. A refused
    version of another user's answers as a missing one does, so neither shows
    which versions exist.
    """
    not_found = NotFoundError(f"Graph #{graph_id} v{version} not found")
    target = await prisma.models.AgentGraph.prisma(tx).find_unique(
        where={"graphVersionId": {"id": graph_id, "version": version}}
    )
    if target is None:
        raise not_found
    if ownership.is_shared(target.ownerType):
        if shared_place is not None and shared_place != (
            target.organizationId,
            target.teamId,
        ):
            raise not_found
        # A team's or organization's version: one its members may edit.
        await ownership.require_shared_role(
            user_id,
            target.organizationId,
            target.teamId,
            ownership.SharedAction.EDIT,
            tx,
        )
    elif shared_place is not None or target.userId != user_id:
        installable = await prisma.models.StoreListingVersion.prisma(tx).find_first(
            where={
                "agentGraphId": graph_id,
                "agentGraphVersion": version,
                **installable_store_version_where(),
            }
        )
        if installable is None:
            raise not_found
        if target.userId != user_id:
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
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
    organization_ids: Optional[frozenset[str | None]] = None,
) -> library_model.LibraryAgent:
    async with _entry_to_change(
        library_agent_id, user_id, organization_id, team_id_restriction
    ) as current:
        if folder_id is not None and ownership.is_shared(current.ownerType):
            raise FolderValidationError(SHARED_ENTRY_IN_FOLDER)
        if (
            is_favorite not in (None, current.isFavorite)
            or is_archived not in (None, current.isArchived)
            or is_hidden not in (None, current.isHidden)
            or auto_update_version not in (None, current.useGraphIsActiveVersion)
            or graph_version not in (None, current.agentGraphVersion)
            or _changes_settings(current, settings)
        ):
            await shared_entries.require_may_change(current, user_id)
        elif ownership.is_shared(current.ownerType):
            # Nothing to change, so nobody was asked whether they may, and
            # nothing is written: it could undo what somebody else is changing
            # right now.
            return await get_library_agent(
                id=library_agent_id,
                user_id=user_id,
                organization_id=current.organizationId,
                team_id_restriction=current.teamId,
            )
        return await _update_library_agent_locked(
            library_agent_id=library_agent_id,
            user_id=user_id,
            auto_update_version=auto_update_version,
            graph_version=graph_version,
            is_favorite=is_favorite,
            is_archived=is_archived,
            is_hidden=is_hidden,
            is_deleted=is_deleted,
            settings=settings,
            folder_id=folder_id,
            organization_id=current.organizationId,
            team_id_restriction=current.teamId,
            organization_ids=organization_ids,
            owner_where=shared_entries.entry_owner_where(current),
            is_shared=ownership.is_shared(current.ownerType),
        )


@asynccontextmanager
async def _entry_to_change(
    library_agent_id: str,
    user_id: str,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
) -> AsyncIterator[prisma.models.LibraryAgent]:
    """The entry, once *user_id* may change it: it stays where it is, with the owner
    it has, and they keep their role there until this is let go.

    Raises:
        NotFoundError: there is none, or it is a teammate's own.
        NotAuthorizedError: it is a team's or an organization's, and their role there
            refuses the change.
    """
    candidate = await prisma.models.LibraryAgent.prisma().find_unique(
        where={"id": library_agent_id}
    )
    if (
        candidate is None
        or candidate.isDeleted
        or (organization_id is not None and candidate.organizationId != organization_id)
        or (team_id_restriction is not None and candidate.teamId != team_id_restriction)
        or not await shared_entries.may_use_entry(
            candidate, user_id, ownership.SharedAction.EDIT
        )
    ):
        raise NotFoundError(f"Library agent #{library_agent_id} not found")

    async with live_resource_access_barrier(
        user_id,
        candidate.organizationId,
        candidate.teamId,
        "create",
    ) as allowed:
        if not allowed:
            raise NotAuthorizedError("Resource scope is inactive")
        async with agent_graph_attachment_barrier(candidate.agentGraphId):
            current = await prisma.models.LibraryAgent.prisma().find_unique(
                where={"id": library_agent_id}
            )
            if (
                current is None
                or (current.userId, current.ownerType)
                != (candidate.userId, candidate.ownerType)
                or current.isDeleted
                or current.organizationId != candidate.organizationId
                or current.teamId != candidate.teamId
                or current.agentGraphId != candidate.agentGraphId
            ):
                raise NotFoundError(f"Library agent #{library_agent_id} not found")
            yield current


async def save_graph_settings(
    library_agent_id: str, user_id: str, settings: GraphSettings
) -> GraphSettings:
    """Save what *settings* sets for the workflow of this entry, the nearest one: in
    every entry its owner has for the workflow there, or in none. A run reads the one
    for its own version (`graph.get_graph_settings`), so a setting saved in one alone
    wouldn't hold for the others.

    Returns:
        The settings the entry has now.

    Raises:
        NotFoundError: there is no such entry, or it is a teammate's own.
        NotAuthorizedError: it is a team's or an organization's, and the user's role
            there refuses the change, or one of the team's experts has an entry it
            would change and they don't manage the team's experts.
    """
    async with _entry_to_change(library_agent_id, user_id) as entry:
        alikes: prisma.types.LibraryAgentWhereInput = {
            **shared_entries.entry_owner_where(entry),
            "agentGraphId": entry.agentGraphId,
            "organizationId": entry.organizationId,
            "teamId": entry.teamId,
            "isDeleted": False,
        }
        async with transaction() as tx:
            saved: dict[str, GraphSettings] = {}
            for alike in await graph_db.lock_library_entries(tx, alikes):
                saved[alike.id] = library_model.parse_settings(alike.settings)
                if not _changes_settings(alike, settings):
                    continue
                await shared_entries.require_may_change(alike, user_id, tx)
                stored = SafeJson(_with_sent(alike, settings).model_dump())
                await prisma.models.LibraryAgent.prisma(tx).update(
                    where={"id": alike.id}, data={"settings": stored}
                )
                saved[alike.id] = library_model.parse_settings(stored.data)
            if library_agent_id not in saved:
                raise NotFoundError(f"Workflow #{library_agent_id} not found")
    return saved[library_agent_id]


def _changes_settings(
    entry: prisma.models.LibraryAgent, settings: GraphSettings | None
) -> bool:
    kept = library_model.parse_settings(entry.settings)
    return settings is not None and _with_sent(entry, settings) != kept


async def _settings_to_write(
    tx: prisma.Prisma, library_agent_id: str, settings: GraphSettings
) -> prisma.Json:
    """One entry's settings with what *settings* sets, as they are once nobody else
    is changing the entry."""
    entries = await graph_db.lock_library_entries(tx, {"id": library_agent_id})
    if not entries:
        raise NotFoundError(f"Workflow #{library_agent_id} not found")
    return SafeJson(_with_sent(entries[0], settings).model_dump())


def _with_sent(
    entry: prisma.models.LibraryAgent, settings: GraphSettings
) -> GraphSettings:
    """What *settings* doesn't set stays as the entry has it."""
    kept = library_model.parse_settings(entry.settings)
    return kept.model_copy(update=settings.model_dump(exclude_unset=True))


async def _update_library_agent_locked(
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
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
    organization_ids: Optional[frozenset[str | None]] = None,
    owner_where: prisma.types.LibraryAgentWhereInput | None = None,
    is_shared: bool = False,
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
        owner_where: The owner the entry had when the change was allowed.
        is_shared: That owner is a team or an organization.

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
    if folder_id is not None:
        # Authorization: FK only checks existence, not ownership.
        # Verify the folder belongs to this user to prevent cross-user nesting.
        folder = await get_folder(
            folder_id,
            user_id,
            organization_id,
            team_id_restriction,
        )
        agent = await get_library_agent(
            library_agent_id,
            user_id,
            organization_id,
            team_id_restriction,
        )
        if (folder.organization_id, folder.team_id) != (
            agent.organization_id,
            agent.team_id,
        ):
            raise FolderValidationError(
                "Agent and folder must have the same organization and team"
            )
        update_fields["folderId"] = folder_id

    # If graph_version is provided, update to that specific version
    if graph_version is not None:
        # Get the current agent to find its graph_id
        agent = await get_library_agent(
            id=library_agent_id,
            user_id=user_id,
            organization_id=organization_id,
            team_id_restriction=team_id_restriction,
        )
        if graph_version != agent.graph_version:
            # Update to the specified version using existing function
            return await update_agent_version_in_library(
                user_id=user_id,
                agent_graph_id=agent.graph_id,
                agent_graph_version=graph_version,
                organization_id=agent.organization_id,
                team_id=agent.team_id,
                library_agent_id=library_agent_id,
                extra_fields=update_fields or None,
                settings=settings,
                organization_ids=organization_ids,
                shared_entry=owner_where if is_shared else None,
            )
        # No move, so nothing to ask about the version: the marketplace may have
        # withdrawn it since.
        if not update_fields and settings is None:
            return agent

    # Otherwise, just update the simple fields
    if not update_fields and settings is None:
        raise ValueError("No values were passed to update")

    where: prisma.types.LibraryAgentWhereInput = {
        "id": library_agent_id,
        **(owner_where or {"userId": user_id}),
    }
    if organization_id is None:
        # Every entry carries an organization: a caller naming none reaches
        # the personal one's.
        organization_id, team_id_restriction = await tenancy_for_new_row(user_id, None)
    where["organizationId"] = organization_id
    where["teamId"] = team_id_restriction
    if settings is None:
        n_updated = await prisma.models.LibraryAgent.prisma().update_many(
            where=where,
            data=update_fields,
        )
    else:
        async with transaction() as tx:
            update_fields["settings"] = await _settings_to_write(
                tx, library_agent_id, settings
            )
            n_updated = await prisma.models.LibraryAgent.prisma(tx).update_many(
                where=where,
                data=update_fields,
            )
    if n_updated < 1:
        raise NotFoundError(f"Library agent {library_agent_id} not found")

    return await get_library_agent(
        id=library_agent_id,
        user_id=user_id,
        organization_id=organization_id,
        team_id_restriction=team_id_restriction,
    )


async def _move_expert_workflows(
    tx: prisma.Prisma,
    conflicts: list[prisma.models.LibraryAgent],
    library_agent_id: str,
) -> None:
    """Keep the workflow on every expert that has it through a library entry
    that is giving way to *library_agent_id*.

    An expert left with the workflow twice loses the spare row, unless that row
    carries a schedule: its owner set that up, and removing the row from the
    expert is what stops it. A workflow deleted from the library stays gone.
    """
    rows = prisma.models.ExpertWorkflow.prisma(tx)
    await rows.delete_many(
        where={"libraryAgentId": {"in": [c.id for c in conflicts if c.isDeleted]}}
    )
    moving = await rows.find_many(
        where={"libraryAgentId": {"in": [c.id for c in conflicts]}}
    )
    if not moving:
        return
    await rows.update_many(
        where={"id": {"in": [row.id for row in moving]}},
        data={"libraryAgentId": library_agent_id},
    )
    by_expert: dict[str, list[prisma.models.ExpertWorkflow]] = {}
    for row in await rows.find_many(
        where={
            "libraryAgentId": library_agent_id,
            "expertId": {"in": [row.expertId for row in moving]},
        },
        order=[{"createdAt": "asc"}, {"id": "asc"}],
    ):
        by_expert.setdefault(row.expertId, []).append(row)
    spare_ids: list[str] = []
    for installed in by_expert.values():
        kept = [row for row in installed if row.scheduleId or row.scheduleCron]
        if not kept:
            # The oldest, a marketplace install (which knows its listing) first.
            kept = [min(installed, key=lambda row: row.storeListingVersionId is None)]
        spare_ids += [row.id for row in installed if row not in kept]
    if spare_ids:
        await rows.delete_many(where={"id": {"in": spare_ids}})


async def delete_library_agent(
    library_agent_id: str,
    user_id: str,
    soft_delete: bool = True,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
) -> None:
    library_agent = await prisma.models.LibraryAgent.prisma().find_unique(
        where={"id": library_agent_id}
    )
    # Removing a team's or organization's entry removes their workflow from
    # everyone's library there: it takes the role that deletes it.
    if (
        library_agent is None
        or (
            organization_id is not None
            and library_agent.organizationId != organization_id
        )
        or (
            team_id_restriction is not None
            and library_agent.teamId != team_id_restriction
        )
        or not await shared_entries.may_use_entry(
            library_agent, user_id, ownership.SharedAction.DELETE
        )
    ):
        raise NotFoundError(f"Library agent #{library_agent_id} not found")

    resource_org_id = library_agent.organizationId
    resource_team_id = library_agent.teamId
    async with live_resource_access_barrier(
        user_id, resource_org_id, resource_team_id, "delete"
    ) as allowed:
        if not allowed:
            raise NotAuthorizedError("Resource scope is inactive")
        async with agent_graph_attachment_barrier(library_agent.agentGraphId):
            await _delete_library_agent_locked(
                library_agent_id,
                user_id,
                soft_delete,
                resource_org_id,
                resource_team_id,
            )


async def _delete_library_agent_locked(
    library_agent_id: str,
    user_id: str,
    soft_delete: bool = True,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
) -> None:
    # First get the agent to find the graph_id for cleanup
    library_agent = await prisma.models.LibraryAgent.prisma().find_unique(
        where={"id": library_agent_id}, include={"AgentGraph": True}
    )

    if (
        not library_agent
        or (
            organization_id is not None
            and library_agent.organizationId != organization_id
        )
        or (
            team_id_restriction is not None
            and library_agent.teamId != team_id_restriction
        )
        or not await shared_entries.may_use_entry(
            library_agent, user_id, ownership.SharedAction.DELETE
        )
    ):
        raise NotFoundError(f"Library agent #{library_agent_id} not found")
    owner_where = shared_entries.entry_owner_where(library_agent)

    graph_id = library_agent.agentGraphId

    # Clean up everything that drives this agent BEFORE deleting it, so
    # nothing keeps firing against a half-deleted agent (schedules, webhooks,
    # and the trigger agents that exist solely to run it).
    resource_org_id = library_agent.organizationId
    resource_team_id = library_agent.teamId
    await _cleanup_schedules_for_graph(
        graph_id=graph_id,
        user_id=user_id,
        organization_id=resource_org_id,
        team_id=resource_team_id,
    )
    await _cleanup_webhooks_for_graph(
        graph_id=graph_id,
        user_id=user_id,
        organization_id=resource_org_id,
        team_id=resource_team_id,
    )
    # A trigger agent is a hidden agent whose graph runs this (action) agent
    # via an AgentExecutorBlock; once the action agent is gone it has no
    # purpose and is never shown on its own, so it must be cleaned up too.
    # Skip when deleting a hidden agent — triggers don't have triggers, which
    # also bounds the recursion at one level.
    if not library_agent.isHidden:
        await _cleanup_trigger_agents_for_graph(
            action_graph_id=graph_id,
            user_id=user_id,
            soft_delete=soft_delete,
            organization_id=resource_org_id,
            team_id=resource_team_id,
        )

    # Delete the library agent after cleanup
    if soft_delete:
        where: prisma.types.LibraryAgentWhereInput = {
            "id": library_agent_id,
            **owner_where,
        }
        if organization_id is not None:
            where["organizationId"] = organization_id
        if team_id_restriction is not None:
            where["teamId"] = team_id_restriction
        deleted_count = await prisma.models.LibraryAgent.prisma().update_many(
            where=where,
            data={"isDeleted": True},
        )
    else:
        where = {"id": library_agent_id, **owner_where}
        if organization_id is not None:
            where["organizationId"] = organization_id
        if team_id_restriction is not None:
            where["teamId"] = team_id_restriction
        async with transaction() as tx:
            # An expert's workflow would only lose its link (ON DELETE SET NULL).
            await prisma.models.ExpertWorkflow.prisma(tx).delete_many(
                where={"LibraryAgent": {"is": where}}
            )
            deleted_count = await prisma.models.LibraryAgent.prisma(tx).delete_many(
                where=where
            )

    if deleted_count < 1:
        raise NotFoundError(f"Library agent #{library_agent_id} not found")


async def _cleanup_trigger_agents_for_graph(
    action_graph_id: str,
    user_id: str,
    soft_delete: bool,
    organization_id: str | None,
    team_id: str | None,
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
        where=_trigger_agent_where(
            user_id,
            action_graph_id,
            organization_id,
            team_id,
            enforce_scope=True,
        ),
    )

    for trigger in triggers:
        if await _trigger_targets_other_graph(
            trigger_graph_id=trigger.agentGraphId,
            trigger_graph_version=trigger.agentGraphVersion,
            action_graph_id=action_graph_id,
            user_id=user_id,
            organization_id=organization_id,
            team_id=team_id,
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
                organization_id=organization_id,
                team_id_restriction=team_id,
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
    organization_id: str | None,
    team_id: str | None,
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
            "AgentGraph": {
                "is": {
                    "userId": user_id,
                    "organizationId": organization_id,
                    "teamId": team_id,
                }
            },
        },
    )
    targets = (dict(node.constantInput).get("graph_id") for node in executor_nodes)
    return any(target and target != action_graph_id for target in targets)


async def _cleanup_schedules_for_graph(
    graph_id: str,
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
) -> None:
    """
    Clean up all schedules for a specific graph and user.

    Args:
        graph_id: The ID of the graph
        user_id: The ID of the user
    """
    scheduler_client = get_scheduler_client()
    schedules = await scheduler_client.get_graph_execution_schedules(
        graph_id=graph_id,
        user_id=user_id,
        organization_id=organization_id,
        team_ids=[team_id] if team_id is not None else [],
    )

    for schedule in (
        schedule
        for schedule in schedules
        if (schedule.organization_id or None, schedule.team_id)
        == (organization_id, team_id)
    ):
        try:
            await scheduler_client.delete_schedule(
                schedule_id=schedule.id,
                user_id=user_id,
                organization_id=organization_id,
                team_ids=[team_id] if team_id is not None else [],
            )
            logger.info(f"Deleted schedule {schedule.id} for graph {graph_id}")
        except Exception:
            logger.exception(
                f"Failed to delete schedule {schedule.id} for graph {graph_id}"
            )


async def _cleanup_webhooks_for_graph(
    graph_id: str,
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
) -> None:
    """
    Clean up webhook connections for a specific graph and user.
    Unlinks webhooks from this graph and deletes them if no other triggers remain.

    Args:
        graph_id: The ID of the graph
        user_id: The ID of the user
    """
    # Find all webhooks that trigger nodes in this graph
    webhooks = await integrations_db.find_webhooks_by_graph_id(
        graph_id=graph_id,
        user_id=user_id,
        organization_id=organization_id,
        team_id=team_id,
        enforce_scope=True,
    )

    for webhook in webhooks:
        try:
            # Unlink webhook from this graph's nodes and presets
            await integrations_db.unlink_webhook_from_graph(
                webhook_id=webhook.id,
                graph_id=graph_id,
                user_id=user_id,
                organization_id=organization_id,
                team_id=team_id,
                enforce_scope=True,
            )
            logger.info(
                f"Unlinked webhook {mask_credential(webhook.id)} from graph {graph_id}"
            )
        except Exception:
            logger.exception(
                f"Failed to unlink webhook {mask_credential(webhook.id)} from graph {graph_id}"
            )


async def others_drive_graph(
    graph_id: str,
    user_id: str,
    *,
    organization_id: str,
    team_id: str | None,
) -> bool:
    """Whether anyone but *user_id* has a live preset or a schedule on the
    graph in this organization and team. Deleting a graph its team or
    organization owns waits for them: their presets and schedules are still
    theirs to stop."""
    preset = await prisma.models.AgentPreset.prisma().find_first(
        where={
            "agentGraphId": graph_id,
            "organizationId": organization_id,
            "teamId": team_id,
            "isDeleted": False,
            "userId": {"not": user_id},
        }
    )
    if preset is not None:
        return True
    schedules = await get_scheduler_client().get_graph_execution_schedules(
        graph_id=graph_id,
        organization_id=organization_id,
        team_ids=[team_id] if team_id is not None else [],
        include_paused=True,
    )
    return any(schedule.user_id != user_id for schedule in schedules)


async def cleanup_graph_for_permanent_delete(
    graph_id: str,
    user_id: str,
    *,
    organization_id: str | None,
    team_id: str | None,
) -> None:
    """Stop everything that drives the user's graph before it is permanently
    deleted: the same schedule, webhook and trigger-agent cleanup that
    `delete_library_agent` does for a library entry, in the graph's own
    organization and team. The library entries and presets themselves are
    removed with the graph by `graph_db.delete_graph_permanently`."""
    await _cleanup_schedules_for_graph(
        graph_id=graph_id,
        user_id=user_id,
        organization_id=organization_id,
        team_id=team_id,
    )
    await _cleanup_webhooks_for_graph(
        graph_id=graph_id,
        user_id=user_id,
        organization_id=organization_id,
        team_id=team_id,
    )
    await _cleanup_trigger_agents_for_graph(
        action_graph_id=graph_id,
        user_id=user_id,
        soft_delete=False,
        organization_id=organization_id,
        team_id=team_id,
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
    organization_id: str | None = None,
    team_id: str | None = None,
    *,
    track_listing_added: bool = True,
) -> library_model.LibraryAgent:
    """Adds a marketplace agent to the user's library.

    ``track_listing_added`` sends ``listing_added_to_library`` on a first-time
    add. Pass ``False`` when the system installs the agent on the user's
    behalf (an expert's preloads or workflows), which is not the user adding
    a listing.

    With ``organization_id`` the entry is added to (or restored in) exactly
    that organization and ``team_id``; without it, the user's default team.
    An entry the user has in another organization or team is a separate
    installation and is left alone.

    See also: `add_store_agent_to_library_as_admin()` which uses
    `get_graph_as_admin` to bypass marketplace status checks for admin review.
    """
    logger.debug(
        "Adding agent from store listing version #%s to library for user #%s",
        store_listing_version_id,
        user_id,
    )
    store_listing_version = await resolve_store_version_for_library(
        store_listing_version_id, admin=False
    )
    existing = await restore_existing_library_agent(
        store_listing_version,
        user_id,
        organization_id=organization_id,
        team_id=team_id,
    )
    if existing is not None:
        return existing
    graph_model = await resolve_graph_model_for_library(
        store_listing_version, user_id, admin=False
    )
    library_agent = await add_graph_to_library(
        graph_model,
        user_id,
        store_listing_version,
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
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
    reach: prisma.types.LibraryFolderWhereInput | None = None,
) -> list[library_model.LibraryFolder]:
    """
    Lists folders for a user, optionally filtered by parent.

    Args:
        user_id: The ID of the user.
        parent_id: If provided, only returns folders with this parent.
                   If None, returns root-level folders.
        include_relations: Whether to include agent and subfolder relations for counts.
        reach: Only the folders this filter matches too (`_fetch_user_folders`).

    Returns:
        A list of LibraryFolder objects.
    """
    logger.debug(f"Listing folders for user #{user_id}, parent_id={parent_id}")

    folders = await _fetch_user_folders(
        user_id,
        extra_where={"parentId": parent_id},
        include_relations=include_relations,
        organization_id=organization_id,
        team_id_restriction=team_id_restriction,
        reach=reach,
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
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
    reach: prisma.types.LibraryFolderWhereInput | None = None,
) -> list[library_model.LibraryFolderTree]:
    """
    Gets the full folder tree for a user.

    Args:
        user_id: The ID of the user.
        reach: Only the folders this filter matches too (`_fetch_user_folders`).

    Returns:
        A list of LibraryFolderTree objects (root folders with nested children).
    """
    logger.debug(f"Getting folder tree for user #{user_id}")

    # Fetch all folders for the user
    all_folders = await _fetch_user_folders(
        user_id,
        organization_id=organization_id,
        team_id_restriction=team_id_restriction,
        reach=reach,
    )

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
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
    reach: prisma.types.LibraryFolderWhereInput | None = None,
) -> list[prisma.models.LibraryFolder]:
    """
    Shared helper to fetch folders for a user with consistent query params.

    Args:
        user_id: The ID of the user.
        extra_where: Additional where-clause filters to merge in.
        include_relations: Whether to include LibraryAgents and Children relations
            (used to derive counts via len(); Prisma Python has no _count include).
        organization_id, team_id_restriction: With ``organization_id``, only
            the folders in exactly this organization and team (``None`` being
            the organization's home).
        reach: Only the folders this filter matches too, such as the
            organization an External API credential reaches. It is the
            query's ``AND``, so it narrows the read and replaces none of the
            other keys.

    Returns:
        A list of raw Prisma LibraryFolder records.
    """
    where_clause: prisma.types.LibraryFolderWhereInput = {
        "userId": user_id,
        "isDeleted": False,
    }
    if organization_id is not None:
        where_clause["organizationId"] = organization_id
        where_clause["teamId"] = team_id_restriction
    if extra_where:
        where_clause.update(extra_where)
    if reach is not None:
        where_clause["AND"] = [reach]

    return await prisma.models.LibraryFolder.prisma().find_many(
        where=where_clause,
        order={"createdAt": "asc"},
        include=LIBRARY_FOLDER_INCLUDE if include_relations else None,
    )


async def get_folder(
    folder_id: str,
    user_id: str,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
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
    where: prisma.types.LibraryFolderWhereInput = {
        "id": folder_id,
        "userId": user_id,
        "isDeleted": False,
    }
    if organization_id is None:
        # Every folder carries an organization: a caller naming none reaches
        # the personal one's, where folders from before organizations are.
        organization_id, team_id_restriction = await tenancy_for_new_row(user_id, None)
    where["organizationId"] = organization_id
    where["teamId"] = team_id_restriction
    folder = await prisma.models.LibraryFolder.prisma().find_first(
        where=where,
        include=LIBRARY_FOLDER_INCLUDE,
    )

    if not folder:
        raise NotFoundError(f"Folder #{folder_id} not found")

    return library_model.LibraryFolder.from_db(
        folder,
        agent_count=len(folder.LibraryAgents) if folder.LibraryAgents else 0,
        subfolder_count=len(folder.Children) if folder.Children else 0,
    )


async def get_folder_scope(
    folder_id: str, user_id: str
) -> tuple[str | None, str | None] | None:
    """Where *user_id*'s live folder *folder_id* is, its organization and
    team, for a caller to judge before it reads the folder in that scope
    (`get_folder`); None for no such folder of theirs."""
    folder = await prisma.models.LibraryFolder.prisma().find_first(
        where={"id": folder_id, "userId": user_id, "isDeleted": False}
    )
    return (folder.organizationId, folder.teamId) if folder else None


async def create_folder(
    user_id: str,
    name: str,
    parent_id: Optional[str] = None,
    icon: Optional[str] = None,
    color: Optional[str] = None,
    organization_id: str | None = None,
    team_id: str | None = None,
    folder_id: str | None = None,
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
            them the parent's org and team, where the user must still be an
            active member, or with no parent the user's personal org and its
            default team (`tenancy_for_new_row`). With them, a parent must be
            in exactly that org and team.
        folder_id: The new folder's id, minted by the caller once per folder:
            a resend of this call, made when its answer was lost, finds the
            folder its first send made and answers with it (`created_once`),
            where its name would read as already taken.

    Returns:
        The created LibraryFolder.

    Raises:
        FolderAlreadyExistsError: If a folder with this name already exists.
        FolderValidationError: If the folder would be nested too deep, or the
            user already has MAX_FOLDERS_PER_USER folders.
        NotFoundError: If the parent folder doesn't exist, or is in another
            org or team than the one given.
        NotAuthorizedError: If no org is given and the user isn't an active
            member of the parent's org or team.
    """
    # Refused before any query, the tenancy's included.
    _check_folder_write(
        library_model.FolderCreateRequest,
        name=name,
        icon=icon,
        color=color,
        parent_id=parent_id,
    )
    if organization_id is None and parent_id:
        # A caller naming no org nests where the parent is, so the folder
        # shows under it in that org's folder tree.
        organization_id, team_id = await _parent_tenancy(user_id, parent_id)
    organization_id, team_id = await tenancy_for_new_row(
        user_id, organization_id, team_id
    )

    async def made() -> library_model.LibraryFolder | None:
        # The scope as the database stores it: a personal organization named
        # without a team is its default team.
        stored_org, stored_team = await canonical_personal_scope(
            organization_id, team_id
        )
        folder = await prisma.models.LibraryFolder.prisma().find_first(
            where={
                "id": folder_id,
                "userId": user_id,
                "name": name,
                "isDeleted": False,
                "organizationId": stored_org,
                "teamId": stored_team,
            }
        )
        return library_model.LibraryFolder.from_db(folder) if folder else None

    async def make() -> library_model.LibraryFolder:
        return await _create_folder(
            user_id, name, parent_id, icon, color, organization_id, team_id, folder_id
        )

    try:
        return await created_once(folder_id, made, make)
    except prisma.errors.UniqueViolationError:
        raise FolderAlreadyExistsError(
            "A folder with this name already exists in this location"
        )


async def _create_folder(
    user_id: str,
    name: str,
    parent_id: Optional[str],
    icon: Optional[str],
    color: Optional[str],
    organization_id: str,
    team_id: str | None,
    folder_id: str | None,
) -> library_model.LibraryFolder:
    logger.debug(f"Creating folder '{name}' for user #{user_id}")

    # Authorization: FK only checks existence, not ownership.
    # Verify the parent belongs to this user to prevent cross-user nesting.
    if parent_id:
        parent = await get_folder(
            parent_id,
            user_id,
            organization_id,
            team_id,
        )
        if (parent.organization_id, parent.team_id) != (organization_id, team_id):
            raise FolderValidationError(
                "Parent folder must have the same organization and team"
            )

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

    # Build data dict conditionally - don't include Parent key if no parent_id
    create_data: dict = {
        "name": name,
        "User": {"connect": {"id": user_id}},
        "organizationId": organization_id,
    }
    if folder_id is not None:
        create_data["id"] = folder_id
    if icon is not None:
        create_data["icon"] = icon
    if color is not None:
        create_data["color"] = color
    if parent_id:
        create_data["Parent"] = {"connect": {"id": parent_id}}
    if team_id is not None:
        create_data["Team"] = {"connect": {"id": team_id}}

    # A unique violation, a name already taken here, is answered by the caller.
    folder = await prisma.models.LibraryFolder.prisma().create(data=create_data)
    return library_model.LibraryFolder.from_db(folder)


async def _assert_can_act_in(
    user_id: str, organization_id: str, team_id: str | None
) -> None:
    """Refuse unless the user is an active member of *organization_id*, and of
    team *team_id* in it when one is given: the check a request naming them
    gets. Every member's role there covers the library."""
    if not await is_active_member(user_id, organization_id, team_id):
        where = "team" if team_id else "organization"
        raise NotAuthorizedError(
            f"You're no longer a member of the {where} this folder is in"
        )


async def _parent_tenancy(
    user_id: str, parent_id: str
) -> tuple[str | None, str | None]:
    """The org and team of *user_id*'s folder *parent_id*, which a folder
    made in it by a caller naming no org joins, once the user is checked to
    still work there (`_assert_can_act_in`)."""
    scope = await get_folder_scope(parent_id, user_id)
    if scope is None:
        raise NotFoundError(f"Folder #{parent_id} not found")
    organization_id, team_id = scope
    if organization_id:
        await _assert_can_act_in(user_id, organization_id, team_id)
    return organization_id, team_id


async def create_folder_with_unique_name(
    user_id: str,
    base_name: str,
    parent_id: Optional[str] = None,
    icon: Optional[str] = None,
    color: Optional[str] = None,
    organization_id: str | None = None,
    team_id: str | None = None,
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
        organization_id, team_id: Tenancy to create the folder in; see
            ``create_folder``.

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
                organization_id=organization_id,
                team_id=team_id,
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
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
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
    await get_folder(folder_id, user_id, organization_id, team_id_restriction)

    update_data: prisma.types.LibraryFolderUpdateInput = {}
    if name is not None:
        update_data["name"] = name
    if icon is not None:
        update_data["icon"] = icon
    if color is not None:
        update_data["color"] = color

    if not update_data:
        return await get_folder(
            folder_id, user_id, organization_id, team_id_restriction
        )

    try:
        updated = await prisma.models.LibraryFolder.prisma().update_many(
            where={
                "id": folder_id,
                "userId": user_id,
                "organizationId": organization_id,
                "teamId": team_id_restriction,
                "isDeleted": False,
            },
            data=update_data,
        )
    except prisma.errors.UniqueViolationError:
        raise FolderAlreadyExistsError(
            "A folder with this name already exists in this location"
        )

    if updated != 1:
        raise NotFoundError(f"Folder #{folder_id} not found")
    return await get_folder(
        folder_id,
        user_id,
        organization_id,
        team_id_restriction,
    )


async def move_folder(
    folder_id: str,
    user_id: str,
    target_parent_id: Optional[str],
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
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
    folder_to_move = await get_folder(
        folder_id, user_id, organization_id, team_id_restriction
    )

    # Authorization: FK only checks existence, not ownership.
    # Verify the target parent belongs to this user to prevent cross-user nesting.
    if target_parent_id:
        target = await get_folder(
            target_parent_id,
            user_id,
            organization_id,
            team_id_restriction,
        )
        if (target.organization_id, target.team_id) != (
            folder_to_move.organization_id,
            folder_to_move.team_id,
        ):
            raise FolderValidationError(
                "Folders must have the same organization and team"
            )

    # Validate no circular reference
    if target_parent_id:
        if await _is_descendant_of(
            target_parent_id,
            folder_id,
            user_id,
            organization_id,
            team_id_restriction,
        ):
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
        updated = await prisma.models.LibraryFolder.prisma().update_many(
            where={
                "id": folder_id,
                "userId": user_id,
                "organizationId": organization_id,
                "teamId": team_id_restriction,
                "isDeleted": False,
            },
            data={
                "parentId": target_parent_id,
            },
        )
    except prisma.errors.UniqueViolationError:
        raise FolderAlreadyExistsError(
            "A folder with this name already exists in this location"
        )

    if updated != 1:
        raise NotFoundError(f"Folder #{folder_id} not found")
    return await get_folder(
        folder_id,
        user_id,
        organization_id,
        team_id_restriction,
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
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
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
    where: prisma.types.LibraryFolderWhereInput = {
        "userId": user_id,
        "isDeleted": False,
    }
    if organization_id is not None:
        where["organizationId"] = organization_id
    if team_id_restriction is not None:
        where["teamId"] = team_id_restriction
    all_folders = await prisma.models.LibraryFolder.prisma().find_many(where=where)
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
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
) -> None:
    """
    Deletes a folder and all its contents (cascade).

    Args:
        folder_id: The ID of the folder to delete.
        user_id: The ID of the user.
        soft_delete: If True, soft-deletes; otherwise hard-deletes.

    A resend of this call (`answering_a_resend`), made by its client when the
    answer was lost, finds the folder already deleted, by its first send, and
    answers as that send did: deleted.

    Raises:
        NotFoundError: If the folder doesn't exist.
        DatabaseError: If there's a database error.
    """
    logger.debug(f"Deleting folder #{folder_id} for user #{user_id}")
    if organization_id is None:
        # Every folder carries an organization: a caller naming none reaches
        # the personal one's.
        organization_id, team_id_restriction = await tenancy_for_new_row(user_id, None)

    # Authorization: verify folder exists and belongs to user.
    try:
        await get_folder(folder_id, user_id, organization_id, team_id_restriction)
    except NotFoundError:
        if answering_a_resend():
            return
        raise

    # Collect all folder IDs (target + descendants) — single query, in-memory walk
    descendant_ids = await _get_descendant_folder_ids(
        folder_id, user_id, organization_id, team_id_restriction
    )
    all_folder_ids = [folder_id] + descendant_ids

    inside: prisma.types.LibraryAgentWhereInput = {
        "folderId": {"in": all_folder_ids},
        "userId": user_id,
        "organizationId": organization_id,
        "teamId": team_id_restriction,
    }
    async with transaction() as tx:
        await graph_db.lock_library_entries(tx, inside)
        if soft_delete:
            # Move agents to root so they aren't lost when the folder is deleted
            await prisma.models.LibraryAgent.prisma(tx).update_many(
                where=inside,
                data={"folderId": None},
            )

            # Soft-delete all folders
            await prisma.models.LibraryFolder.prisma(tx).update_many(
                where={
                    "id": {"in": all_folder_ids},
                    "userId": user_id,
                    "organizationId": organization_id,
                    "teamId": team_id_restriction,
                },
                data={"isDeleted": True},
            )
        else:
            # Move agents to root (or could hard-delete them)
            await prisma.models.LibraryAgent.prisma(tx).update_many(
                where=inside,
                data={"folderId": None},
            )

            # Hard-delete folders (children first due to FK constraints)
            for fid in reversed(all_folder_ids):
                await prisma.models.LibraryFolder.prisma(tx).delete_many(
                    where={
                        "id": fid,
                        "userId": user_id,
                        "organizationId": organization_id,
                        "teamId": team_id_restriction,
                    }
                )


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
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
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
    where: prisma.types.LibraryFolderWhereInput = {
        "userId": user_id,
        "isDeleted": False,
    }
    where["organizationId"] = organization_id
    where["teamId"] = team_id_restriction
    all_folders = await prisma.models.LibraryFolder.prisma().find_many(where=where)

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
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
) -> list[library_model.LibraryAgent]:
    """
    Moves multiple library agents to a folder.

    Args:
        agent_ids: The IDs of the library agents. Graph IDs are also accepted
            and move every library entry of that graph.
        folder_id: The target folder ID (None for root).
        user_id: The ID of the user.
        organization_id: If set, only entries of this organization are found.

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
    target_folder = (
        await get_folder(folder_id, user_id, organization_id, team_id_restriction)
        if folder_id
        else None
    )

    if not agent_ids:
        return []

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
    # A graph ID can name the graph's entries in several organizations.
    if organization_id is not None:
        where["organizationId"] = organization_id
        where["teamId"] = team_id_restriction
    matches = await prisma.models.LibraryAgent.prisma().find_many(where=where)
    found = {a.id for a in matches} | {a.agentGraphId for a in matches}
    missing = [i for i in dict.fromkeys(agent_ids) if i not in found]
    if missing:
        raise NotFoundError(
            f"Workflows not found in your library: {', '.join(missing)}"
        )

    if target_folder and any(
        (agent.organizationId, agent.teamId)
        != (target_folder.organization_id, target_folder.team_id)
        for agent in matches
    ):
        raise FolderValidationError(
            "Workflows and folder must have the same organization and team"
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
    if organization_id is not None:
        scope["organizationId"] = organization_id
        scope["teamId"] = team_id_restriction
    async with transaction() as tx:
        await graph_db.lock_library_entries(tx, scope)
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

    schedule_info = await _fetch_schedule_info(user_id, exact_scope=True)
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
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
) -> list[dict[str, str | None]]:
    """Get a lightweight list of root-level agents (folderId IS NULL)."""
    all_agents: list[library_model.LibraryAgent] = []
    for page in itertools.count(1):
        resp = await list_library_agents(
            user_id=user_id,
            include_root_only=True,
            page=page,
            organization_id=organization_id,
            team_id_restriction=team_id_restriction,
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
    user_id: str,
    folder_ids: list[str],
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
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
            team_id_restriction=team_id_restriction,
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
    organization_id: str | None = None,
    team_id: str | None = None,
    enforce_team_scope: bool = False,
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
    if organization_id is not None:
        query_filter["organizationId"] = organization_id
        if enforce_team_scope:
            query_filter["teamId"] = team_id
    if graph_id:
        query_filter["agentGraphId"] = graph_id
    if filter_by_expert:
        query_filter["expertId"] = expert_id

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
    user_id: str,
    preset_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
    enforce_team_scope: bool = False,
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
    where: prisma.types.AgentPresetWhereInput = {
        "id": preset_id,
        "userId": user_id,
    }
    if organization_id is not None:
        where["organizationId"] = organization_id
        if enforce_team_scope:
            where["teamId"] = team_id
    preset = await prisma.models.AgentPreset.prisma().find_first(
        where=where,
        include=AGENT_PRESET_INCLUDE,
    )
    if not preset or preset.isDeleted:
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
    organization_id: str | None = None,
    team_id: str | None = None,
    enforce_scope: bool = False,
    preset_id: str | None = None,
) -> library_model.LibraryAgentPreset:
    """Create a preset (`_create_preset_locked`).

    *preset_id*, minted by the caller once per preset, is the new preset's
    id: a resend of this call, made when its answer was lost, finds the
    preset its first send made and answers with it (`created_once`), looked
    up inside the access barrier, as for a first send, and before the count
    of presets, which the first one now adds to."""

    async def made() -> library_model.LibraryAgentPreset | None:
        return await preset_made(user_id, preset_id, preset.graph_id)

    async def make() -> library_model.LibraryAgentPreset:
        async with agent_graph_attachment_barrier(preset.graph_id):
            return await _create_preset_locked(
                user_id,
                preset,
                webhook_id=webhook_id,
                expert_id=expert_id,
                organization_id=organization_id,
                team_id=team_id,
                enforce_scope=enforce_scope,
                preset_id=preset_id,
            )

    async with live_resource_access_barrier(
        user_id, organization_id, team_id, "create"
    ) as allowed:
        if not allowed:
            raise NotAuthorizedError("Resource scope is inactive")
        return await created_once(preset_id, made, make)


async def preset_made(
    user_id: str, preset_id: str | None, graph_id: str
) -> library_model.LibraryAgentPreset | None:
    """The preset a send of a create keyed *preset_id* made: *user_id*'s, of
    the workflow *graph_id*, and not deleted since; None for no key.

    Unlike a folder's lookup, it names no scope: a preset's stored scope
    needn't be the one its call names (an expert's preset is the expert's,
    and one made without a scope takes its workflow's: `_create_preset_locked`),
    and the id, minted for this one call, names it already."""
    if preset_id is None:
        return None
    made = await prisma.models.AgentPreset.prisma().find_first(
        where={
            "id": preset_id,
            "userId": user_id,
            "agentGraphId": graph_id,
            "isDeleted": False,
        },
        include=AGENT_PRESET_INCLUDE,
    )
    return library_model.LibraryAgentPreset.from_db(made) if made else None


async def _create_preset_locked(
    user_id: str,
    preset: library_model.LibraryAgentPresetCreatable,
    *,
    webhook_id: str | None = None,
    expert_id: str | None = None,
    organization_id: str | None = None,
    team_id: str | None = None,
    enforce_scope: bool = False,
    preset_id: str | None = None,
) -> library_model.LibraryAgentPreset:
    """
    Creates a new AgentPreset for a user, under *preset_id* when given.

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
    if expert_id:
        expert_scope = await _resolve_private_expert_tenancy_or_not_found(
            user_id,
            expert_id,
            f"Expert #{expert_id} not found",
        )
        if (
            enforce_scope
            and organization_id is not None
            and expert_scope
            != (
                organization_id,
                team_id,
            )
        ):
            raise NotFoundError(f"Expert #{expert_id} not found")
        organization_id, team_id = expert_scope
        enforce_scope = True

    # A preset may only reference a graph the caller can access (own / store /
    # library); get_graph() enforces that and a foreign/unknown graph is None.
    # The preset then inherits the graph's org/team (resource-follows-parent)
    # where the caller belongs to it, and their own otherwise, resolved here
    # so callers can't forget it.
    graph = await graph_db.get_graph(
        preset.graph_id,
        preset.graph_version,
        user_id=user_id,
        organization_id=organization_id,
        team_id=team_id,
    )
    if not graph:
        raise NotFoundError(
            f"Graph #{preset.graph_id} v{preset.graph_version} "
            "not found or not accessible"
        )

    # A graph that isn't the caller's or their team's there (a Marketplace or
    # shared one) needs an entry for exactly this version in the preset's scope.
    if enforce_scope and not await runs_as_an_owner(
        graph, user_id, organization_id, team_id
    ):
        library_agent = await get_library_agent_by_graph_id(
            user_id,
            preset.graph_id,
            preset.graph_version,
            organization_id=organization_id,
            team_id_restriction=team_id,
            exact_scope=True,
        )
        if library_agent is None or (
            library_agent.organization_id,
            library_agent.team_id,
        ) != (organization_id, team_id):
            raise NotFoundError(
                f"Graph #{preset.graph_id} v{preset.graph_version} "
                "not found or not accessible"
            )

    webhook = None
    # Refuse to attach a webhook the caller doesn't own
    if webhook_id:
        webhook = await integrations_db.get_webhook(webhook_id)
        if webhook.user_id != user_id:
            raise NotFoundError(f"Webhook #{mask_credential(webhook.id)} not found")

    if not expert_id and not enforce_scope and organization_id is None:
        organization_id, team_id = await resolve_member_tenancy(
            user_id, graph.organization_id, graph.team_id
        )
    organization_id, team_id = await tenancy_for_new_row(
        user_id, organization_id, team_id
    )

    if webhook is not None and not await _webhook_in_scope(
        webhook, user_id, organization_id, team_id
    ):
        raise NotFoundError(f"Webhook #{mask_credential(webhook.id)} not found")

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
    if preset_id is not None:
        create_input["id"] = preset_id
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
    organization_id: str | None = None,
    team_id: str | None = None,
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
    graph_execution = await get_graph_execution(
        user_id,
        graph_exec_id,
        organization_id=organization_id,
        team_id_restriction=team_id,
    )
    if not graph_execution:
        raise NotFoundError(f"Graph execution #{graph_exec_id} not found")
    if (
        organization_id is not None
        and graph_execution.organization_id != organization_id
    ):
        raise NotFoundError(f"Graph execution #{graph_exec_id} not found")
    if team_id is not None and graph_execution.team_id != team_id:
        raise NotFoundError(f"Graph execution #{graph_exec_id} not found")

    # Sanity check: credential inputs must be available if required for this preset
    if graph_execution.credential_inputs is None:
        graph = await graph_db.get_graph(
            graph_id=graph_execution.graph_id,
            version=graph_execution.graph_version,
            user_id=graph_execution.user_id,
            include_subgraphs=True,
            organization_id=graph_execution.organization_id,
            team_id=graph_execution.team_id,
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
        organization_id=graph_execution.organization_id,
        team_id=graph_execution.team_id,
    )


async def update_preset(
    user_id: str,
    preset_id: str,
    inputs: Optional[GraphInput] = None,
    credentials: Optional[dict[str, CredentialsMetaInput]] = None,
    name: Optional[str] = None,
    description: Optional[str] = None,
    is_active: Optional[bool] = None,
    organization_id: str | None = None,
    team_id: str | None = None,
    enforce_team_scope: bool = False,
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
    current = await get_preset(
        user_id,
        preset_id,
        organization_id,
        team_id,
        enforce_team_scope,
    )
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
            where={
                "id": preset_id,
                "userId": user_id,
                "organizationId": current.organization_id,
                "teamId": current.team_id,
                "isDeleted": False,
            },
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
    # Row by row, as stored: each value through `SafeJson`'s own `sanitize_json`,
    # under the name as given, which sanitizing the mapping folds together.
    stored = {name: sanitize_json(value) for name, value in entries.items()}
    payload_bytes = len(
        json.dumps(stored, ensure_ascii=False, separators=(",", ":")).encode()
    )
    if payload_bytes > MAX_PRESET_INPUT_BYTES:
        _refuse_preset_inputs(
            "bytes",
            user_id=user_id,
            measured=payload_bytes,
            limit=MAX_PRESET_INPUT_BYTES,
        )
    values = _json_value_count(stored)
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
        # event already, and `send_default_pii` does not gate it. Earlier log
        # lines ride along as breadcrumbs, which are the request's too.
        scope.clear_breadcrumbs()
        scope.add_event_processor(_without_request_content)
        scope.set_user({"id": user_id})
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
    user_id: str,
    preset_id: str,
    webhook_id: str | None,
    organization_id: str | None = None,
    team_id: str | None = None,
    enforce_team_scope: bool = False,
) -> library_model.LibraryAgentPreset:
    scoped, update_data = await _preset_webhook_change(
        user_id, preset_id, webhook_id, organization_id, team_id, enforce_team_scope
    )
    updated = await prisma.models.AgentPreset.prisma().update(
        where=_scoped_preset_row(user_id, preset_id, scoped),
        data=update_data,
        include=AGENT_PRESET_INCLUDE,
    )
    if not updated:
        raise RuntimeError(f"AgentPreset #{preset_id} vanished while updating")
    return library_model.LibraryAgentPreset.from_db(updated)


async def replace_preset_webhook(
    user_id: str,
    preset_id: str,
    webhook_id: str | None,
    organization_id: str | None = None,
    team_id: str | None = None,
    enforce_team_scope: bool = False,
) -> tuple[library_model.LibraryAgentPreset, str | None]:
    """`set_preset_webhook`, and the webhook the preset was attached to just
    before. That one is read and replaced under the preset's row lock, so of
    two concurrent changes, each gets back the webhook it replaced: the
    second, the first's."""
    scoped, update_data = await _preset_webhook_change(
        user_id, preset_id, webhook_id, organization_id, team_id, enforce_team_scope
    )
    async with transaction() as tx:
        replaced = await _attached_webhook(tx, preset_id)
        updated = await prisma.models.AgentPreset.prisma(tx).update(
            where=_scoped_preset_row(user_id, preset_id, scoped),
            data=update_data,
            include=AGENT_PRESET_INCLUDE,
        )
    if not updated:
        raise RuntimeError(f"AgentPreset #{preset_id} vanished while updating")
    return library_model.LibraryAgentPreset.from_db(updated), replaced


async def _attached_webhook(tx: prisma.Prisma, preset_id: str) -> str | None:
    """The webhook the preset is attached to, read under its row lock, which
    *tx* holds until it ends."""
    await _lock_preset_row(tx, preset_id)
    held = await prisma.models.AgentPreset.prisma(tx).find_unique(
        where={"id": preset_id}
    )
    return held.webhookId if held else None


async def _preset_webhook_change(
    user_id: str,
    preset_id: str,
    webhook_id: str | None,
    organization_id: str | None,
    team_id: str | None,
    enforce_team_scope: bool,
) -> tuple[library_model.LibraryAgentPreset, prisma.types.AgentPresetUpdateInput]:
    """The preset in the caller's scope, and the update that attaches
    *webhook_id* to it (detaches its webhook for None), once the webhook is
    the caller's own and in the preset's scope."""
    scoped = await get_preset(
        user_id,
        preset_id,
        organization_id,
        team_id,
        enforce_team_scope,
    )
    if scoped is None:
        raise NotFoundError(f"Preset #{preset_id} not found")
    current = await prisma.models.AgentPreset.prisma().find_unique(
        where={"id": preset_id}, include=AGENT_PRESET_INCLUDE
    )
    assert current is not None

    # Refuse to attach a webhook the caller doesn't own
    update_data: prisma.types.AgentPresetUpdateInput = (
        {"Webhook": {"connect": {"id": webhook_id}}}
        if webhook_id
        else {"Webhook": {"disconnect": True}}
    )
    if webhook_id:
        webhook = await integrations_db.get_webhook(webhook_id)
        if webhook.user_id != user_id:
            raise NotFoundError(f"Webhook #{mask_credential(webhook.id)} not found")
        if current.expertId:
            (
                organization_id,
                team_id,
            ) = await _resolve_private_expert_tenancy_or_not_found(
                user_id,
                current.expertId,
                f"Preset #{preset_id} not found",
            )
            update_data["organizationId"] = organization_id
            update_data["Team"] = (
                {"connect": {"id": team_id}} if team_id else {"disconnect": True}
            )
        else:
            organization_id, team_id = scoped.organization_id, scoped.team_id
        if not await _webhook_in_scope(webhook, user_id, organization_id, team_id):
            raise NotFoundError(f"Webhook #{mask_credential(webhook.id)} not found")
    return scoped, update_data


async def _webhook_in_scope(
    webhook: integrations_db.Webhook,
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
) -> bool:
    """Whether a preset in *organization_id* and *team_id* may use *webhook*:
    one of the same org and team, or one from before organizations, with no
    org or team, which is its owner's in their personal org's default team,
    where a preset naming no org goes too (`tenancy_for_new_row`)."""
    scope = (webhook.organization_id, webhook.team_id)
    if scope == (organization_id, team_id):
        return True
    return scope == (None, None) and (
        organization_id,
        team_id,
    ) == await tenancy_for_new_row(user_id, None)


def _scoped_preset_row(
    user_id: str, preset_id: str, scoped: library_model.LibraryAgentPreset
) -> prisma.types.AgentPresetWhereUniqueInput:
    return {
        "id": preset_id,
        "userId": user_id,
        "organizationId": scoped.organization_id,
        "teamId": scoped.team_id,
        "isDeleted": False,
    }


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
        organization_ids: Further confine the migration to presets in
            these organizations; presets always
            stay in the new version's exact organization and team.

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
        "organizationId": new_graph.organization_id,
        "teamId": new_graph.team_id,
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
        old_graph = await graph_db.get_graph(
            new_graph.id,
            version,
            user_id=user_id,
            organization_id=new_graph.organization_id,
            team_id=new_graph.team_id,
        )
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
                "organizationId": new_graph.organization_id,
                "teamId": new_graph.team_id,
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
                    "AgentPreset": {
                        "is": {
                            "userId": user_id,
                            "agentGraphVersion": new_graph.version,
                            "organizationId": new_graph.organization_id,
                            "teamId": new_graph.team_id,
                        }
                    },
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


async def delete_preset(
    user_id: str,
    preset_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
    enforce_team_scope: bool = False,
) -> None:
    """
    Soft-deletes a preset by marking it as isDeleted = True.

    Args:
        user_id: The user that owns the preset.
        preset_id: The ID of the preset to delete.

    Raises:
        DatabaseError: If there's a database error during deletion.
    """
    logger.debug(f"Setting preset #{preset_id} for user #{user_id} to deleted")
    current = await get_preset(
        user_id,
        preset_id,
        organization_id,
        team_id,
        enforce_team_scope,
    )
    if current is None:
        raise NotFoundError(f"Preset #{preset_id} not found")
    where: prisma.types.AgentPresetWhereInput = {
        "id": preset_id,
        "userId": user_id,
        "organizationId": current.organization_id,
        "teamId": current.team_id,
        "isDeleted": False,
    }
    updated = await prisma.models.AgentPreset.prisma().update_many(
        where=where,
        data={"isDeleted": True},
    )
    if updated != 1:
        raise NotFoundError(f"Preset #{preset_id} not found")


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
        organization_id, team_id: Tenancy for the copy, the workflow and its
            library entry alike; without them the user's personal org and
            its default team (`tenancy_for_new_row`).

    Returns:
        The forked parent (if it has sub-graphs) LibraryAgent.

    Raises:
        DatabaseError: If there's an error during the forking process.
        NotAuthorizedError: If the user may no longer create workflows where
            the copy goes.
    """
    logger.debug(f"Forking library agent {library_agent_id} for user {user_id}")

    candidate = await prisma.models.LibraryAgent.prisma().find_unique(
        where={"id": library_agent_id}
    )
    if candidate is None or candidate.isDeleted:
        raise NotFoundError(f"Library agent #{library_agent_id} not found")
    if organization_id != candidate.organizationId:
        raise NotFoundError(f"Library agent #{library_agent_id} not found")

    # The copy is a write where the request acts: checked there for creating,
    # and those locks held until it is written, so a membership change waits
    # for it or stops it, whoever calls. First, as the web route's own check
    # comes before the source's.
    async with live_resource_access_barrier(
        user_id, organization_id, team_id, "create"
    ) as may_create:
        if not may_create:
            raise NotAuthorizedError("Resource scope is inactive")
        async with live_resource_access_barrier(
            user_id, candidate.organizationId, candidate.teamId, "view"
        ) as allowed:
            if not allowed:
                raise NotFoundError(f"Library agent #{library_agent_id} not found")
            async with agent_graph_attachment_barrier(candidate.agentGraphId):
                return await _fork_checked_library_agent(
                    library_agent_id, candidate, user_id, organization_id, team_id
                )


async def _fork_checked_library_agent(
    library_agent_id: str,
    candidate: prisma.models.LibraryAgent,
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
) -> library_model.LibraryAgent:
    """`fork_library_agent`'s copy, under its checks and the source
    workflow's lock: the entry read again, the workflow copied and activated,
    and the copy's library entry made."""
    current = await prisma.models.LibraryAgent.prisma().find_unique(
        where={"id": library_agent_id},
    )
    if (
        current is None
        or current.isDeleted
        or current.organizationId != candidate.organizationId
        or current.teamId != candidate.teamId
        or current.agentGraphId != candidate.agentGraphId
        or current.agentGraphVersion != candidate.agentGraphVersion
    ):
        raise NotFoundError(f"Library agent #{library_agent_id} not found")

    source_graph = await graph_db.get_graph(
        current.agentGraphId,
        current.agentGraphVersion,
        user_id=user_id,
        organization_id=current.organizationId,
        team_id=current.teamId,
        for_export=True,
    )
    if source_graph is None:
        raise NotFoundError(f"Library agent #{library_agent_id} not found")

    settings = library_model.parse_settings(current.settings)
    # Resolved once, for the workflow and its library entry alike.
    organization_id, team_id = await tenancy_for_new_row(
        user_id, organization_id, team_id
    )

    try:
        new_graph = await graph_db.fork_graph(
            current.agentGraphId,
            current.agentGraphVersion,
            user_id,
            organization_id=organization_id,
            team_id=team_id,
            source_organization_id=current.organizationId,
            source_team_id=current.teamId,
        )
    except ValueError as error:
        if str(error) == (
            f"Graph {current.agentGraphId} v{current.agentGraphVersion} not found"
        ):
            raise NotFoundError(
                f"Library agent #{library_agent_id} not found"
            ) from error
        raise
    new_graph = await before_graph_activate(
        new_graph, user_id=user_id, organization_id=organization_id
    )

    return (
        await create_library_agent(
            new_graph,
            user_id,
            hitl_safe_mode=settings.human_in_the_loop_safe_mode,
            organization_id=organization_id,
            team_id=team_id,
        )
    )[0]


# ── Trigger agents ──────────────────────────────────────────────────

_AGENT_EXECUTOR_BLOCK_ID = "e189baac-8c20-45a1-94a7-55177ea42565"


def _trigger_agent_where(
    user_id: str,
    parent_graph_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
    enforce_scope: bool = False,
) -> prisma.types.LibraryAgentWhereInput:
    """Where-clause selecting a parent's trigger agents: the user's active,
    hidden agents whose graph runs the parent via an AgentExecutorBlock
    referencing its ``graph_id``. Shared by ``list_trigger_agents`` and the
    delete cascade so the derived relationship is defined in one place and
    can't drift between them."""
    where: prisma.types.LibraryAgentWhereInput = {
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
    if enforce_scope:
        where["organizationId"] = organization_id
        where["teamId"] = team_id
    return where


async def list_trigger_agents(
    user_id: str,
    library_agent_id: str,
    *,
    parent_graph_id: Optional[str] = None,
    organization_id: str | None = None,
    team_id: str | None = None,
    enforce_scope: bool = False,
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
        parent = await get_library_agent(
            id=library_agent_id,
            user_id=user_id,
            organization_id=organization_id,
            team_id_restriction=team_id,
        )
        if enforce_scope and (parent.organization_id, parent.team_id) != (
            organization_id,
            team_id,
        ):
            raise NotFoundError(f"Library agent #{library_agent_id} not found")
        parent_graph_id = parent.graph_id

    triggers, schedule_info = await asyncio.gather(
        prisma.models.LibraryAgent.prisma().find_many(
            where=_trigger_agent_where(
                user_id,
                parent_graph_id,
                organization_id,
                team_id,
                enforce_scope,
            ),
            include=library_agent_include(
                user_id, include_nodes=False, include_executions=False
            ),
        ),
        _fetch_schedule_info(user_id, exact_scope=True),
    )
    return [
        library_model.LibraryAgent.from_db(t, schedule_info=schedule_info)
        for t in triggers
    ]


async def _fetch_matching_store_version_ids(
    agents: list[prisma.models.LibraryAgent],
) -> dict[tuple[str, int], str]:
    """Map (graph_id, graph_version) → approved StoreListingVersion id.

    Only approved, non-deleted versions are returned so the ids are always
    valid install targets. Matching on the exact graph version keeps installs
    version-stable: the id refers to the snapshot the library agent holds,
    not the listing's current active version.
    """
    pairs = {(a.agentGraphId, a.agentGraphVersion) for a in agents}
    if not pairs:
        return {}
    pair_filters = [
        {"agentGraphId": graph_id, "agentGraphVersion": graph_version}
        for graph_id, graph_version in sorted(pairs)
    ]
    try:
        versions = await prisma.models.StoreListingVersion.prisma().find_many(
            where={
                "OR": pair_filters,
                **installable_store_version_where(),
            },
            distinct=["agentGraphId", "agentGraphVersion"],
            order=[
                {"agentGraphId": "asc"},
                {"agentGraphVersion": "asc"},
                {"createdAt": "desc"},
                {"id": "desc"},
            ],
        )
    except Exception:
        logger.warning(
            "Failed to fetch store listing versions for library agents",
            exc_info=True,
        )
        return {}
    matches: dict[tuple[str, int], str] = {}
    for version in versions:
        pair = (version.agentGraphId, version.agentGraphVersion)
        if pair in pairs and pair not in matches:
            matches[pair] = version.id
    return matches
