import asyncio
import logging
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import datetime, timezone
from enum import Enum
from typing import Any, AsyncIterator, Literal, LiteralString, cast, overload

import prisma.enums
import prisma.errors
import prisma.models
import prisma.types
from autogpt_libs.auth.permissions import OrgAction, TeamAction

from backend.api.features.search.hybrid_search import (
    bound_search_query,
    lexical_rank_tsquery_sql,
)
from backend.blocks.agent import AgentExecutorBlock
from backend.data.account_deletion import is_account_closed
from backend.data.db import get_database_schema, query_raw_with_schema, transaction
from backend.data.graph import (
    GraphModel,
    GraphModelWithoutNodes,
    foreign_sub_graph_refs,
    get_graph_as_admin,
    get_sub_graphs,
)
from backend.data.includes import AGENT_GRAPH_INCLUDE
from backend.data.notifications import (
    NotificationEventModel,
    NotificationScope,
    VerdictData,
)
from backend.data.personal_scope import canonical_personal_scope
from backend.data.profile import ensure_user_profile
from backend.data.tenancy import (
    agent_graph_attachment_barriers,
    get_user_team_ids,
    live_agent_graph_access_barrier,
    require_role_where_resource_lives,
    tenancy_for_new_row,
)
from backend.notifications.queue import queue_notification_async
from backend.util.cron import normalize_recommended_schedule
from backend.util.exceptions import (
    ConflictError,
    DatabaseError,
    NotFoundError,
    PreconditionFailed,
    SubGraphsTooLargeError,
)
from backend.util.settings import Settings
from backend.util.sql import escape_like
from backend.util.tenancy_urls import builder_path

from . import exceptions as store_exceptions
from . import model as store_model
from . import public_media
from .categories import category_filter_values
from .embeddings import ensure_embedding
from .hybrid_search import hybrid_search
from .store_listing_versions import installable_store_version_where
from .submission_description import VersionHistoryRow, kept_description
from .submission_review_state import lock_review_target, withdraw_store_version

logger = logging.getLogger(__name__)
settings = Settings()
_AGENT_EXECUTOR_BLOCK_ID = AgentExecutorBlock().id


# Constants for default admin values
DEFAULT_ADMIN_NAME = "AutoGPT Admin"
DEFAULT_ADMIN_EMAIL = "admin@autogpt.co"

# Creator search reads only this much of a query, which bounds its ILIKE pattern.
MAX_CREATOR_SEARCH_QUERY_LENGTH = 100


async def _lock_store_row(
    tx: prisma.Prisma,
    table: Literal["Profile", "StoreListing", "StoreListingVersion"],
    row_id: str,
) -> bool:
    schema = get_database_schema()
    schema_prefix = f'"{schema}".' if schema != "public" else ""
    query = cast(
        LiteralString,
        f'SELECT "id" FROM {schema_prefix}"{table}" WHERE "id" = $1 FOR UPDATE',
    )
    return bool(await tx.query_raw(query, row_id))


def _referenced_subgraph_versions(
    graphs: list[prisma.models.AgentGraph],
) -> set[tuple[str, int]]:
    refs: set[tuple[str, int]] = set()
    for graph in graphs:
        for node in graph.Nodes or []:
            if node.agentBlockId != _AGENT_EXECUTOR_BLOCK_ID:
                continue
            inputs = dict(node.constantInput)
            graph_id = inputs.get("graph_id")
            graph_version = inputs.get("graph_version")
            if (
                isinstance(graph_id, str)
                and graph_id
                and isinstance(graph_version, int)
            ):
                refs.add((graph_id, graph_version))
    return refs


async def _get_exact_store_subgraphs(
    graph: prisma.models.AgentGraph,
) -> list[prisma.models.AgentGraph]:
    """Resolve every referenced subgraph in the main graph's exact tenancy.

    A referenced version published in the Marketplace by someone else is not
    one of these, and is allowed, as upstream allows it: it is public, and the
    runs of the listing start it (`is_graph_published_in_marketplace`)."""
    sub_graphs = await get_sub_graphs(graph)
    resolved = [graph, *sub_graphs]
    if any(
        candidate.userId != graph.userId
        or candidate.organizationId != graph.organizationId
        or candidate.teamId != graph.teamId
        for candidate in sub_graphs
    ):
        raise NotFoundError(
            "Agent composition contains a missing or inaccessible subgraph"
        )
    missing = _referenced_subgraph_versions(resolved) - {
        (candidate.id, candidate.version) for candidate in resolved
    }
    if missing and missing - await _published_versions(missing):
        raise NotFoundError(
            "Agent composition contains a missing or inaccessible subgraph"
        )
    return sub_graphs


async def _published_versions(refs: set[tuple[str, int]]) -> set[tuple[str, int]]:
    """Which of these graph versions are published in the Marketplace."""
    published = await prisma.models.StoreListingVersion.prisma().find_many(
        where={
            "OR": [
                {"agentGraphId": graph_id, "agentGraphVersion": version}
                for graph_id, version in refs
            ],
            "submissionStatus": prisma.enums.SubmissionStatus.APPROVED,
            "isDeleted": False,
            "StoreListing": {"is": {"isDeleted": False}},
        }
    )
    return {(version.agentGraphId, version.agentGraphVersion) for version in published}


@asynccontextmanager
async def _stable_review_graphs(
    store_listing_version_id: str,
    *,
    require_publishable_composition: bool = True,
) -> AsyncIterator[
    tuple[prisma.models.StoreListingVersion, list[prisma.models.AgentGraph]]
]:
    # The content read when the review arrived: the first attempt's read. A
    # later attempt reads the listing again, and an edit made in between must
    # not become what the verdict is for.
    reviewed_content: tuple | None = None
    for _ in range(3):
        submission = await prisma.models.StoreListingVersion.prisma().find_unique(
            where={"id": store_listing_version_id},
            include={"AgentGraph": {"include": AGENT_GRAPH_INCLUDE}},
        )
        if submission is None or submission.AgentGraph is None:
            raise NotFoundError(
                f"Store listing version {store_listing_version_id} not found"
            )
        if reviewed_content is None:
            reviewed_content = _reviewed_content(submission)

        if not require_publishable_composition:
            yield submission, []
            return

        if foreign_refs := await foreign_sub_graph_refs(submission.AgentGraph):
            raise PreconditionFailed(
                "This workflow runs sub-workflows that are neither its "
                "creator's nor published in the Marketplace: "
                f"{_format_graph_refs(foreign_refs)}, so it can't be approved."
            )
        sub_graphs = await _get_exact_store_subgraphs(submission.AgentGraph)
        expected_graphs = {
            (graph.id, graph.version) for graph in [submission.AgentGraph, *sub_graphs]
        }
        async with agent_graph_attachment_barriers(
            {graph_id for graph_id, _ in expected_graphs}
        ):
            async with AsyncExitStack() as stack:
                for graph in sorted(
                    [submission.AgentGraph, *sub_graphs],
                    key=lambda candidate: (candidate.id, candidate.version),
                ):
                    allowed = await stack.enter_async_context(
                        live_agent_graph_access_barrier(
                            graph.userId,
                            graph.organizationId,
                            graph.teamId,
                            "create",
                            graph.id,
                            graph.version,
                        )
                    )
                    if not allowed:
                        raise NotFoundError(
                            f"Store listing version {store_listing_version_id} "
                            "not found"
                        )
                locked_submission = (
                    await prisma.models.StoreListingVersion.prisma().find_unique(
                        where={"id": store_listing_version_id},
                        include={"AgentGraph": {"include": AGENT_GRAPH_INCLUDE}},
                    )
                )
                if locked_submission is None or locked_submission.AgentGraph is None:
                    raise NotFoundError(
                        f"Store listing version {store_listing_version_id} not found"
                    )
                # The verdict is for the content read when the review arrived:
                # an edit since then is refused, on whichever attempt it is
                # seen, as the locked check refuses one made after this point.
                if _reviewed_content(locked_submission) != reviewed_content:
                    raise ConflictError(_CHANGED_DURING_REVIEW)
                locked_sub_graphs = await _get_exact_store_subgraphs(
                    locked_submission.AgentGraph
                )
                locked_graphs = {
                    (graph.id, graph.version)
                    for graph in [locked_submission.AgentGraph, *locked_sub_graphs]
                }
                if locked_graphs != expected_graphs:
                    continue
                yield locked_submission, locked_sub_graphs
                return

    raise DatabaseError("Agent composition changed while review was starting")


class StoreAgentsSortOptions(Enum):
    RATING = "rating"
    RUNS = "runs"
    NAME = "name"
    UPDATED_AT = "updated_at"


async def get_store_agents(
    featured: bool = False,
    creators: list[str] | None = None,
    sorted_by: StoreAgentsSortOptions | None = None,
    search_query: str | None = None,
    category: str | None = None,
    page: int = 1,
    page_size: int = 20,
    public_search: bool = False,
    user_id: str | None = None,
) -> store_model.StoreAgentsResponse:
    """
    Get PUBLIC store agents from the StoreAgent view.

    ``user_id`` names whoever asked, for the log when their query is too long;
    the marketplace itself is public, so callers without one simply omit it.

    Search behavior:
    - With search_query: Uses hybrid search (semantic + lexical)
    - Fallback: If embeddings unavailable, gracefully degrades to lexical-only
    - Rationale: User-facing endpoint prioritizes availability over accuracy
    - public_search: a new query embedding takes a slot from store search's
      per-minute budget, and the search ranks by text alone once it is spent

    Note: Admin operations (approval) use fail-fast to prevent inconsistent state.
    """
    logger.debug(
        "Getting store agents: "
        f"featured={featured}, creators={creators}, sorted_by={sorted_by}, "
        f"query={search_query}, category={category}, page={page}"
    )

    search_used_hybrid = False
    store_agents: list[store_model.StoreAgent] = []
    agents: list[dict[str, Any]] = []
    total = 0
    total_pages = 0

    # Before the try below, which would turn this 400 into a DatabaseError.
    if search_query and "\x00" in search_query:
        raise ValueError("Search text must not contain NUL characters")

    # Once, above both search paths: each bounds its own input as a backstop, so
    # a query bounded here reports one cut rather than one per path it reaches.
    if search_query:
        search_query, _ = bound_search_query(search_query, user_id=user_id)

    try:
        # If search_query is provided, use hybrid search (embeddings + tsvector)
        if search_query:
            # Try hybrid search combining semantic and lexical signals
            # Falls back to lexical-only if OpenAI unavailable (user-facing, high SLA)
            try:
                agents, total = await hybrid_search(
                    query=search_query,
                    featured=featured,
                    creators=creators,
                    category=category,
                    sorted_by="relevance",  # Use hybrid scoring for relevance
                    page=page,
                    page_size=page_size,
                    public_search=public_search,
                )
                search_used_hybrid = True
            except Exception as e:
                # Log error but fall back to lexical search for better UX
                logger.error(
                    f"Hybrid search failed (likely OpenAI unavailable), "
                    f"falling back to lexical search: {e}"
                )
                # search_used_hybrid remains False, will use fallback path below

            # Convert hybrid search results (dict format) if hybrid succeeded
            # Fall through to direct DB search if hybrid returned nothing
            if search_used_hybrid and agents:
                total_pages = (total + page_size - 1) // page_size
                store_agents: list[store_model.StoreAgent] = []
                for agent in agents:
                    try:
                        store_agent = store_model.StoreAgent(
                            slug=agent["slug"],
                            agent_name=agent["agent_name"],
                            agent_image=(
                                agent["agent_image"][0] if agent["agent_image"] else ""
                            ),
                            creator=agent["creator_username"] or "Needs Profile",
                            creator_avatar=agent["creator_avatar"] or "",
                            sub_heading=agent["sub_heading"],
                            description=agent["description"],
                            runs=agent["runs"],
                            rating=agent["rating"],
                            agent_graph_id=agent.get("graph_id", ""),
                        )
                        store_agents.append(store_agent)
                    except Exception as e:
                        logger.error(
                            f"Error parsing Store agent from hybrid search results: {e}"
                        )
                        continue

        if not search_used_hybrid or not agents:
            # Fallback path: direct DB query with optional tsvector search.
            # This mirrors the original pre-hybrid-search implementation.
            store_agents, total = await _fallback_store_agent_search(
                search_query=search_query,
                featured=featured,
                creators=creators,
                category=category,
                sorted_by=sorted_by,
                page=page,
                page_size=page_size,
            )
            total_pages = (total + page_size - 1) // page_size

        logger.debug(f"Found {len(store_agents)} agents")
        return store_model.StoreAgentsResponse(
            agents=store_agents,
            pagination=store_model.Pagination(
                current_page=page,
                total_items=total,
                total_pages=total_pages,
                page_size=page_size,
            ),
        )
    except Exception as e:
        logger.error(f"Error getting store agents: {e}")
        raise DatabaseError("Failed to fetch store workflows") from e
    # TODO: commenting this out as we concerned about potential db load issues
    # finally:
    #     if search_term:
    #         await log_search_term(search_query=search_term)


async def _fallback_store_agent_search(
    *,
    search_query: str | None,
    featured: bool,
    creators: list[str] | None,
    category: str | None,
    sorted_by: StoreAgentsSortOptions | None,
    page: int,
    page_size: int,
) -> tuple[list[store_model.StoreAgent], int]:
    """Direct DB search fallback when hybrid search is unavailable or empty.

    Uses ad-hoc to_tsvector/plainto_tsquery with ts_rank_cd for text search,
    matching the quality of the original pre-hybrid-search implementation.
    Falls back to simple listing when no search query is provided.
    """
    if not search_query:
        # No search query — use Prisma for simple filtered listing
        where_clause: prisma.types.StoreAgentWhereInput = {"is_available": True}
        if featured:
            where_clause["featured"] = featured
        if creators:
            where_clause["creator_username"] = {"in": creators}
        if category_values := category_filter_values(category):
            where_clause["categories"] = {"has_some": category_values}

        order_by = []
        if sorted_by == StoreAgentsSortOptions.RATING:
            order_by.append({"rating": "desc"})
        elif sorted_by == StoreAgentsSortOptions.RUNS:
            order_by.append({"runs": "desc"})
        elif sorted_by == StoreAgentsSortOptions.NAME:
            order_by.append({"agent_name": "asc"})
        elif sorted_by == StoreAgentsSortOptions.UPDATED_AT:
            order_by.append({"updated_at": "desc"})
        if order_by:
            # Listings can share a sort value; the unique listing_id makes the
            # order total, so paging never repeats or skips an agent.
            order_by.append({"listing_id": "asc"})

        db_agents, total = await asyncio.gather(
            prisma.models.StoreAgent.prisma().find_many(
                where=where_clause,
                order=order_by,
                skip=(page - 1) * page_size,
                take=page_size,
            ),
            prisma.models.StoreAgent.prisma().count(where=where_clause),
        )
        return [store_model.StoreAgent.from_db(a) for a in db_agents], total

    # Text search using ad-hoc tsvector on StoreAgent view fields
    bounded_query, _ = bound_search_query(search_query)
    params: list[Any] = [bounded_query]
    filters = ["sa.is_available = true"]
    param_idx = 2

    if featured:
        filters.append("sa.featured = true")
    if creators:
        params.append(creators)
        filters.append(f"sa.creator_username = ANY(${param_idx})")
        param_idx += 1
    if category_values := category_filter_values(category):
        params.append(category_values)
        filters.append(f"sa.categories && ${param_idx}")
        param_idx += 1

    where_sql = " AND ".join(filters)

    params.extend([page_size, (page - 1) * page_size])
    limit_param = f"${param_idx}"
    param_idx += 1
    offset_param = f"${param_idx}"

    sql = f"""
        WITH ranked AS (
            SELECT sa.*,
                ts_rank_cd(
                    to_tsvector('english',
                        COALESCE(sa.agent_name, '') || ' ' ||
                        COALESCE(sa.sub_heading, '') || ' ' ||
                        COALESCE(sa.description, '')
                    ),
                    {lexical_rank_tsquery_sql("$1")}
                ) AS rank,
                COUNT(*) OVER () AS total_count
            FROM {{schema_prefix}}"StoreAgent" sa
            WHERE {where_sql}
            AND to_tsvector('english',
                    COALESCE(sa.agent_name, '') || ' ' ||
                    COALESCE(sa.sub_heading, '') || ' ' ||
                    COALESCE(sa.description, '')
                ) @@ plainto_tsquery('english', $1)
        )
        SELECT * FROM ranked
        ORDER BY rank DESC
        LIMIT {limit_param} OFFSET {offset_param}
    """

    results = await query_raw_with_schema(sql, *params)
    total = results[0]["total_count"] if results else 0

    store_agents = []
    for row in results:
        try:
            store_agents.append(
                store_model.StoreAgent(
                    slug=row["slug"],
                    agent_name=row["agent_name"],
                    agent_image=row["agent_image"][0] if row["agent_image"] else "",
                    creator=row["creator_username"] or "Needs Profile",
                    creator_avatar=row["creator_avatar"] or "",
                    sub_heading=row["sub_heading"],
                    description=row["description"],
                    runs=row["runs"],
                    rating=row["rating"],
                    agent_graph_id=row.get("graph_id", ""),
                )
            )
        except Exception as e:
            logger.error(f"Error parsing StoreAgent from fallback search: {e}")
            continue

    return store_agents, total


async def log_search_term(search_query: str):
    """Log a search term to the database"""

    # Anonymize the data by preventing correlation with other logs
    date = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    try:
        await prisma.models.SearchTerms.prisma().create(
            data={"searchTerm": search_query, "createdDate": date}
        )
    except Exception as e:
        # Fail silently here so that logging search terms doesn't break the app
        logger.error(f"Error logging search term: {e}")


async def get_store_agent_details(
    username: str, agent_name: str, include_changelog: bool = False
) -> store_model.StoreAgentDetails:
    """Get PUBLIC store agent details from the StoreAgent view"""
    logger.debug(f"Getting store agent details for {username}/{agent_name}")

    try:
        agent = await prisma.models.StoreAgent.prisma().find_first(
            where={
                "creator_username": username,
                "slug": agent_name,
                "is_available": True,
            }
        )

        if not agent:
            logger.warning(f"Agent not found: {username}/{agent_name}")
            raise NotFoundError(f"Workflow {username}/{agent_name} not found")

        # Fetch changelog data if requested
        changelog_data = None
        if include_changelog:
            changelog_versions = (
                await prisma.models.StoreListingVersion.prisma().find_many(
                    where={
                        "storeListingId": agent.listing_id,
                        "submissionStatus": prisma.enums.SubmissionStatus.APPROVED,
                        "isAvailable": True,
                        "isDeleted": False,
                    },
                    order=[{"version": "desc"}],
                )
            )
            changelog_data = [
                store_model.ChangelogEntry(
                    version=str(version.version),
                    changes_summary=version.changesSummary or "No changes recorded",
                    date=version.createdAt,
                )
                for version in changelog_versions
            ]

        logger.debug(f"Found agent details for {username}/{agent_name}")
        details = store_model.StoreAgentDetails.from_db(agent)
        details.changelog = changelog_data
        return details
    except NotFoundError:
        raise
    except Exception as e:
        logger.error(f"Error getting store agent details: {e}")
        raise DatabaseError("Failed to fetch workflow details") from e


@overload
async def get_available_graph(
    store_listing_version_id: str,
    hide_nodes: Literal[False],
    include_subgraphs: bool = False,
    user_id: str | None = None,
) -> GraphModel: ...


@overload
async def get_available_graph(
    store_listing_version_id: str,
    hide_nodes: Literal[True] = True,
    include_subgraphs: bool = False,
    user_id: str | None = None,
) -> GraphModelWithoutNodes: ...


async def get_available_graph(
    store_listing_version_id: str,
    hide_nodes: bool = True,
    include_subgraphs: bool = False,
    user_id: str | None = None,
) -> GraphModelWithoutNodes | GraphModel:
    """``include_subgraphs`` is required for a complete
    `credentials_input_schema`, which aggregates sub-graph credentials too."""
    try:
        # Only a version the marketplace lists, as for the download in get_agent().
        store_listing_version = (
            await prisma.models.StoreListingVersion.prisma().find_first(
                where={
                    "id": store_listing_version_id,
                    **installable_store_version_where(),
                },
                include={
                    "AgentGraph": {"include": AGENT_GRAPH_INCLUDE},
                    "StoreListing": True,
                },
            )
        )

        if not store_listing_version or not store_listing_version.AgentGraph:
            raise NotFoundError(
                f"Store listing version {store_listing_version_id} not found",
            )

        graph = store_listing_version.AgentGraph
        is_public = (
            store_listing_version.isAvailable
            and store_listing_version.submissionStatus
            == prisma.enums.SubmissionStatus.APPROVED
        )
        if not is_public:
            if (
                user_id is None
                or store_listing_version.StoreListing is None
                or store_listing_version.StoreListing.owningUserId != user_id
                or graph.userId != user_id
            ):
                raise NotFoundError(
                    f"Store listing version {store_listing_version_id} not found"
                )
            async with live_agent_graph_access_barrier(
                user_id,
                graph.organizationId,
                graph.teamId,
                "view",
                graph.id,
                graph.version,
            ) as allowed:
                if not allowed:
                    raise NotFoundError(
                        f"Store listing version {store_listing_version_id} not found"
                    )
                store_listing_version = (
                    await prisma.models.StoreListingVersion.prisma().find_first(
                        where={
                            "id": store_listing_version_id,
                            "isDeleted": False,
                            "AgentGraph": {
                                "is": {
                                    "id": graph.id,
                                    "version": graph.version,
                                    "userId": user_id,
                                    "organizationId": graph.organizationId,
                                    "teamId": graph.teamId,
                                }
                            },
                            "StoreListing": {
                                "is": {
                                    "isDeleted": False,
                                    "owningUserId": user_id,
                                }
                            },
                        },
                        include={
                            "AgentGraph": {"include": AGENT_GRAPH_INCLUDE},
                            "StoreListing": True,
                        },
                    )
                )
                if (
                    store_listing_version is None
                    or store_listing_version.AgentGraph is None
                ):
                    raise NotFoundError(
                        f"Store listing version {store_listing_version_id} not found"
                    )
                graph = store_listing_version.AgentGraph

        graph = (GraphModelWithoutNodes if hide_nodes else GraphModel).from_db(
            graph,
            sub_graphs=(
                await _get_exact_store_subgraphs(graph) if include_subgraphs else None
            ),
        )
        # A marketplace listing is public: the publisher's picked files, and
        # the credentials embedded in them, aren't part of it.
        graph.clear_auto_credentials()
        return graph

    except (NotFoundError, SubGraphsTooLargeError):
        # Both are answered by the global handlers, as 404 and 400; wrapping
        # either in a DatabaseError would answer 500 and log a second event.
        raise
    except Exception as e:
        logger.error(f"Error getting agent: {e}")
        raise DatabaseError("Failed to fetch workflow") from e


async def get_store_agent_by_version_id(
    store_listing_version_id: str,
) -> store_model.StoreAgentDetails:
    """Get agent details from the StoreAgent view (APPROVED agents only).

    See also: `get_store_agent_details_as_admin()` which bypasses the
    APPROVED-only StoreAgent view for admin preview of pending submissions.
    """
    logger.debug(f"Getting store agent details for {store_listing_version_id}")

    try:
        agent = await prisma.models.StoreAgent.prisma().find_first(
            where={
                "listing_version_id": store_listing_version_id,
                "is_available": True,
            }
        )

        if not agent:
            logger.warning(f"Agent not found: {store_listing_version_id}")
            raise NotFoundError(f"Workflow {store_listing_version_id} not found")

        logger.debug(f"Found agent details for {store_listing_version_id}")
        return store_model.StoreAgentDetails.from_db(agent)
    except NotFoundError:
        raise
    except Exception as e:
        logger.error(f"Error getting store agent details: {e}")
        raise DatabaseError("Failed to fetch workflow details") from e


async def get_store_agent_by_graph_id(graph_id: str) -> store_model.StoreAgentDetails:
    """Get the marketplace listing for a graph (APPROVED, available agents only)."""
    try:
        agent = await prisma.models.StoreAgent.prisma().find_first(
            where={"graph_id": graph_id, "is_available": True}
        )
        if not agent:
            raise NotFoundError(f"No marketplace listing for graph {graph_id}")
        return store_model.StoreAgentDetails.from_db(agent)
    except NotFoundError:
        raise
    except Exception as e:
        logger.error(f"Error getting store agent details: {e}")
        raise DatabaseError("Failed to fetch agent details") from e


async def get_store_agent_details_as_admin(
    store_listing_version_id: str,
) -> store_model.StoreAgentDetails:
    """Get agent details for admin preview, bypassing the APPROVED-only
    StoreAgent view. Queries StoreListingVersion directly so pending
    submissions are visible."""
    slv = await prisma.models.StoreListingVersion.prisma().find_unique(
        where={"id": store_listing_version_id},
        include={
            "StoreListing": {"include": {"CreatorProfile": True}},
        },
    )
    if not slv or not slv.StoreListing:
        raise NotFoundError(
            f"Store listing version {store_listing_version_id} not found"
        )

    listing = slv.StoreListing
    # CreatorProfile is a required FK relation — should always exist.
    # If it's None, the DB is in a bad state.
    profile = listing.CreatorProfile
    if not profile:
        raise DatabaseError(
            f"StoreListing {listing.id} has no CreatorProfile — FK violated"
        )

    return store_model.StoreAgentDetails(
        store_listing_version_id=slv.id,
        slug=listing.slug,
        agent_name=slv.name,
        agent_video=slv.videoUrl or "",
        agent_output_demo=slv.agentOutputDemoUrl or "",
        agent_image=slv.imageUrls,
        creator=profile.username,
        creator_avatar=profile.avatarUrl or "",
        sub_heading=slv.subHeading,
        description=slv.description,
        instructions=slv.instructions,
        categories=slv.categories,
        runs=0,
        rating=0.0,
        versions=[str(slv.version)],
        graph_id=slv.agentGraphId,
        graph_versions=[str(slv.agentGraphVersion)],
        last_updated=slv.updatedAt,
        recommended_schedule_cron=slv.recommendedScheduleCron,
        active_version_id=listing.activeVersionId or slv.id,
        has_approved_version=listing.hasApprovedVersion,
    )


class StoreCreatorsSortOptions(Enum):
    # NOTE: values correspond 1:1 to columns of the Creator view
    AGENT_RATING = "agent_rating"
    AGENT_RUNS = "agent_runs"
    NUM_AGENTS = "num_agents"


async def get_store_creators(
    featured: bool = False,
    search_query: str | None = None,
    sorted_by: StoreCreatorsSortOptions | None = None,
    page: int = 1,
    page_size: int = 20,
) -> store_model.CreatorsResponse:
    """Get PUBLIC store creators from the Creator view"""
    logger.debug(
        "Getting store creators: "
        f"featured={featured}, query={search_query}, sorted_by={sorted_by}, page={page}"
    )

    # Build where clause with sanitized inputs
    where = {}

    # Only return creators with approved agents
    where["num_agents"] = {"gt": 0}

    if featured:
        where["is_featured"] = featured

    # Add search filter if provided, using parameterized queries
    sanitized_query = escape_like(
        (search_query or "").strip()[:MAX_CREATOR_SEARCH_QUERY_LENGTH]
    )
    if sanitized_query:
        where["OR"] = [
            {"username": {"contains": sanitized_query, "mode": "insensitive"}},
            {"name": {"contains": sanitized_query, "mode": "insensitive"}},
            {"description": {"contains": sanitized_query, "mode": "insensitive"}},
        ]

    try:
        # Validate pagination parameters
        if not isinstance(page, int) or page < 1:
            raise DatabaseError("Invalid page number")
        if not isinstance(page_size, int) or page_size < 1 or page_size > 100:
            raise DatabaseError("Invalid page size")

        # Add pagination with validated parameters
        skip = (page - 1) * page_size
        take = page_size

        order: prisma.types.CreatorOrderByInput = (
            {"agent_rating": "desc"}
            if sorted_by == StoreCreatorsSortOptions.AGENT_RATING
            else (
                {"agent_runs": "desc"}
                if sorted_by == StoreCreatorsSortOptions.AGENT_RUNS
                else (
                    {"num_agents": "desc"}
                    if sorted_by == StoreCreatorsSortOptions.NUM_AGENTS
                    else {"username": "asc"}
                )
            )
        )

        # The total for pagination and the page, both from the sanitized where
        total, creators = await asyncio.gather(
            prisma.models.Creator.prisma().count(
                where=prisma.types.CreatorWhereInput(**where)
            ),
            prisma.models.Creator.prisma().find_many(
                where=prisma.types.CreatorWhereInput(**where),
                skip=skip,
                take=take,
                order=order,
            ),
        )
        total_pages = (total + page_size - 1) // page_size

        # Convert to response model
        creator_models = [
            store_model.CreatorDetails.from_db(creator) for creator in creators
        ]

        logger.debug(f"Found {len(creator_models)} creators")
        return store_model.CreatorsResponse(
            creators=creator_models,
            pagination=store_model.Pagination(
                current_page=page,
                total_items=total,
                total_pages=total_pages,
                page_size=page_size,
            ),
        )
    except Exception as e:
        logger.error(f"Error getting store creators: {e}")
        raise DatabaseError("Failed to fetch store creators") from e


async def get_store_creator(
    username: str,
    *,
    include_unlisted: bool = False,
) -> store_model.CreatorDetails:
    """A creator page, which only a creator with a listed workflow has, as in
    `get_store_creators`. ``include_unlisted`` is for the profile's owner."""
    logger.debug(f"Getting store creator details for {username}")

    try:
        # Query creator details from database
        creator = await prisma.models.Creator.prisma().find_unique(
            where={"username": username}
        )

        if (
            not creator
            or (creator.num_agents <= 0 and not include_unlisted)
            or await _is_creator_account_closed(username)
        ):
            logger.warning(f"Creator not found: {username}")
            raise store_exceptions.CreatorNotFoundError(f"Creator {username} not found")

        logger.debug(f"Found creator details for {username}")
        return store_model.CreatorDetails.from_db(creator)
    except store_exceptions.CreatorNotFoundError:
        raise
    except Exception as e:
        logger.error(f"Error getting store creator details: {e}")
        raise DatabaseError("Failed to fetch creator details") from e


async def _is_creator_account_closed(username: str) -> bool:
    """A closed account's creator page answers as unknown, until the account
    is reopened or erased. Its listings are already down, so the creators
    list (creators with a live listing) leaves it out by itself."""
    profile = await prisma.models.Profile.prisma().find_unique(
        where={"username": username}
    )
    return profile is not None and await is_account_closed(profile.userId)


async def _get_submission_stats(
    user_id: str,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
) -> store_model.SubmissionStats:
    """Compute creator-wide submission aggregates in a single round-trip.

    Uses Postgres FILTER clauses so all five aggregates land in one query —
    cheaper than five separate counts/sums and immune to the pagination
    undercount that client-side aggregation suffers from.
    """
    # average_rating is weighted by review_count so a submission with 1,000
    # reviews counts proportionally more than one with a single review;
    # straight AVG would over-represent low-volume submissions.
    sql = """
        SELECT
            COUNT(*)::int                                          AS total,
            COUNT(*) FILTER (WHERE status = 'APPROVED')::int       AS approved,
            COUNT(*) FILTER (WHERE status = 'PENDING')::int        AS pending,
            COALESCE(SUM(run_count), 0)::bigint                    AS total_runs,
            (
                SUM(review_avg_rating * review_count)
                FILTER (WHERE review_count > 0 AND review_avg_rating > 0)
            )::double precision
            / NULLIF(
                SUM(review_count) FILTER (
                    WHERE review_count > 0 AND review_avg_rating > 0
                ),
                0
            )                                                      AS average_rating
        FROM {schema_prefix}"StoreSubmission"
        WHERE user_id = $1
          AND is_deleted = false
          AND organization_id IS NOT DISTINCT FROM $2
          AND (
              $3::text IS NULL
              OR graph_id IN (
                  SELECT id
                  FROM {schema_prefix}"AgentGraph"
                  WHERE "organizationId" IS NOT DISTINCT FROM $2
                    AND "teamId" = $3
              )
          )
    """
    rows = await query_raw_with_schema(
        sql,
        user_id,
        organization_id,
        team_id_restriction,
        model=store_model.SubmissionStats,
    )
    return (
        rows[0]
        if rows
        else store_model.SubmissionStats(
            total=0,
            approved=0,
            pending=0,
            total_runs=0,
            average_rating=None,
        )
    )


async def get_store_submissions(
    user_id: str,
    page: int = 1,
    page_size: int = 20,
    search_query: str | None = None,
    statuses: list[prisma.enums.SubmissionStatus] | None = None,
    sort_key: str | None = None,
    sort_dir: str = "desc",
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
) -> store_model.StoreSubmissionsResponse:
    """Get store submissions for the authenticated user -- not an admin.

    With ``organization_id`` (membership-verified RequestContext), the
    org's submissions are visible to every member.
    """
    logger.debug(
        (
            "Getting store submissions for user %s, page=%s, search_query=%r, "
            "statuses=%r, sort_key=%r, sort_dir=%s"
        ),
        user_id,
        page,
        search_query,
        statuses,
        sort_key,
        sort_dir,
    )

    try:
        skip = (page - 1) * page_size

        where: prisma.types.StoreSubmissionWhereInput = {
            "is_deleted": False,
        }
        if organization_id is not None:
            if team_id_restriction is not None:
                org_scope: prisma.types.StoreSubmissionWhereInput = {
                    "organization_id": organization_id,
                    "team_id": team_id_restriction,
                }
            else:
                team_ids = await get_user_team_ids(user_id, organization_id)
                org_scope = {
                    "organization_id": organization_id,
                    "OR": [
                        {"team_id": None},
                        {"team_id": {"in": team_ids}},
                    ],
                }
            # Nested under AND so it can't collide with the search OR below.
            where["AND"] = [org_scope]
        else:
            where["user_id"] = user_id

        normalized_query = escape_like((search_query or "").strip())
        if normalized_query:
            where["OR"] = [
                {"name": {"contains": normalized_query, "mode": "insensitive"}},
                {"slug": {"contains": normalized_query, "mode": "insensitive"}},
                {"sub_heading": {"contains": normalized_query, "mode": "insensitive"}},
            ]
        if statuses:
            where["status"] = {"in": statuses}

        order: list[prisma.types.StoreSubmissionOrderByInput]
        if sort_key == "runs":
            order = [{"run_count": sort_dir}, {"submitted_at": "desc"}]
        else:
            order = [{"submitted_at": sort_dir}]

        submissions_task = prisma.models.StoreSubmission.prisma().find_many(
            where=where,
            skip=skip,
            take=page_size,
            order=order,
        )
        stats_task = _get_submission_stats(
            user_id,
            organization_id,
            team_id_restriction,
        )
        # The stats count only the user's own submissions; a listing scoped to
        # an organization, or filtered, has to be counted on its own terms or
        # its pages run out early or late.
        if normalized_query or statuses or organization_id is not None:
            count_task = prisma.models.StoreSubmission.prisma().count(where=where)
            submissions, stats, total = await asyncio.gather(
                submissions_task, stats_task, count_task
            )
        else:
            submissions, stats = await asyncio.gather(submissions_task, stats_task)
            total = stats.total

        total_pages = (total + page_size - 1) // page_size

        submission_models = [
            store_model.StoreSubmission.from_db(sub) for sub in submissions
        ]

        logger.debug(f"Found {len(submission_models)} submissions")
        return store_model.StoreSubmissionsResponse(
            submissions=submission_models,
            pagination=store_model.Pagination(
                current_page=page,
                total_items=total,
                total_pages=total_pages,
                page_size=page_size,
            ),
            stats=stats,
        )

    except Exception:
        logger.exception("Error fetching store submissions")
        raise


async def delete_store_submission(
    user_id: str,
    store_listing_version_id: str,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
) -> bool:
    """`delete_store_submission_or_raise`, answering False for any failure."""
    try:
        await delete_store_submission_or_raise(
            user_id,
            store_listing_version_id,
            organization_id,
            team_id_restriction,
        )
        return True
    except Exception as e:
        logger.error(f"Error deleting store submission: {e}")
        return False


async def delete_store_submission_or_raise(
    user_id: str,
    store_listing_version_id: str,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
) -> None:
    """
    Delete a store submission version as the submitting user.

    Args:
        user_id: ID of the authenticated user
        store_listing_version_id: StoreListingVersion ID to delete
        organization_id: Caller's active org. When set, the listing must be
            the caller's own and belong to that org — mirrors
            ``edit_store_submission``.
        team_id_restriction: When set, the submitted graph must belong to
            this team.

    Raises:
        SubmissionNotFoundError: no such submission, or not the caller's
        InvalidOperationError: the submission is approved
    """
    # Find the submission version with ownership check
    version = await prisma.models.StoreListingVersion.prisma().find_unique(
        where={"id": store_listing_version_id},
        include={"StoreListing": True, "AgentGraph": True},
    )

    if not version or not version.StoreListing:
        raise store_exceptions.SubmissionNotFoundError("Submission not found")

    if not _is_own_listing(version.StoreListing, user_id, organization_id):
        raise store_exceptions.SubmissionNotFoundError("Submission not found")
    graph = version.AgentGraph
    if graph is None or (
        team_id_restriction is not None and graph.teamId != team_id_restriction
    ):
        raise store_exceptions.SubmissionNotFoundError("Submission not found")

    async with live_agent_graph_access_barrier(
        user_id,
        graph.organizationId,
        graph.teamId,
        "create",
        graph.id,
        graph.version,
    ) as allowed:
        if not allowed:
            raise store_exceptions.SubmissionNotFoundError("Submission not found")

        async with transaction() as tx:
            listings = await query_raw_with_schema(
                'SELECT l.* FROM {schema_prefix}"StoreListing" l '
                'JOIN {schema_prefix}"StoreListingVersion" v ON v."storeListingId" = l.id '
                "WHERE v.id = $1 FOR UPDATE OF l, v",
                store_listing_version_id,
                model=prisma.models.StoreListing,
                client=tx,
            )
            if not listings or not _is_own_listing(
                listings[0], user_id, organization_id
            ):
                raise store_exceptions.SubmissionNotFoundError("Submission not found")
            version = await prisma.models.StoreListingVersion.prisma(tx).find_unique(
                where={"id": store_listing_version_id},
                include={"StoreListing": True, "AgentGraph": True},
            )
            if (
                version is None
                or version.StoreListing is None
                or not _is_own_listing(version.StoreListing, user_id, organization_id)
                or version.AgentGraph is None
                or version.agentGraphId != graph.id
                or version.agentGraphVersion != graph.version
                or version.AgentGraph.userId != user_id
                or version.AgentGraph.organizationId != graph.organizationId
                or version.AgentGraph.teamId != graph.teamId
            ):
                raise store_exceptions.SubmissionNotFoundError("Submission not found")

            # Prevent deletion of approved submissions: the status is part of
            # the delete's filter, so a concurrent approval can't slip past.
            deleted_count = await prisma.models.StoreListingVersion.prisma(
                tx
            ).delete_many(
                where={
                    "id": version.id,
                    "submissionStatus": {"not": prisma.enums.SubmissionStatus.APPROVED},
                }
            )
            if deleted_count != 1:
                raise store_exceptions.InvalidOperationError(
                    "Cannot delete approved store listings"
                )

            # Clean up empty listing if this was the last version
            remaining = await prisma.models.StoreListingVersion.prisma(tx).count(
                where={"storeListingId": version.storeListingId}
            )
            if remaining == 0:
                await prisma.models.StoreListing.prisma(tx).delete(
                    where={"id": version.storeListingId}
                )


async def _lock_submission_version(tx: prisma.Prisma, graph_id: str) -> None:
    """Serialize version allocation even before the first listing exists.

    Lock only the writers choosing a number. An install of the live version
    can still take its share locks on the listing and version.
    """
    await tx.execute_raw(
        "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
        f"workflow-submissions:{graph_id}",
    )


async def create_store_submission(
    user_id: str,
    graph_id: str,
    graph_version: int,
    slug: str,
    name: str,
    sub_heading: str,
    video_url: str | None = None,
    agent_output_demo_url: str | None = None,
    image_urls: list[str] = [],
    description: str = "",
    instructions: str | None = None,
    categories: list[str] = [],
    changes_summary: str | None = "Initial Submission",
    recommended_schedule_cron: str | None = None,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
) -> store_model.StoreSubmission:
    """
    Create the first (and only) store listing and thus submission as a normal user

    Args:
        user_id: ID of the authenticated user submitting the listing
        graph_id: ID of the agent graph being submitted
        graph_version: Version of the agent graph being submitted
        slug: URL slug for the listing
        name: Name of the agent
        video_url: Optional URL to video demo
        image_urls: List of image URLs for the listing
        description: Description of the agent; an update to an existing
            listing that leaves it blank keeps the live version's, or else
            the newest one that no review rejected
        sub_heading: Short CTA line shown under the agent name
        categories: List of categories for the agent
        changes_summary: Summary of changes made in this submission

    Returns:
        StoreSubmission: The created store submission
    """
    logger.debug(
        f"Creating store submission for user #{user_id}, "
        f"graph #{graph_id} v{graph_version}"
    )

    async def verify_org_membership(org_id: str, uid: str) -> None:
        """Check that user is a member of the specified organization."""
        member = await prisma.models.OrgMember.prisma().find_first(
            where={
                "orgId": org_id,
                "userId": uid,
                "status": "ACTIVE",
                "Org": {"is": {"deletedAt": None}},
            }
        )
        if not member:
            raise PreconditionFailed(
                "User is not a member of the specified organization"
            )

    try:
        # Verify org membership when submitting on behalf of an organization
        if organization_id:
            await verify_org_membership(organization_id, user_id)

        # Sanitize slug to only allow letters and hyphens
        slug = "".join(
            c if c.isalpha() or c == "-" or c.isnumeric() else "" for c in slug
        ).lower()

        # A caller naming no org submits from the personal org, where a
        # workflow saved without one is (`tenancy_for_new_row`).
        if organization_id is None:
            organization_id, team_id_restriction = await tenancy_for_new_row(
                user_id, None
            )
        # First verify the agent graph belongs to this user, and to exactly the
        # organization and team the submission is made in, as stored: a personal
        # organization's graphs are in its default team.
        _, team_id_restriction = await canonical_personal_scope(
            organization_id, team_id_restriction
        )
        graph_where: prisma.types.AgentGraphWhereInput = {
            "id": graph_id,
            "version": graph_version,
            "userId": user_id,
            "organizationId": organization_id,
            "teamId": team_id_restriction,
        }
        graph = await prisma.models.AgentGraph.prisma().find_first(
            where=graph_where,
            include={
                **AGENT_GRAPH_INCLUDE,
                "User": {"include": {"Profile": True}},
            },
        )

        if not graph:
            logger.warning(
                f"Agent graph {graph_id} v{graph_version} not found for user {user_id}"
            )
            # Provide more user-friendly error message when graph_id is empty
            if not graph_id or graph_id.strip() == "":
                raise ValueError(
                    "No workflow selected. "
                    "Please select a workflow before submitting to the store."
                )
            else:
                raise NotFoundError(
                    f"Workflow #{graph_id} v{graph_version} not found "
                    f"for this user (#{user_id})"
                )
        # The workflow can live in a team the request doesn't name.
        await require_role_where_resource_lives(
            user_id,
            graph.organizationId,
            graph.teamId,
            OrgAction.PUBLISH_TO_STORE,
            TeamAction.PUBLISH_AGENTS,
        )

        if not graph.User or not graph.User.Profile:
            logger.warning(f"User #{user_id} does not have a Profile")
            raise PreconditionFailed(
                "User must create a Marketplace Profile before submitting a workflow"
            )

        if foreign_refs := await foreign_sub_graph_refs(graph):
            raise PreconditionFailed(
                "This workflow runs sub-workflows that are neither yours nor "
                f"published in the Marketplace: {_format_graph_refs(foreign_refs)}. "
                "Remove them before submitting it."
            )
        sub_graphs = await _get_exact_store_subgraphs(graph)
        expected_graphs = {
            (candidate.id, candidate.version) for candidate in [graph, *sub_graphs]
        }

        async with AsyncExitStack() as stack:
            await stack.enter_async_context(
                agent_graph_attachment_barriers(
                    {candidate_id for candidate_id, _ in expected_graphs}
                )
            )
            for candidate in sorted(
                [graph, *sub_graphs],
                key=lambda current: (current.id, current.version),
            ):
                allowed = await stack.enter_async_context(
                    live_agent_graph_access_barrier(
                        candidate.userId,
                        candidate.organizationId,
                        candidate.teamId,
                        "create",
                        candidate.id,
                        candidate.version,
                    )
                )
                if not allowed:
                    raise NotFoundError(f"Agent #{graph_id} v{graph_version} not found")

            locked_graph = await prisma.models.AgentGraph.prisma().find_first(
                where=graph_where,
                include={
                    **AGENT_GRAPH_INCLUDE,
                    "User": {"include": {"Profile": True}},
                },
            )
            if locked_graph is None:
                raise NotFoundError(f"Agent #{graph_id} v{graph_version} not found")
            locked_sub_graphs = await _get_exact_store_subgraphs(locked_graph)
            locked_graphs = {
                (candidate.id, candidate.version)
                for candidate in [locked_graph, *locked_sub_graphs]
            }
            if locked_graphs != expected_graphs:
                raise NotFoundError("Agent composition changed during submission")
            graph = locked_graph
            tx = await stack.enter_async_context(transaction())
            await _lock_submission_version(tx, graph_id)

            # Take the insert's foreign-key lock before touching the pending version.
            # A concurrent withdrawal also locks the listing before the version.
            listings = await query_raw_with_schema(
                'SELECT * FROM {schema_prefix}"StoreListing" '
                'WHERE "agentGraphId" = $1 FOR KEY SHARE',
                graph_id,
                model=prisma.models.StoreListing,
                client=tx,
            )
            existing_listing = listings[0] if listings else None
            # A listing belongs to its creator: never withdraw or extend another's.
            if existing_listing and not _owns_listing(
                existing_listing, user_id, organization_id
            ):
                raise PreconditionFailed(
                    f"Workflow #{graph_id} is already listed in the Marketplace "
                    "by another creator"
                )

            versions = prisma.models.StoreListingVersion.prisma(tx)
            next_version = 1
            if existing_listing:
                keep_description = not description.strip()
                # Newest first. Superseded versions still occupy their number in
                # the unique index, so the newest numbers the new one; only a
                # blank update reads the rest.
                history = await VersionHistoryRow.prisma(tx).find_many(
                    where={"storeListingId": existing_listing.id},
                    order={"version": "desc"},
                    take=None if keep_description else 1,
                )
                if history:
                    next_version = history[0].version + 1
                # A blank description keeps the live version's, or else the
                # newest one that no review rejected.
                if keep_description:
                    description = kept_description(
                        history, existing_listing.activeVersionId, description
                    )
                await versions.update_many(
                    where={
                        "storeListingId": existing_listing.id,
                        "submissionStatus": prisma.enums.SubmissionStatus.PENDING,
                        "isDeleted": False,
                    },
                    data={"isDeleted": True},
                )

            new_submission = await versions.create(
                data={
                    "AgentGraph": {
                        "connect": {
                            "graphVersionId": {
                                "id": graph_id,
                                "version": graph_version,
                            }
                        }
                    },
                    "name": name,
                    "version": next_version,
                    "videoUrl": video_url,
                    "agentOutputDemoUrl": agent_output_demo_url,
                    "imageUrls": image_urls,
                    "description": description,
                    "instructions": instructions,
                    "categories": categories,
                    "subHeading": sub_heading,
                    "submissionStatus": prisma.enums.SubmissionStatus.PENDING,
                    "submittedAt": datetime.now(tz=timezone.utc),
                    "changesSummary": changes_summary,
                    "recommendedScheduleCron": recommended_schedule_cron,
                    "organizationId": graph.organizationId,
                    "teamId": graph.teamId,
                    "StoreListing": {
                        "connect_or_create": {
                            "where": {"agentGraphId": graph_id},
                            "create": {
                                "slug": slug,
                                "agentGraphId": graph_id,
                                "OwningUser": {"connect": {"id": user_id}},
                                "CreatorProfile": {"connect": {"userId": user_id}},
                                # Relation-connect, NOT the raw owningOrgId
                                # scalar: this nested create uses checked
                                # (relation) input syntax, and Prisma
                                # rejects the whole create when a raw FK
                                # field is mixed in ("Field does not exist
                                # in enclosing type").
                                "OwningOrg": {"connect": {"id": organization_id}},
                            },
                        }
                    },
                },
                include={"StoreListing": True},
            )

        if not new_submission:
            raise DatabaseError("Failed to create store listing version")

        logger.debug(f"Created store listing for agent {graph_id}")
        return store_model.StoreSubmission.from_listing_version(new_submission)
    except prisma.errors.UniqueViolationError as exc:
        # Attempt to check if the error was due to the slug field being unique
        error_str = str(exc)
        if "slug" in error_str.lower():
            logger.debug(f"Slug '{slug}' is already in use by graph #{graph_id}")
            raise store_exceptions.SlugAlreadyInUseError(
                f"The slug '{slug}' is already in use by another of your workflows "
                "or by a workflow in this organization. Please choose a different slug."
            ) from exc
        else:
            # Reraise as a generic database error for other unique violations
            raise DatabaseError(
                f"Unique constraint violated (not slug): {error_str}"
            ) from exc
    except (
        NotFoundError,
        store_exceptions.ListingExistsError,
    ):
        raise
    except prisma.errors.PrismaError as e:
        logger.error(f"Database error creating store submission: {e}")
        raise DatabaseError("Failed to create store submission") from e


async def edit_store_submission(
    user_id: str,
    store_listing_version_id: str,
    name: str,
    sub_heading: str,
    video_url: str | None = None,
    agent_output_demo_url: str | None = None,
    image_urls: list[str] = [],
    description: str = "",
    categories: list[str] = [],
    changes_summary: str | None = "Update submission",
    recommended_schedule_cron: str | None = None,
    instructions: str | None = None,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
) -> store_model.StoreSubmission:
    """
    Edit an existing store listing submission.

    Args:
        user_id: ID of the authenticated user editing the submission
        store_listing_version_id: ID of the store listing version to edit
        name: Name of the agent
        video_url: Optional URL to video demo
        image_urls: List of image URLs for the listing
        description: Description of the agent
        sub_heading: Short CTA line shown under the agent name
        categories: List of categories for the agent
        changes_summary: Summary of changes made in this submission

    Returns:
        StoreSubmission: The updated store submission

    Raises:
        SubmissionNotFoundError: If the submission is not found
        UnauthorizedError: If the user doesn't own the submission
        InvalidOperationError: If trying to edit a submission that can't be edited
    """
    try:
        # Get the current version and verify ownership
        current_version = await prisma.models.StoreListingVersion.prisma().find_first(
            where=prisma.types.StoreListingVersionWhereInput(
                id=store_listing_version_id
            ),
            include={"StoreListing": True, "AgentGraph": True},
        )

        if not current_version:
            raise store_exceptions.SubmissionNotFoundError(
                f"Store listing version not found: {store_listing_version_id}"
            )

        listing = current_version.StoreListing
        if not listing or not _is_own_listing(listing, user_id, organization_id):
            raise store_exceptions.UnauthorizedError(
                f"User {user_id} does not own submission {store_listing_version_id}"
            )
        graph = current_version.AgentGraph
        if graph is None or (
            team_id_restriction is not None and graph.teamId != team_id_restriction
        ):
            raise store_exceptions.UnauthorizedError(
                f"User {user_id} does not own submission {store_listing_version_id}"
            )

        async with live_agent_graph_access_barrier(
            user_id,
            graph.organizationId,
            graph.teamId,
            "create",
            graph.id,
            graph.version,
        ) as allowed:
            if not allowed:
                raise store_exceptions.UnauthorizedError(
                    f"User {user_id} does not own submission {store_listing_version_id}"
                )

            async with transaction() as tx:
                if not await _lock_store_row(
                    tx, "StoreListingVersion", store_listing_version_id
                ):
                    raise store_exceptions.SubmissionNotFoundError(
                        f"Store listing version not found: {store_listing_version_id}"
                    )
                current_version = await prisma.models.StoreListingVersion.prisma(
                    tx
                ).find_first(
                    where={"id": store_listing_version_id},
                    include={"StoreListing": True, "AgentGraph": True},
                )
                if (
                    current_version is None
                    or current_version.StoreListing is None
                    or current_version.StoreListing.owningUserId != user_id
                    or (
                        organization_id is not None
                        and current_version.StoreListing.owningOrgId
                        not in (
                            None,
                            organization_id,
                        )
                    )
                    or current_version.AgentGraph is None
                    or current_version.agentGraphId != graph.id
                    or current_version.agentGraphVersion != graph.version
                    or current_version.AgentGraph.userId != user_id
                    or current_version.AgentGraph.organizationId != graph.organizationId
                    or current_version.AgentGraph.teamId != graph.teamId
                ):
                    raise store_exceptions.UnauthorizedError(
                        f"User {user_id} does not own submission "
                        f"{store_listing_version_id}"
                    )

                if (
                    current_version.submissionStatus
                    != prisma.enums.SubmissionStatus.PENDING
                ):
                    display_status = prisma.enums.SubmissionStatus(
                        current_version.submissionStatus
                    ).value.lower()
                    raise store_exceptions.InvalidOperationError(
                        f"Cannot edit a {display_status} submission. "
                        "Only pending submissions can be edited."
                    )

                updated_count = await prisma.models.StoreListingVersion.prisma(
                    tx
                ).update_many(
                    where={
                        "id": store_listing_version_id,
                        "submissionStatus": prisma.enums.SubmissionStatus.PENDING,
                    },
                    data=prisma.types.StoreListingVersionUpdateManyMutationInput(
                        name=name,
                        videoUrl=video_url,
                        agentOutputDemoUrl=agent_output_demo_url,
                        imageUrls=image_urls,
                        description=description,
                        categories=categories,
                        subHeading=sub_heading,
                        changesSummary=changes_summary,
                        recommendedScheduleCron=recommended_schedule_cron,
                        instructions=instructions,
                    ),
                )
                if updated_count != 1:
                    raise store_exceptions.InvalidOperationError(
                        "Only pending submissions can be edited"
                    )
                updated_version = await prisma.models.StoreListingVersion.prisma(
                    tx
                ).find_unique(
                    where={"id": store_listing_version_id},
                    include={"StoreListing": True},
                )
                if updated_version is None:
                    raise DatabaseError("Failed to update store listing version")

            logger.debug(
                f"Updated existing listing version {store_listing_version_id} "
                f"for graph {current_version.agentGraphId}"
            )

            return store_model.StoreSubmission.from_listing_version(updated_version)

    except (
        store_exceptions.SubmissionNotFoundError,
        store_exceptions.UnauthorizedError,
        NotFoundError,
        store_exceptions.ListingExistsError,
        store_exceptions.InvalidOperationError,
    ):
        raise
    except prisma.errors.PrismaError as e:
        logger.error(f"Database error editing store submission: {e}")
        raise DatabaseError("Failed to edit store submission") from e


async def create_store_review(
    user_id: str,
    username: str,
    agent_name: str,
    store_listing_version_id: str,
    score: int,
    comments: str | None = None,
) -> store_model.StoreReview:
    """Create a review for a store listing as a user to detail their experience"""
    try:
        public_version_where = {
            "id": store_listing_version_id,
            "submissionStatus": prisma.enums.SubmissionStatus.APPROVED,
            "isAvailable": True,
            "isDeleted": False,
            "StoreListing": {
                "is": {
                    "slug": agent_name,
                    "isDeleted": False,
                    "hasApprovedVersion": True,
                    "activeVersionId": store_listing_version_id,
                    "CreatorProfile": {"is": {"username": username}},
                }
            },
        }
        async with transaction() as tx:
            if not await _lock_store_row(
                tx, "StoreListingVersion", store_listing_version_id
            ):
                raise NotFoundError(f"Agent {username}/{agent_name} not found")
            candidate = await prisma.models.StoreListingVersion.prisma(tx).find_unique(
                where={"id": store_listing_version_id}
            )
            if candidate is None:
                raise NotFoundError(f"Agent {username}/{agent_name} not found")
            if not await _lock_store_row(tx, "StoreListing", candidate.storeListingId):
                raise NotFoundError(f"Agent {username}/{agent_name} not found")
            listing = await prisma.models.StoreListing.prisma(tx).find_unique(
                where={"id": candidate.storeListingId}
            )
            if listing is None:
                raise NotFoundError(f"Agent {username}/{agent_name} not found")
            profile = await prisma.models.Profile.prisma(tx).find_unique(
                where={"userId": listing.owningUserId}
            )
            if profile is None or not await _lock_store_row(tx, "Profile", profile.id):
                raise NotFoundError(f"Agent {username}/{agent_name} not found")
            current = await prisma.models.StoreListingVersion.prisma(tx).find_first(
                where=public_version_where
            )
            if current is None:
                raise NotFoundError(f"Agent {username}/{agent_name} not found")

            data = prisma.types.StoreListingReviewUpsertInput(
                update=prisma.types.StoreListingReviewUpdateInput(
                    score=score,
                    comments=comments,
                ),
                create=prisma.types.StoreListingReviewCreateInput(
                    reviewByUserId=user_id,
                    storeListingVersionId=store_listing_version_id,
                    score=score,
                    comments=comments,
                ),
            )
            review = await prisma.models.StoreListingReview.prisma(tx).upsert(
                where={
                    "storeListingVersionId_reviewByUserId": {
                        "storeListingVersionId": store_listing_version_id,
                        "reviewByUserId": user_id,
                    }
                },
                data=data,
            )

        return store_model.StoreReview(
            score=review.score,
            comments=review.comments,
        )

    except NotFoundError:
        raise
    except prisma.errors.PrismaError as e:
        logger.error(f"Database error creating store review: {e}")
        raise DatabaseError("Failed to create store review") from e


async def get_user_profile(
    user_id: str,
) -> store_model.ProfileDetails | None:
    logger.debug(f"Getting user profile for {user_id}")

    try:
        profile = await prisma.models.Profile.prisma().find_first(
            where={"userId": user_id}
        )

        if not profile:
            return None
        return store_model.ProfileDetails.from_db(profile)
    except Exception as e:
        logger.error(f"Error getting user profile: {e}")
        raise DatabaseError("Failed to get user profile") from e


async def get_or_create_user_profile(
    user_id: str,
) -> store_model.ProfileDetails | None:
    """The user's profile, creating their default one if they have none yet.

    A brand-new user's first page asks for it as soon as the session exists,
    which can be before account setup (``POST /auth/user``) has created it.
    None only for an id with no platform user, or if no free handle was found.
    """
    profile = await get_user_profile(user_id)
    if profile is not None:
        return profile
    await ensure_user_profile(user_id)
    return await get_user_profile(user_id)


async def update_profile(
    user_id: str, profile: store_model.ProfileUpdateRequest
) -> store_model.ProfileDetails:
    """
    Apply a partial update to the user's store profile, creating it if missing.

    Only the fields explicitly set on ``profile`` are written; omitted fields
    are left untouched. ``avatar_url=None`` clears the avatar, ``None`` for any
    other field is rejected because the column is required. Creating a profile
    needs at least ``username``, ``name`` and ``description``.

    Raises:
        ValueError: If a field value is invalid or too few are given to create.
        ConflictError: If the username belongs to another user.
        DatabaseError: If there's an issue updating or creating the profile.
    """
    logger.info(f"Updating profile for user {user_id} with data: {profile}")
    update_data = _normalize_profile_fields(profile)
    try:
        existing_profile = await prisma.models.Profile.prisma().find_first(
            where={"userId": user_id}
        )
        if not existing_profile:
            # No Profile yet (e.g. a user whose auto-creation never ran). This
            # endpoint is the user's self-service path to a marketplace
            # profile, so create one from the submitted data instead of
            # failing — otherwise the user is left with no way to publish.
            missing = [
                field
                for field in ("username", "name", "description")
                if field not in update_data
            ]
            if missing:
                raise ValueError(
                    "Can't create a profile without: " + ", ".join(missing)
                )
            logger.info(
                f"No profile for user {user_id}; creating one from submitted data"
            )
            try:
                created_profile = await prisma.models.Profile.prisma().create(
                    data=prisma.types.ProfileCreateInput(
                        userId=user_id,
                        name=update_data["name"],
                        username=update_data["username"],
                        description=update_data["description"],
                        links=update_data.get("links", []),
                        avatarUrl=update_data.get("avatarUrl"),
                    )
                )
                return store_model.ProfileDetails.from_db(created_profile)
            except prisma.errors.UniqueViolationError as e:
                # A concurrent request (or get_or_create_user) created the
                # Profile first. Re-fetch and fall through to update it with the
                # submitted data rather than failing the save.
                existing_profile = await prisma.models.Profile.prisma().find_first(
                    where={"userId": user_id}
                )
                if not existing_profile:
                    # Not a userId race, so it's the other unique column.
                    raise ConflictError(
                        f"Username '{update_data['username']}' is already taken"
                    ) from e

        if not update_data:
            return store_model.ProfileDetails.from_db(existing_profile)

        logger.debug(f"Updating existing profile for user {user_id}")
        try:
            updated_profile = await prisma.models.Profile.prisma().update(
                where={"id": existing_profile.id},
                data=update_data,
            )
        except prisma.errors.UniqueViolationError as e:
            raise ConflictError(
                f"Username '{update_data.get('username')}' is already taken"
            ) from e
        if updated_profile is None:
            logger.error(f"Failed to update profile for user {user_id}")
            raise DatabaseError("Failed to update profile")

        if profile.avatar_url is not None:
            updated_profile = await _publish_live_creator_avatar(
                user_id, updated_profile
            )

        return store_model.ProfileDetails.from_db(updated_profile)

    except prisma.errors.PrismaError as e:
        logger.error(f"Database error updating profile: {e}")
        raise DatabaseError("Failed to update profile") from e


def _normalize_profile_fields(
    profile: store_model.ProfileUpdateRequest,
) -> prisma.types.ProfileUpdateInput:
    """Trim and sanitize the fields the client set; omitted fields are left out.

    ``avatar_url`` is the only nullable column, so ``None`` clears it. For every
    other field ``None`` is rejected rather than silently ignored.
    """
    provided = profile.model_fields_set
    data: prisma.types.ProfileUpdateInput = {}
    if "name" in provided:
        if not profile.name or not profile.name.strip():
            raise ValueError("name can't be empty")
        data["name"] = profile.name.strip()
    if "username" in provided:
        # Only letters, numbers and hyphens are allowed in a username
        username = "".join(
            c if c.isalpha() or c == "-" or c.isnumeric() else ""
            for c in profile.username or ""
        ).lower()
        if not username.strip("-"):
            raise ValueError("username must contain at least one letter or digit")
        data["username"] = username
    if "description" in provided:
        if profile.description is None:
            raise ValueError('description can\'t be null; send "" to clear it')
        data["description"] = profile.description.strip()
    if "links" in provided:
        if profile.links is None:
            raise ValueError("links can't be null; send [] to clear them")
        data["links"] = [link for _link in profile.links if (link := _link.strip())]
    if "avatar_url" in provided:
        data["avatarUrl"] = (profile.avatar_url or "").strip() or None
    return data


async def get_my_agents(
    user_id: str,
    page: int = 1,
    page_size: int = 20,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
    sort_by: store_model.MyAgentsSortBy = store_model.MyAgentsSortBy.MOST_RECENT,
    search_query: str | None = None,
) -> store_model.MyUnpublishedAgentsResponse:
    """Get the agents for the authenticated user"""
    logger.debug(
        "Getting my agents for user %s, page=%s, sort_by=%s, search_query=%r",
        user_id,
        page,
        sort_by.value,
        search_query,
    )

    # Outside the try below, so a NUL in the query is a 400, not a DatabaseError.
    normalized_query = escape_like((search_query or "").strip())
    try:
        agent_graph_filter: prisma.types.AgentGraphWhereInput = {
            "StoreListingVersions": {
                "none": {
                    "isAvailable": True,
                    "isDeleted": False,
                    "StoreListing": {"is": {"isDeleted": False}},
                }
            }
        }

        if normalized_query:
            agent_graph_filter["OR"] = [
                {"name": {"contains": normalized_query, "mode": "insensitive"}},
                {
                    "description": {
                        "contains": normalized_query,
                        "mode": "insensitive",
                    }
                },
            ]

        search_filter: prisma.types.LibraryAgentWhereInput = {
            "userId": user_id,
            # Filter for unpublished agents only:
            "AgentGraph": {"is": agent_graph_filter},
            "isArchived": False,
            "isDeleted": False,
        }
        if organization_id is not None:
            search_filter["organizationId"] = organization_id
            if team_id_restriction is not None:
                search_filter["teamId"] = team_id_restriction
            else:
                team_ids = await get_user_team_ids(user_id, organization_id)
                search_filter["OR"] = [
                    {"teamId": None},
                    {"teamId": {"in": team_ids}},
                ]

        if sort_by == store_model.MyAgentsSortBy.NAME:
            order: list = [
                {"AgentGraph": {"name": "asc"}},
                {"updatedAt": "desc"},
            ]
        else:
            order = [{"updatedAt": "desc"}]

        library_agents, total = await asyncio.gather(
            prisma.models.LibraryAgent.prisma().find_many(
                where=search_filter,
                order=order,
                skip=(page - 1) * page_size,
                take=page_size,
                include={"AgentGraph": True},
            ),
            prisma.models.LibraryAgent.prisma().count(where=search_filter),
        )
        total_pages = (total + page_size - 1) // page_size

        my_agents = [
            store_model.MyUnpublishedAgent(
                graph_id=graph.id,
                graph_version=graph.version,
                agent_name=graph.name or "",
                last_edited=graph.updatedAt or graph.createdAt,
                description=graph.description or "",
                agent_image=library_agent.imageUrl,
                recommended_schedule_cron=graph.recommendedScheduleCron,
                organization_id=library_agent.organizationId,
                team_id=library_agent.teamId,
            )
            for library_agent in library_agents
            if (graph := library_agent.AgentGraph)
        ]

        return store_model.MyUnpublishedAgentsResponse(
            agents=my_agents,
            pagination=store_model.Pagination(
                current_page=page,
                total_items=total,
                total_pages=total_pages,
                page_size=page_size,
            ),
        )
    except Exception as e:
        logger.error(f"Error getting my agents: {e}")
        raise DatabaseError("Failed to fetch my workflows") from e


async def get_agent(store_listing_version_id: str) -> GraphModel:
    """Get the graph behind a store listing version, for public download.

    Unauthenticated endpoint: the installable-listing check below *is* the
    authorization, and the graph is read in the same query, so no graph
    access check (which would deny) runs and the two cannot drift apart.
    """
    slv = await prisma.models.StoreListingVersion.prisma().find_first(
        where={
            "id": store_listing_version_id,
            **installable_store_version_where(),
        },
        include={"AgentGraph": {"include": AGENT_GRAPH_INCLUDE}},
    )

    if not slv or not slv.AgentGraph:
        raise NotFoundError(
            f"Store listing version {store_listing_version_id} not found"
        )
    graph = GraphModel.from_db(
        slv.AgentGraph,
        for_export=True,
        sub_graphs=await get_sub_graphs(slv.AgentGraph),
    )

    graph.clear_auto_credentials()
    return graph


#####################################################
################## ADMIN FUNCTIONS ##################
#####################################################


async def review_store_submission(
    store_listing_version_id: str,
    is_approved: bool,
    external_comments: str,
    internal_comments: str,
    reviewer_id: str,
    *,
    notify_creator: bool = True,
) -> store_model.StoreSubmissionAdminView:
    """Review a store listing submission as an admin.

    ``notify_creator=False`` records the verdict without queueing the creator's
    verdict email, for listings whose creator is synthetic (the preview seed).
    """
    try:
        async with _stable_review_graphs(
            store_listing_version_id, require_publishable_composition=is_approved
        ) as (submission, sub_graphs):
            assert submission.AgentGraph is not None
            creator_user_id = submission.AgentGraph.userId
            if is_approved and submission.isDeleted:
                raise ConflictError(
                    "This submission has been superseded. Review its replacement instead."
                )
            reviewed_submission, reactivated_id = await _record_submission_review(
                submission,
                submission.AgentGraph,
                sub_graphs,
                is_approved=is_approved,
                external_comments=external_comments,
                internal_comments=internal_comments,
                reviewer_id=reviewer_id,
            )

        if is_approved:
            reviewed_submission = await _publish_approved_media(reviewed_submission)
        elif reactivated_id and public_media.publishing_enabled():
            await _publish_reactivated_media(reactivated_id)

        if notify_creator:
            try:
                await _send_submission_review_notification(
                    creator_user_id,
                    is_approved,
                    external_comments,
                    reviewed_submission,
                )
            except Exception as e:
                logger.error(f"Failed to send email notification for agent review: {e}")
                # Don't fail the review process if email sending fails

        return store_model.StoreSubmissionAdminView.from_listing_version(
            reviewed_submission
        )

    except (NotFoundError, PreconditionFailed, ConflictError, SubGraphsTooLargeError):
        # Each has a global handler; wrapping one in a DatabaseError would answer
        # 500 instead and log a second event.
        raise
    except Exception as e:
        logger.error(f"Could not create store submission review: {e}")
        raise DatabaseError("Failed to create store submission review") from e


async def _record_submission_review(
    submission: prisma.models.StoreListingVersion,
    root_graph: prisma.models.AgentGraph,
    sub_graphs: list[prisma.models.AgentGraph],
    *,
    is_approved: bool,
    external_comments: str,
    internal_comments: str,
    reviewer_id: str,
) -> tuple[prisma.models.StoreListingVersion, str | None]:
    reactivated_id = None
    async with transaction() as tx:
        if is_approved:
            # Direct and parent reviews may write the same listings. Include the
            # review target in the order in which dependencies are approved.
            for graph in sorted([root_graph, *sub_graphs], key=lambda graph: graph.id):
                if graph.id == submission.agentGraphId:
                    await _approve_direct_submission(tx, submission)
                else:
                    await _approve_sub_agent(
                        tx,
                        graph,
                        submission.name,
                        submission.agentGraphVersion,
                        root_graph.userId,
                    )

        else:
            reactivated_id = await withdraw_store_version(tx, submission)

        await _ensure_reviewed_content_unchanged(tx, submission)

        reviewed_submission = await prisma.models.StoreListingVersion.prisma(tx).update(
            where={"id": submission.id},
            data={
                "submissionStatus": (
                    prisma.enums.SubmissionStatus.APPROVED
                    if is_approved
                    else prisma.enums.SubmissionStatus.REJECTED
                ),
                "reviewedAt": datetime.now(tz=timezone.utc),
                "Reviewer": {"connect": {"id": reviewer_id}},
                "reviewComments": external_comments,
                "internalComments": internal_comments,
            },
            include={"StoreListing": True, "Reviewer": True},
        )
        if not reviewed_submission:
            raise DatabaseError(
                f"Failed to update store listing version {submission.id}"
            )
    return reviewed_submission, reactivated_id


async def _ensure_reviewed_content_unchanged(
    tx: prisma.Prisma, submission: prisma.models.StoreListingVersion
) -> None:
    # Approval and rejection already hold this lock. Reacquire it here so
    # the comparison stays under lock even if a caller changes.
    await lock_review_target(tx, submission.id)
    if not await prisma.models.StoreListingVersion.prisma(tx).count(
        where={
            "id": submission.id,
            "name": submission.name,
            "subHeading": submission.subHeading,
            "description": submission.description,
            "changesSummary": submission.changesSummary,
            "instructions": submission.instructions,
            "categories": {"equals": submission.categories},
            "imageUrls": {"equals": submission.imageUrls},
            "videoUrl": submission.videoUrl,
            "agentOutputDemoUrl": submission.agentOutputDemoUrl,
            "recommendedScheduleCron": submission.recommendedScheduleCron,
        }
    ):
        raise ConflictError(_CHANGED_DURING_REVIEW)


_CHANGED_DURING_REVIEW = (
    "This submission changed during review. Refresh the listing before reviewing it."
)


def _reviewed_content(submission: prisma.models.StoreListingVersion) -> tuple:
    """The fields an edit can write, as `_ensure_reviewed_content_unchanged`
    compares them."""
    return (
        submission.name,
        submission.subHeading,
        submission.description,
        submission.changesSummary,
        submission.instructions,
        submission.categories,
        submission.imageUrls,
        submission.videoUrl,
        submission.agentOutputDemoUrl,
        submission.recommendedScheduleCron,
    )


async def _approve_direct_submission(
    tx: prisma.Prisma, submission: prisma.models.StoreListingVersion
) -> None:
    # Update the AgentGraph with store listing data
    await prisma.models.AgentGraph.prisma(tx).update(
        where={
            "graphVersionId": {
                "id": submission.agentGraphId,
                "version": submission.agentGraphVersion,
            }
        },
        data={
            "name": submission.name,
            "description": submission.description,
            "recommendedScheduleCron": normalize_recommended_schedule(
                submission.recommendedScheduleCron
            ),
            "instructions": submission.instructions,
        },
    )

    # Generate embedding for approved listing (best-effort)
    try:
        await ensure_embedding(
            version_id=submission.id,
            name=submission.name,
            description=submission.description,
            sub_heading=submission.subHeading,
            categories=submission.categories,
            tx=tx,
        )
    except Exception as emb_err:
        logger.warning(
            f"Could not generate embedding for listing {submission.id}: {emb_err}"
        )

    target = await lock_review_target(tx, submission.id)
    if target.is_deleted:
        raise ConflictError(
            "This submission was replaced or removed. "
            "Refresh the listing before approving it."
        )
    await prisma.models.StoreListing.prisma(tx).update(
        where={"id": submission.storeListingId},
        data={
            "hasApprovedVersion": True,
            "ActiveVersion": {"connect": {"id": submission.id}},
        },
    )


async def _publish_approved_media(
    version: prisma.models.StoreListingVersion,
    *,
    reactivation_filter: prisma.types.StoreListingVersionWhereInput | None = None,
) -> prisma.models.StoreListingVersion:
    """
    Copy an approved version's media and its creator's avatar to the public site
    media bucket, and point the rows at the copies. Never fails the review. The
    profile and the version are written separately on purpose: each copy is
    valid on its own, so a failed version write keeps the published avatar.

    On reactivation, the eligibility read authorizes the copy. The URL update
    succeeds only while the version remains eligible and its source URLs match.
    A successful approval returns the updated row. A successful reactivation
    returns a copy with the published URLs. An unchanged version is returned as-is.
    """
    if not public_media.publishing_enabled():
        return version
    try:
        assert version.StoreListing is not None
        owner_id = version.StoreListing.owningUserId
        await publish_creator_avatar(owner_id)
        owner_ids = await _listing_media_owner_ids(version.StoreListing)
        versions = prisma.models.StoreListingVersion.prisma()
        if reactivation_filter is not None and not await versions.count(
            where=reactivation_filter
        ):
            return version
        published = await public_media.publish_urls(
            [*version.imageUrls, version.videoUrl, version.agentOutputDemoUrl],
            owner_ids,
        )

        media_update = _published_media_update(version, published)
        if not media_update:
            return version

        if reactivation_filter is not None:
            if await versions.update_many(where=reactivation_filter, data=media_update):
                return version.model_copy(update=dict(media_update))
            return version
        updated = await versions.update(
            where={"id": version.id},
            data=media_update,
            include={"StoreListing": True, "Reviewer": True},
        )
        return updated or version
    except Exception:
        logger.exception(
            f"Failed to publish media of store listing version {version.id}"
        )
        return version


async def _publish_reactivated_media(version_id: str) -> None:
    """Publish the media of a version that became active again. Never raises."""
    try:
        version = await prisma.models.StoreListingVersion.prisma().find_unique(
            where={"id": version_id}, include={"StoreListing": True}
        )
    except Exception:
        logger.exception(f"Failed to load store listing version {version_id}")
        return
    if version and version.submissionStatus == prisma.enums.SubmissionStatus.APPROVED:
        await _publish_approved_media(
            version,
            reactivation_filter={
                **installable_store_version_where(),
                "id": version.id,
                "imageUrls": {"equals": version.imageUrls},
                "videoUrl": version.videoUrl,
                "agentOutputDemoUrl": version.agentOutputDemoUrl,
            },
        )


def _published_media_update(
    version: prisma.models.StoreListingVersion, published: dict[str, str]
) -> prisma.types.StoreListingVersionUpdateInput:
    """The version's media columns rewritten to their published URLs."""
    media_update: prisma.types.StoreListingVersionUpdateInput = {}
    if any(url in published for url in version.imageUrls):
        media_update["imageUrls"] = [
            published.get(url, url) for url in version.imageUrls
        ]
    if version.videoUrl in published:
        media_update["videoUrl"] = published[version.videoUrl]
    if version.agentOutputDemoUrl in published:
        media_update["agentOutputDemoUrl"] = published[version.agentOutputDemoUrl]
    return media_update


async def _listing_media_owner_ids(listing: prisma.models.StoreListing) -> set[str]:
    """
    Users whose uploads a listing may publish: its owner and, for an org listing,
    the org's active members, who can edit it and upload under their own path.
    """
    owner_ids = {listing.owningUserId}
    if listing.owningOrgId:
        members = await prisma.models.OrgMember.prisma().find_many(
            where={
                "orgId": listing.owningOrgId,
                "status": prisma.enums.OrgMemberStatus.ACTIVE,
            }
        )
        owner_ids.update(member.userId for member in members)
    return owner_ids


async def publish_creator_avatar(user_id: str) -> None:
    """Publish the avatar of a creator who has just gained a public listing."""
    if not public_media.publishing_enabled():
        return
    try:
        profile = await prisma.models.Profile.prisma().find_unique(
            where={"userId": user_id}
        )
    except Exception:
        logger.exception(f"Failed to load the profile of user {user_id}")
        return
    if profile:
        await _publish_live_creator_avatar(user_id, profile)


async def _has_public_listing(user_id: str) -> bool:
    """Whether the marketplace shows this user as a creator to anyone."""
    store_listing = await prisma.models.StoreListing.prisma().find_first(
        where={
            "owningUserId": user_id,
            "isDeleted": False,
            "hasApprovedVersion": True,
        }
    )
    if store_listing:
        return True
    skill_listing = await prisma.models.SkillListing.prisma().find_first(
        where={
            "owningUserId": user_id,
            "isDeleted": False,
            "hasApprovedVersion": True,
            "ActiveVersion": {
                "is": {
                    "submissionStatus": prisma.enums.SubmissionStatus.APPROVED,
                    "isDeleted": False,
                    "isAvailable": True,
                }
            },
        }
    )
    return skill_listing is not None


async def _publish_live_creator_avatar(
    user_id: str, profile: prisma.models.Profile
) -> prisma.models.Profile:
    """
    Copy the avatar of a creator with a public listing to the public site media
    bucket and point the profile at the copy. Only writes while the profile
    still holds the avatar it copied. Never fails the caller.
    """
    if not profile.avatarUrl or not public_media.publishing_enabled():
        return profile
    try:
        if not await _has_public_listing(user_id):
            return profile

        published = await public_media.publish_urls([profile.avatarUrl], [user_id])
        if profile.avatarUrl not in published:
            return profile
        await prisma.models.Profile.prisma().update_many(
            where={"id": profile.id, "avatarUrl": profile.avatarUrl},
            data={"avatarUrl": published[profile.avatarUrl]},
        )
        updated = await prisma.models.Profile.prisma().find_unique(
            where={"id": profile.id}
        )
        return updated or profile
    except Exception:
        logger.exception(f"Failed to publish avatar of user {user_id}")
        return profile


async def _sub_agent_listing(
    tx: prisma.Prisma, sub_graph: prisma.models.AgentGraph, user_id: str
) -> tuple[prisma.models.StoreListing | None, list[prisma.models.StoreListingVersion]]:
    listing = await prisma.models.StoreListing.prisma(tx).find_first(
        where={"agentGraphId": sub_graph.id, "isDeleted": False},
        include={"Versions": True},
    )
    if not listing:
        return None, []
    if not _owns_listing(listing, user_id, None):
        raise PreconditionFailed(
            f"Sub-workflow #{sub_graph.id} is listed in the Marketplace by "
            "another creator; it cannot be approved as part of this workflow"
        )
    return listing, [
        v
        for v in listing.Versions or []
        if not v.isDeleted
        and v.agentGraphId == sub_graph.id
        and v.agentGraphVersion == sub_graph.version
    ]


async def _approve_sub_agent(
    tx,
    sub_graph: prisma.models.AgentGraph,
    main_agent_name: str,
    main_agent_graph_version: int,
    main_agent_user_id: str,
) -> None:
    """Approve a single sub-agent by creating/updating store listings as needed.

    A new listing, and each version, goes to the sub-agent's own workflow's
    organization and team, as a listing's tenancy must match its graph's.
    """
    heading = f"Sub-agent of {main_agent_name} v{main_agent_graph_version}"

    listing, matching_versions = await _sub_agent_listing(
        tx, sub_graph, main_agent_user_id
    )
    # Only the original match can be approved here. A submission that
    # arrives while we wait can satisfy the dependency if already approved,
    # but its standalone listing was never part of this review.
    #
    # Which submissions count as "arrived while waiting" depends on when they
    # committed relative to this read, so the resulting 409 only asks the
    # reviewer to refresh. A retry reads them as already present: an exact
    # match is then approved like any pending match found before the review,
    # and a different revision no longer blocks the hidden approval.
    original_match = matching_versions[0] if matching_versions else None
    seen_versions: set[str] = set()
    if original_match is None:
        if listing:
            seen_versions = {v.id for v in listing.Versions or []}
        await _lock_submission_version(tx, sub_graph.id)
        listing, matching_versions = await _sub_agent_listing(
            tx, sub_graph, main_agent_user_id
        )

    # Early return: Create new listing if none exists
    if not listing:
        await prisma.models.StoreListing.prisma(tx).create(
            data=prisma.types.StoreListingCreateInput(
                slug=f"sub-agent-{sub_graph.id[:8]}",
                agentGraphId=sub_graph.id,
                owningUserId=main_agent_user_id,
                owningOrgId=sub_graph.organizationId,
                hasApprovedVersion=True,
                Versions={
                    "create": [
                        _create_sub_agent_version_data(
                            sub_graph, heading, main_agent_name
                        )
                    ]
                },
            )
        )
        return

    # Several submissions can refer to the same workflow version. Any existing
    # approval satisfies the dependency, including one for a hidden listing.
    if any(
        v.submissionStatus == prisma.enums.SubmissionStatus.APPROVED
        for v in matching_versions
    ):
        return

    if original_match is not None:
        # Parent approval can also approve a previously rejected dependency.
        # Take the listing lock before its version, just as withdrawal does.
        await prisma.models.StoreListing.prisma(tx).update(
            where={"id": listing.id}, data={"hasApprovedVersion": True}
        )
        versions = prisma.models.StoreListingVersion.prisma(tx)
        changed = await versions.update_many(
            where={
                "id": original_match.id,
                "isDeleted": False,
                "submissionStatus": {"not": prisma.enums.SubmissionStatus.APPROVED},
            },
            data={
                "submissionStatus": prisma.enums.SubmissionStatus.APPROVED,
                "reviewedAt": datetime.now(tz=timezone.utc),
            },
        )
        if not changed and not await versions.count(
            where={
                "id": original_match.id,
                "isDeleted": False,
                "submissionStatus": prisma.enums.SubmissionStatus.APPROVED,
            }
        ):
            raise ConflictError(_dependency_changed_during_review(sub_graph))
        return

    if _changed_while_waiting(listing, matching_versions, seen_versions):
        raise ConflictError(_dependency_changed_during_review(sub_graph))

    next_version = max((v.version for v in listing.Versions or []), default=0) + 1
    await prisma.models.StoreListingVersion.prisma(tx).create(
        data={
            **_create_sub_agent_version_data(sub_graph, heading, main_agent_name),
            "version": next_version,
            "storeListingId": listing.id,
        }
    )
    await prisma.models.StoreListing.prisma(tx).update(
        where={"id": listing.id}, data={"hasApprovedVersion": True}
    )


def _changed_while_waiting(
    listing: prisma.models.StoreListing,
    matching_versions: list[prisma.models.StoreListingVersion],
    seen_versions: set[str],
) -> bool:
    """Whether a creator submission arrived while the parent review waited for
    the version lock, so a hidden approval must not be appended over it.

    An exact match that arrived is never approved here, as its standalone
    listing was not part of this review. Any other new, undeleted version
    blocks too, unless it is a hidden approval created for a different parent,
    which only advances the version counter. A version submitted and withdrawn
    during the wait is ignored.
    """
    if matching_versions:
        return True
    return any(
        v.id not in seen_versions
        and not v.isDeleted
        and (
            v.isAvailable
            or v.submissionStatus != prisma.enums.SubmissionStatus.APPROVED
        )
        for v in listing.Versions or []
    )


def _dependency_changed_during_review(sub_graph: prisma.models.AgentGraph) -> str:
    return (
        f"The submission for sub-workflow #{sub_graph.id} v{sub_graph.version} "
        "changed during review. Refresh the listing before retrying the parent "
        "review."
    )


def _owns_listing(
    listing: prisma.models.StoreListing, user_id: str, organization_id: str | None
) -> bool:
    """With an active org, the listing is that org's; without one, the user's
    own."""
    if organization_id is not None:
        return listing.owningOrgId == organization_id
    return listing.owningUserId == user_id


def _is_own_listing(
    listing: prisma.models.StoreListing, user_id: str, organization_id: str | None
) -> bool:
    """Editing or deleting a submission is its submitting user's alone: the
    listing must be theirs, and in the active org when there is one."""
    if listing.owningUserId != user_id:
        return False
    return organization_id is None or listing.owningOrgId == organization_id


def _format_graph_refs(refs: list[tuple[str, int]]) -> str:
    return ", ".join(f"#{graph_id} v{version}" for graph_id, version in refs)


def _create_sub_agent_version_data(
    sub_graph: prisma.models.AgentGraph, heading: str, main_agent_name: str
) -> prisma.types.StoreListingVersionCreateInput:
    """Create store listing version data for a sub-agent"""
    return prisma.types.StoreListingVersionCreateInput(
        agentGraphId=sub_graph.id,
        agentGraphVersion=sub_graph.version,
        organizationId=sub_graph.organizationId,
        teamId=sub_graph.teamId,
        name=sub_graph.name or heading,
        submissionStatus=prisma.enums.SubmissionStatus.APPROVED,
        subHeading=heading,
        description=(
            f"{heading}: {sub_graph.description}" if sub_graph.description else heading
        ),
        changesSummary=f"Auto-approved as sub-agent of {main_agent_name}",
        isAvailable=False,
        submittedAt=datetime.now(tz=timezone.utc),
        imageUrls=[],  # Sub-agents don't need images
        categories=[],  # Sub-agents don't need categories
    )


async def _send_submission_review_notification(
    creator_user_id: str,
    is_approved: bool,
    external_comments: str,
    reviewed_listing_version: prisma.models.StoreListingVersion,
):
    """Send email notification to the agent creator"""
    reviewer = (
        reviewed_listing_version.Reviewer if reviewed_listing_version.Reviewer else None
    )

    base_url = settings.config.frontend_base_url or settings.config.platform_base_url

    reviewer_name = reviewer.name if reviewer and reviewer.name else DEFAULT_ADMIN_NAME
    reviewed_at = reviewed_listing_version.reviewedAt or datetime.now(tz=timezone.utc)
    reviewed_at_label = f"{reviewed_at.day} {reviewed_at.strftime('%b %Y')}"

    if is_approved:
        store_agent = await prisma.models.StoreAgent.prisma().find_first_or_raise(
            where={"listing_version_id": reviewed_listing_version.id}
        )
        store_url = (
            f"{base_url}/marketplace/agent/{store_agent.creator_username}/"
            f"{store_agent.slug}"
        )
        notification_data = VerdictData(
            outcome="approved",
            agent_name=reviewed_listing_version.name,
            version=reviewed_listing_version.version,
            reviewer_name=reviewer_name,
            reviewed_at_label=reviewed_at_label,
            comments=external_comments or "",
            store_url=store_url,
            share_url=store_url,
        )
    else:
        # "Changes requested", not "rejected": the old framing told creators to
        # leave, this one tells them how to get in.
        graph_id = reviewed_listing_version.agentGraphId
        notification_data = VerdictData(
            outcome="changes",
            agent_name=reviewed_listing_version.name,
            version=reviewed_listing_version.version,
            reviewer_name=reviewer_name,
            reviewed_at_label=reviewed_at_label,
            comments=external_comments or "",
            resubmit_url=f"{base_url}{builder_path(graph_id, reviewed_listing_version.agentGraphVersion, reviewed_listing_version.organizationId, reviewed_listing_version.teamId)}",
        )

    notification_event = NotificationEventModel[VerdictData](
        user_id=creator_user_id,
        type=prisma.enums.NotificationType.VERDICT,
        data=notification_data,
        authorization_scopes=[
            NotificationScope(
                organization_id=reviewed_listing_version.organizationId,
                team_id=reviewed_listing_version.teamId,
            )
        ],
        source_store_listing_version_id=reviewed_listing_version.id,
        expected_store_listing_status=reviewed_listing_version.submissionStatus,
        expected_store_listing_reviewed_at=reviewed_listing_version.reviewedAt,
    )

    # Queue the notification for immediate sending
    await queue_notification_async(notification_event)
    logger.info(
        f"Queued {'approved' if is_approved else 'changes-requested'} verdict "
        f"for agent '{reviewed_listing_version.name}' of user #{creator_user_id}"
    )


async def get_verdict_notification_source_graph_id(
    store_listing_version_id: str,
) -> str | None:
    version = await prisma.models.StoreListingVersion.prisma().find_unique(
        where={"id": store_listing_version_id}
    )
    return version.agentGraphId if version is not None else None


async def is_verdict_notification_source_live(
    user_id: str,
    store_listing_version_id: str,
    organization_id: str | None,
    team_id: str | None,
    expected_status: prisma.enums.SubmissionStatus,
    expected_reviewed_at: datetime,
) -> bool:
    version = await prisma.models.StoreListingVersion.prisma().find_unique(
        where={"id": store_listing_version_id},
        include={"StoreListing": True, "AgentGraph": True},
    )
    if version is None or version.isDeleted:
        return False
    listing = version.StoreListing
    graph = version.AgentGraph
    if listing is None or listing.isDeleted or graph is None:
        return False
    return (
        version.organizationId == organization_id
        and version.teamId == team_id
        and version.submissionStatus == expected_status
        and version.reviewedAt == expected_reviewed_at
        and listing.owningUserId == user_id
        and listing.owningOrgId == organization_id
        and graph.userId == user_id
        and graph.organizationId == organization_id
        and graph.teamId == team_id
        and graph.id == version.agentGraphId
        and graph.version == version.agentGraphVersion
    )


async def get_admin_listings_with_versions(
    status: prisma.enums.SubmissionStatus | None = None,
    search_query: str | None = None,
    page: int = 1,
    page_size: int = 20,
) -> store_model.StoreListingsWithVersionsAdminViewResponse:
    """
    Get store listings for admins with all their versions.

    Args:
        status: Filter by submission status (PENDING, APPROVED, REJECTED)
        search_query: Search by name, description, or user email
        page: Page number for pagination
        page_size: Number of items per page

    Returns:
        Paginated listings with their versions
    """
    logger.debug(
        "Getting admin store listings: "
        f"status={status}, search={search_query}, page={page}"
    )

    # Build the where clause for StoreListing
    store_listing_filter: prisma.types.StoreListingWhereInput = {
        "isDeleted": False,
    }
    if status:
        store_listing_filter["Versions"] = {"some": {"submissionStatus": status}}

    if search_query:
        search_query = escape_like(search_query)
        store_listing_filter["OR"] = [
            {"slug": {"contains": search_query, "mode": "insensitive"}},
            {
                "Versions": {
                    "some": {"name": {"contains": search_query, "mode": "insensitive"}}
                }
            },
            {
                "Versions": {
                    "some": {
                        "description": {
                            "contains": search_query,
                            "mode": "insensitive",
                        }
                    }
                }
            },
            {
                "Versions": {
                    "some": {
                        "subHeading": {
                            "contains": search_query,
                            "mode": "insensitive",
                        }
                    }
                }
            },
            # A join, not a prefetch of matching user IDs: every owner whose
            # email matches counts, however many there are.
            {
                "OwningUser": {
                    "is": {"email": {"contains": search_query, "mode": "insensitive"}}
                }
            },
        ]

    # Calculate pagination
    skip = (page - 1) * page_size

    # Create proper Prisma types for the query
    include: prisma.types.StoreListingInclude = {
        "Versions": {
            "order_by": {"version": "desc"},
            "where": {"isDeleted": False},
        },
        "OwningUser": True,
    }

    # Query listings with their versions
    listings = await prisma.models.StoreListing.prisma().find_many(
        where=store_listing_filter,
        skip=skip,
        take=page_size,
        include=include,
        order=[{"createdAt": "desc"}],
    )

    # Get total count for pagination
    total = await prisma.models.StoreListing.prisma().count(where=store_listing_filter)
    total_pages = (total + page_size - 1) // page_size

    # Convert to response models
    listings_with_versions = []
    for listing in listings:
        versions: list[store_model.StoreSubmissionAdminView] = []
        # If we have versions, turn them into StoreSubmissionAdminView models
        for version in listing.Versions or []:
            # .StoreListing is required for StoreSubmission.from_listing_version(v)
            version.StoreListing = listing.model_copy(update={"Versions": None})

            versions.append(
                store_model.StoreSubmissionAdminView.from_listing_version(version)
            )

        # Get the latest version (first in the sorted list)
        latest_version = versions[0] if versions else None

        creator_email = listing.OwningUser.email if listing.OwningUser else None

        listing_with_versions = store_model.StoreListingWithVersionsAdminView(
            listing_id=listing.id,
            slug=listing.slug,
            graph_id=listing.agentGraphId,
            active_listing_version_id=listing.activeVersionId,
            has_approved_version=listing.hasApprovedVersion,
            creator_email=creator_email,
            latest_version=latest_version,
            versions=versions,
        )

        listings_with_versions.append(listing_with_versions)

    logger.debug(f"Found {len(listings_with_versions)} listings for admin")
    return store_model.StoreListingsWithVersionsAdminViewResponse(
        listings=listings_with_versions,
        pagination=store_model.Pagination(
            current_page=page,
            total_items=total,
            total_pages=total_pages,
            page_size=page_size,
        ),
    )


async def get_agent_as_admin(
    user_id: str | None,
    store_listing_version_id: str,
) -> GraphModel:
    """Get agent using the version ID and store listing version ID."""
    slv = await prisma.models.StoreListingVersion.prisma().find_unique(
        where={"id": store_listing_version_id}
    )

    if not slv:
        raise NotFoundError(
            f"Store listing version {store_listing_version_id} not found"
        )

    graph = await get_graph_as_admin(
        user_id=user_id,
        graph_id=slv.agentGraphId,
        version=slv.agentGraphVersion,
        for_export=True,
    )
    if not graph:
        raise NotFoundError(
            f"Graph {slv.agentGraphId} v{slv.agentGraphVersion} not found"
        )

    return graph
