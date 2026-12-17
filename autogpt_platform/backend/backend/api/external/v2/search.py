"""
V2 External API - Search Endpoints

Cross-domain hybrid search across agents, blocks, and documentation.
"""

import asyncio
import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response, Security
from prisma.enums import APIKeyPermission, ContentType
from starlette import status

from backend.api.features.library import db as library_db
from backend.api.features.search.hybrid_search import (
    SEARCH_QUERY_CUT_NOTICE,
    HybridSearchRow,
    SearchReach,
    bound_search_query,
    unified_hybrid_search,
)
from backend.data.workspace import get_workspace_file_scopes

from .models import MarketplaceSearchResult, SearchContentType
from .pagination import Page, PageRequest, page_request
from .rate_limit import enforce, search_limiter
from .tenancy import (
    TenantContext,
    assert_resource_role,
    reaches,
    require_paid_permission,
)

logger = logging.getLogger(__name__)

search_router = APIRouter(tags=["search"])


@search_router.get(
    path="",
    summary="Search content and capabilities of the platform",
    operation_id="search",
)
async def search(
    response: Response,
    query: str = Query(description="Search query"),
    content_types: Optional[list[SearchContentType]] = Query(
        default=None, description="Content types to filter by"
    ),
    category: Optional[str] = Query(default=None, description="Filter by category"),
    page: PageRequest = Depends(page_request),
    auth: TenantContext = Security(require_paid_permission()),
) -> Page[MarketplaceSearchResult]:
    """
    Search the platform's content and capabilities (hybrid search: literal + semantic).

    Searches public agents, blocks and documentation by default. The caller's own
    library agents and workspace files are searchable too, each requiring the same
    permission that its own endpoints require.

    **Rate limit:** 30 requests per minute per user.
    """
    await enforce(search_limiter, auth.user_id, response)

    requested = content_types or PUBLIC_CONTENT_TYPES
    for content_type in requested:
        if (scope := PRIVATE_CONTENT_TYPE_SCOPES.get(content_type)) and (
            scope not in auth.scopes
        ):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Searching {content_type.value} requires the "
                f"{scope.value} permission",
            )
    # As /library/agents: the library is the organization's, so the caller's
    # role there must cover it.
    if SearchContentType.LIBRARY_AGENT in requested:
        await assert_resource_role(auth)

    # Below the checks above, so a request they refuse logs no cut.
    bounded_query, query_was_cut = bound_search_query(query, user_id=auth.user_id)

    results, total_count = await unified_hybrid_search(
        query=bounded_query,
        content_types=[ContentType(t.value) for t in requested],
        category=category,
        page=page.page,
        page_size=page.limit,
        user_id=auth.user_id,
        # Scored, counted and paged over what the key reaches.
        reach=SearchReach(
            organization_id=auth.organization_id,
            team_id_restriction=auth.team_id_restriction,
        ),
    )
    results = await _in_tenant_results(results, auth)

    results_page = page.paged(
        [
            MarketplaceSearchResult(
                content_type=SearchContentType(r["content_type"]),
                content_id=r["content_id"],
                searchable_text=r["searchable_text"],
                metadata=r.get("metadata"),
                updated_at=r.get("updated_at"),
                combined_score=r.get("combined_score"),
            )
            for r in results
        ],
        total_count=total_count,
    )
    if query_was_cut:
        results_page.notices = [SEARCH_QUERY_CUT_NOTICE]
    return results_page


async def _in_tenant_results(
    results: list[HybridSearchRow], auth: TenantContext
) -> list[HybridSearchRow]:
    """Drop the library agents and workspace files the credential can't reach.

    The search index records whose a row is but not where it lives, so the
    search's own query keeps to the key's reach (`SearchReach`); this keeps a
    row that changed place, or was deleted, since out of the answer too
    (`reaches`).
    """
    agent_scopes, file_scopes = await asyncio.gather(
        library_db.get_library_agent_scopes(
            auth.user_id, _ids_of(results, SearchContentType.LIBRARY_AGENT)
        ),
        get_workspace_file_scopes(
            auth.user_id, _ids_of(results, SearchContentType.WORKSPACE_FILE)
        ),
    )
    scopes = {
        SearchContentType.LIBRARY_AGENT.value: agent_scopes,
        SearchContentType.WORKSPACE_FILE.value: file_scopes,
    }
    return [r for r in results if _reached(r, scopes, auth)]


def _reached(
    row: HybridSearchRow,
    scopes: dict[str, dict[str, tuple[Optional[str], Optional[str]]]],
    auth: TenantContext,
) -> bool:
    """Public content always; the caller's own rows where they live."""
    if (of_type := scopes.get(row["content_type"])) is None:
        return True
    scope = of_type.get(row["content_id"])
    return scope is not None and reaches(auth, *scope)


def _ids_of(
    results: list[HybridSearchRow], content_type: SearchContentType
) -> list[str]:
    return [r["content_id"] for r in results if r["content_type"] == content_type.value]


# Searching these reaches the caller's own rows, so each costs the permission
# that guards the same data elsewhere in v2. Everything else is public content.
PRIVATE_CONTENT_TYPE_SCOPES: dict[SearchContentType, APIKeyPermission] = {
    SearchContentType.LIBRARY_AGENT: APIKeyPermission.READ_LIBRARY,
    SearchContentType.WORKSPACE_FILE: APIKeyPermission.READ_FILES,
}

# Named here rather than left to the internal default, so v2's contract does not
# change when that default does.
PUBLIC_CONTENT_TYPES = [
    t for t in SearchContentType if t not in PRIVATE_CONTENT_TYPE_SCOPES
]
