"""HTTP routes for the unified ``/api/search`` feature.

``GET /api/search/global?q=…&per_type_limit=4&types=files`` — bucketed
search across agents (library + store), workspace files, and chat sessions;
``types`` (repeatable) narrows it to some of those buckets.

- When ``q`` is non-empty: hybrid search (semantic + lexical + BM25),
  ranked independently inside each bucket and capped at
  ``per_type_limit`` items.
- When ``q`` is empty/omitted: most-recently-updated items per bucket
  (cached per-user with a short TTL). Same response shape — the
  frontend renders both with one component.
"""

from __future__ import annotations

import autogpt_libs.auth as autogpt_auth_lib
from fastapi import APIRouter, Query, Security

from backend.api.features.search.hybrid_search import MAX_SEARCH_QUERY_LENGTH
from backend.api.live_auth import requires_live_resource_permission
from backend.data.entitlement import enforce_entitlement

from . import service
from .model import GlobalSearchResponse, SearchBucket
from .rate_limit import enforce_global_search_rate_limit

router = APIRouter(
    tags=["search"],
    dependencies=[Security(autogpt_auth_lib.requires_user)],
)


@router.get(
    "/global",
    summary="Global search",
    response_model=GlobalSearchResponse,
)
async def global_search_endpoint(
    q: str = Query(
        "",
        max_length=MAX_SEARCH_QUERY_LENGTH,
        description=(
            "Free-form search query (semantic + lexical). When empty or "
            "omitted, the endpoint returns the most-recently-updated "
            "items per bucket instead."
        ),
    ),
    per_type_limit: int = Query(
        4,
        ge=1,
        le=10,
        description=(
            "Maximum items returned per bucket. The response contains "
            "*at most* this many agents, files, and chats — fewer when "
            "the bucket has no/few matches."
        ),
    ),
    types: list[SearchBucket] = Query(
        default_factory=list,
        description=(
            "Buckets to search (agents, files, chats); repeat the parameter "
            "for several. Empty or omitted searches all of them."
        ),
    ),
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: autogpt_auth_lib.RequestContext = requires_live_resource_permission(
        autogpt_auth_lib.OrgAction.VIEW_RESOURCES,
        autogpt_auth_lib.TeamAction.VIEW_AGENTS,
    ),
) -> GlobalSearchResponse:
    # Only a query makes a paid embedding call; the empty one reads the
    # per-user cache, so it skips the paywall and the QPS cap.
    if q.strip():
        await enforce_entitlement(user_id, ctx.org_id)
        await enforce_global_search_rate_limit(user_id)
    return await service.global_search(
        query=q,
        user_id=user_id,
        organization_id=ctx.org_id,
        team_id=ctx.team_id,
        per_type_limit=per_type_limit,
        buckets=frozenset(types) or None,
    )
