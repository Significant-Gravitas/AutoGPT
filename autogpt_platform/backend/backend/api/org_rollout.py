"""The organization gate at the request boundary.

With organizations off for the caller, a request that names an organization
(``X-Org-Id``) or a team (``X-Team-Id``) may name only the caller's own
personal organization and, if it names a team, that organization's default
team. Anything else is refused, never rewritten. A request that names neither
resolves to the caller's personal organization as before, and this check
reads nothing for it.

Routes marked :func:`org_rollout_cleanup` skip the check, so an account whose
organizations were switched off can still leave and tidy up.
"""

from collections.abc import Callable
from typing import TypeVar

import autogpt_libs.auth as auth
from autogpt_libs.auth.dependencies import (
    get_request_context as resolve_request_context,
)
from autogpt_libs.auth.dependencies import get_unbanned_jwt_payload
from autogpt_libs.auth.models import RequestContext
from fastapi import FastAPI, HTTPException, Request, Security

from backend.api.features.orgs.db import get_user_default_team
from backend.api.features.orgs.rollout import org_collaboration_enabled

_Endpoint = TypeVar("_Endpoint", bound=Callable[..., object])
_cleanup_endpoints: set[Callable[..., object]] = set()
_SCOPE_HEADERS = ("X-Org-Id", "X-Team-Id")


def install_org_rollout_boundary(app: FastAPI) -> None:
    app.dependency_overrides[auth.get_request_context] = get_rollout_request_context


def org_rollout_cleanup(endpoint: _Endpoint) -> _Endpoint:
    """Mark a route that stays open with organizations off: leaving, removing
    and declining, so nobody is stuck in an organization they can't use."""
    _cleanup_endpoints.add(endpoint)
    return endpoint


async def get_rollout_request_context(
    request: Request,
    # The overridden resolver refuses a banned account here; keep that check.
    jwt_payload: dict = Security(get_unbanned_jwt_payload),
) -> RequestContext:
    ctx = await resolve_request_context(request, jwt_payload)
    named = {
        header: request.headers.get(header, "").strip() for header in _SCOPE_HEADERS
    }
    if request.scope.get("endpoint") not in _cleanup_endpoints and any(named.values()):
        # The team as the request names it: the resolver drops a team that
        # isn't usable in the organization, and a named scope is refused,
        # never rewritten.
        await require_personal_scope_without_collaboration(
            ctx.user_id, ctx.org_id, named["X-Team-Id"] or None
        )
    return ctx


async def require_personal_scope_without_collaboration(
    user_id: str, organization_id: str | None, team_id: str | None
) -> None:
    """Without organizations, a scope must be the caller's own personal org,
    and its default team when it names one."""
    if await org_collaboration_enabled(user_id):
        return
    personal_org_id, default_team_id = await get_user_default_team(user_id)
    # Legacy personal requests may omit a team. Never replace an explicitly
    # selected shared scope with personal tenancy: reject it instead.
    if (
        personal_org_id is not None
        and organization_id == personal_org_id
        and (team_id is None or team_id == default_team_id)
    ):
        return
    raise HTTPException(
        status_code=403,
        detail="Organization collaboration is not enabled for this account",
    )
