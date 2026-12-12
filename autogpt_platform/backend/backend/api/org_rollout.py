"""Gate new explicit collaboration scopes without changing authorization.

The flag is not retroactive data revocation: own-personal requests without a
team keep their normal authorized access, and persisted background execution
keeps its recorded scope. Explicit shared scopes are rejected, never rewritten.

API keys and OAuth tokens are persisted with their scope too, so the flag does
not gate them: ``credential_scope`` says where one acts, which is where it was
issued, as upstream's organization-scoped credentials do. Whether its owner is
still a member there is checked where the credential is verified.
"""

from collections.abc import Awaitable, Callable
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
from backend.data.request_scopes import record_request_context

_Endpoint = TypeVar("_Endpoint", bound=Callable[..., object])
_cleanup_endpoints: set[Callable[..., object]] = set()
# The caller's personal org and its default team.
DefaultTeamLookup = Callable[[str], Awaitable[tuple[str | None, str | None]]]


def install_org_rollout_boundary(app: FastAPI) -> None:
    app.dependency_overrides[auth.get_request_context] = get_rollout_request_context


def org_rollout_cleanup(endpoint: _Endpoint) -> _Endpoint:
    _cleanup_endpoints.add(endpoint)
    return endpoint


async def get_rollout_request_context(
    request: Request,
    # The overridden resolver refuses a banned account here; keep that check.
    jwt_payload: dict = Security(get_unbanned_jwt_payload),
) -> RequestContext:
    ctx = await resolve_request_context(request, jwt_payload)
    if request.scope.get("endpoint") not in _cleanup_endpoints and any(
        request.headers.get(header, "").strip() for header in ("X-Org-Id", "X-Team-Id")
    ):
        await require_personal_scope_without_collaboration(
            ctx.user_id, ctx.org_id, ctx.team_id, context=ctx
        )
    # Recorded once every check has passed: the live-tenancy barriers this
    # request reaches answer from it when its scope needs no locks
    # (`backend.data.request_scopes`).
    record_request_context(ctx)
    return ctx


async def require_personal_scope_without_collaboration(
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    *,
    default_team: DefaultTeamLookup | None = None,
    context: RequestContext | None = None,
) -> None:
    """Without organizations, a scope must be the caller's own personal org,
    and its default team when it names one.

    *context*, the request's resolved context for this scope, answers that
    from the membership it read. Without one, or one built without those facts,
    the personal org and its default team are looked up: ``default_team``
    replaces that read for a process without Prisma (the websocket server
    reads through the DatabaseManager)."""
    if await org_collaboration_enabled(user_id):
        return
    known = _personal_scope_from_context(user_id, organization_id, team_id, context)
    if known is None:
        known = await _personal_scope_from_lookup(
            user_id, organization_id, team_id, default_team or get_user_default_team
        )
    if known:
        return
    raise HTTPException(
        status_code=403,
        detail="Organization collaboration is not enabled for this account",
    )


def _personal_scope_from_context(
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    context: RequestContext | None,
) -> bool | None:
    """Whether the scope is the caller's own personal org and, if it names a
    team, its default team, as *context* read it; None when *context* isn't
    for this scope or didn't read those facts."""
    if (
        context is None
        or context.org_is_personal is None
        or context.team_is_default is None
        or (context.user_id, context.org_id, context.team_id)
        != (user_id, organization_id, team_id)
    ):
        return None
    # One live personal org per account, whose only owner is that account. If
    # an account briefly owns two (a sign-up race), either one is its own; the
    # lookup accepted only the oldest.
    return (
        context.org_is_personal
        and context.is_org_owner
        and (team_id is None or context.team_is_default)
    )


async def _personal_scope_from_lookup(
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    lookup: DefaultTeamLookup,
) -> bool:
    personal_org_id, default_team_id = await lookup(user_id)
    # Legacy personal requests may omit a team. Never replace an explicitly
    # selected shared scope with personal tenancy: reject it instead.
    return (
        personal_org_id is not None
        and organization_id == personal_org_id
        and (team_id is None or team_id == default_team_id)
    )


async def credential_scope(
    user_id: str, organization_id: str | None, team_id: str | None
) -> tuple[str, str | None]:
    """The organization and team an API key or OAuth token acts in.

    One issued in an organization acts there, in the team it is pinned to or
    at the organization's home, as upstream's credentials do. The exceptions
    are the personal organization's: a credential naming none (one made
    before organizations existed), or naming the personal organization but no
    team, acts in its default team, where personal rows live. The caller
    checks that the owner is still an active member of the scope returned.
    """
    personal_org_id, default_team_id = await get_user_default_team(user_id)
    if organization_id in (None, personal_org_id) and team_id in (
        None,
        default_team_id,
    ):
        if personal_org_id is None or default_team_id is None:
            raise HTTPException(
                status_code=403,
                detail=(
                    "No organization context available. Your account may be in "
                    "an inconsistent state — please contact support."
                ),
            )
        return personal_org_id, default_team_id
    if organization_id is None:
        raise HTTPException(
            status_code=403, detail="These credentials have an invalid workspace scope"
        )
    return organization_id, team_id
