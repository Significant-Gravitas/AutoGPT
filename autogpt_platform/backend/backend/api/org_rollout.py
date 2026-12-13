"""Gate new explicit collaboration scopes without changing authorization.

The flag is not retroactive data revocation: own-personal requests without a
team keep their normal authorized access, and background work already running
keeps its recorded scope and finishes. A new background start in a shared
scope, a schedule firing or a run a trigger starts, is asked what a request
there is (`background_start_allowed`). Explicit shared scopes are rejected,
never rewritten.

API keys and OAuth tokens are persisted with their scope too, so the flag does
not gate them: ``credential_scope`` says where one acts, which is where it was
issued, as upstream's organization-scoped credentials do. Whether its owner is
still a member there is checked where the credential is verified.
"""

from collections.abc import Awaitable, Callable
from typing import Literal, TypeVar

import autogpt_libs.auth as auth
from autogpt_libs.auth.dependencies import (
    get_request_context as resolve_request_context,
)
from autogpt_libs.auth.dependencies import get_unbanned_jwt_payload
from autogpt_libs.auth.models import RequestContext
from fastapi import FastAPI, HTTPException, Request, Security
from prometheus_client import Counter
from pydantic import BaseModel, Field

from backend.api.features.orgs.db import get_user_default_team
from backend.api.features.orgs.rollout import org_collaboration_enabled
from backend.data.db_accessors import orgs_db
from backend.data.org_access import ACCESS_CACHE_SECONDS
from backend.data.request_scopes import record_request_context
from backend.util.cache import cached
from backend.util.feature_flag import Flag, evaluate_feature_flag

_Endpoint = TypeVar("_Endpoint", bound=Callable[..., object])
_cleanup_endpoints: set[Callable[..., object]] = set()
# The caller's personal org and its default team.
DefaultTeamLookup = Callable[[str], Awaitable[tuple[str | None, str | None]]]
# What background work was starting when the gate refused it.
BackgroundStart = Literal["schedule", "webhook"]

# Nothing alerts on this yet. A refused schedule fires again at its next tick;
# a refused webhook delivery is dropped for good, so its count is the one to
# watch, and "flag_unanswered" is a refusal a reachable PostHog would decide.
BACKGROUND_STARTS_REFUSED = Counter(
    "autogpt_background_starts_refused",
    "Background starts the organization rollout refused, by what was starting "
    "(schedule or webhook) and why: off for the account, or flag_unanswered",
    labelnames=["start", "reason"],
)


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


async def background_start_allowed(
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    *,
    default_team: DefaultTeamLookup | None = None,
) -> bool:
    """Whether work *user_id* set up to run without them may start in this
    scope: a schedule firing, or a run a trigger starts. It's the answer a
    signed-in request there gets (`require_personal_scope_without_collaboration`),
    from the same function and the same 60 s shared cache. It is asked the
    other way round, so the common case reads no rollout: the account's own
    personal scope first, then whether the account may use organizations.

    The personal scope is looked up once a minute at most
    (`_personal_scope_of`). That lookup takes none of the scope's locks, but
    makes the account's personal org if it has none yet, as every first
    touch of an account does (`get_user_default_team`).

    Only starts ask. Work already running finishes, as a request already past
    the gate finishes its handler; whether its user is still a member there is
    checked in each of its writes (`backend.data.scoped_writes`).

    *default_team* replaces the lookup, for a test."""
    lookup = default_team or _personal_scope_of
    if await _personal_scope_from_lookup(user_id, organization_id, team_id, lookup):
        return True
    return await org_collaboration_enabled(user_id)


async def background_start_refused(start: BackgroundStart, user_id: str) -> str:
    """Count a start `background_start_allowed` refused, and say why: the
    rollout flag gave no answer (``flag_unanswered``: PostHog unreachable or
    its definitions not loaded), so a later start may pass, or the account
    has organizations ``off``. Asked only after a refusal, and it doesn't
    change the answer: the flag is evaluated once more, in this process."""
    _, answered = await evaluate_feature_flag(
        Flag.SHOW_ORG_SETTINGS, user_id, default=False
    )
    reason = "off" if answered else "flag_unanswered"
    BACKGROUND_STARTS_REFUSED.labels(start, reason).inc()
    return reason


async def _personal_scope_of(user_id: str) -> tuple[str | None, str | None]:
    """The account's personal org and its default team (`get_user_default_team`,
    through the DatabaseManager where this process has no Prisma)."""
    return await _cached_personal_scope(user_id) or (None, None)


@cached(maxsize=4096, ttl_seconds=ACCESS_CACHE_SECONDS, cache_none=False)
async def _cached_personal_scope(user_id: str) -> tuple[str, str | None] | None:
    """`_personal_scope_of`, kept a minute in this process. Neither changes
    but by converting the personal org into a team org, which gives the
    account a new one; for up to that minute the gate may still read the old
    one as personal, which an account that converted, and so may use
    organizations, would pass anyway. None, not cached, when the account has
    none and making one failed."""
    org_id, team_id = await orgs_db().get_user_default_team(user_id)
    return (org_id, team_id) if org_id is not None else None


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
    # One live personal org per account, whose only owner is that account; if
    # a sign-up race briefly makes two, either one is the account's own. The
    # same predicate decides which requests go without live-tenancy locks
    # (`backend.data.lease_policy.request_needs_locks`).
    return context.in_own_personal_scope()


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


class CredentialScope(BaseModel):
    """Where an API key or OAuth token acts (`resolve_credential_scope`)."""

    organization_id: str
    team_id: str | None
    in_owners_personal_scope: bool = Field(
        description=(
            "The owner's own personal organization, in its default team: where "
            "no change can end the owner's access "
            "(`RequestContext.in_own_personal_scope`)."
        )
    )


async def credential_scope(
    user_id: str, organization_id: str | None, team_id: str | None
) -> tuple[str, str | None]:
    """The organization and team an API key or OAuth token acts in
    (`resolve_credential_scope`)."""
    scope = await resolve_credential_scope(user_id, organization_id, team_id)
    return scope.organization_id, scope.team_id


async def resolve_credential_scope(
    user_id: str, organization_id: str | None, team_id: str | None
) -> CredentialScope:
    """The organization and team an API key or OAuth token acts in, and
    whether that is its owner's own personal scope.

    One issued in an organization acts there, in the team it is pinned to or
    at the organization's home, as upstream's credentials do. The exceptions
    are the personal organization's: a credential naming none (one made
    before organizations existed), or naming the personal organization but no
    team, acts in its default team, where personal rows live. That is the
    owner's own personal scope: the personal organization the owner owns,
    found as `get_user_default_team` finds it. The caller checks that the
    owner is still an active member of the scope returned.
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
        return CredentialScope(
            organization_id=personal_org_id,
            team_id=default_team_id,
            in_owners_personal_scope=True,
        )
    if organization_id is None:
        raise HTTPException(
            status_code=403, detail="These credentials have an invalid workspace scope"
        )
    return CredentialScope(
        organization_id=organization_id,
        team_id=team_id,
        in_owners_personal_scope=False,
    )
