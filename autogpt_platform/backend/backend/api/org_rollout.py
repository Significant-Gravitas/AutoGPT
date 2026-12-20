"""Gate new explicit collaboration scopes without changing authorization.

The flag is not retroactive data revocation: own-personal requests without a
team keep their normal authorized access, and background work already running
keeps its recorded scope and finishes. A new background start in a shared
scope, a schedule firing, a run a trigger starts or an Otto turn started
without its user, is asked what a request there is
(`background_start_refusal`). Explicit shared scopes are rejected, never
rewritten.

With organizations off for the caller, a request that names an organization
(``X-Org-Id``) or a team (``X-Team-Id``) may name only the caller's own
personal organization and, if it names a team, that organization's default
team. Routes marked :func:`org_rollout_cleanup` skip the check, so an account
whose organizations were switched off can still leave and tidy up.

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
from backend.api.features.orgs.rollout import (
    COLLABORATION_REFUSED,
    org_collaboration_answer,
    org_collaboration_enabled,
)
from backend.data.db_accessors import orgs_db
from backend.data.org_access import ACCESS_CACHE_SECONDS
from backend.data.request_scopes import record_request_context
from backend.util.cache import cached
from backend.util.feature_flag import posthog as flag_backend

_Endpoint = TypeVar("_Endpoint", bound=Callable[..., object])
_cleanup_endpoints: set[Callable[..., object]] = set()
_SCOPE_HEADERS = ("X-Org-Id", "X-Team-Id")
# The caller's personal org and its default team.
DefaultTeamLookup = Callable[[str], Awaitable[tuple[str | None, str | None]]]
# What background work was starting when the gate refused it: a workflow's
# schedule firing, a webhook's delivery, an Otto turn a schedule starts, an
# Otto follow-up to a background subtask, memory work, or an Otto turn a chat
# platform's message starts through its owner's link.
BackgroundStart = Literal[
    "schedule", "webhook", "otto_schedule", "otto_followup", "memory", "bot_turn"
]
# Why the gate refused it: organizations are off for the account ("off"), or
# the rollout flag gave no answer, because PostHog couldn't answer just then
# ("flag_unanswered") or isn't configured on this installation at all
# ("flag_unconfigured"), whose refusals never change.
BackgroundRefusal = Literal["off", "flag_unanswered", "flag_unconfigured"]
# Why a start counts as refused: the gate's answer, or "unreadable" when the
# gate's read failed, and an Otto turn or follow-up was held as refused.
RefusalReason = Literal[BackgroundRefusal, "unreadable"]

# Nothing alerts on this yet, though memory work whose rollout can't be read
# is logged as an error. A refused schedule fires again at its next tick, and
# a refused one-shot Otto turn or follow-up waits for a later check; a memory
# maintenance or dream pass is asked only as it starts, and a refused one skips
# the scope until the next night (a dream pass under way isn't asked again),
# and a refused bot turn is answered with why. A refused webhook delivery is
# dropped for good, so its count is the one to watch, and "flag_unanswered"
# is a refusal a reachable PostHog would decide.
BACKGROUND_STARTS_REFUSED = Counter(
    "autogpt_background_starts_refused",
    "Background starts the organization rollout refused, by what was starting "
    "(schedule, webhook, otto_schedule, otto_followup, memory: a memory "
    "maintenance or dream pass, or bot_turn) and why: off for the account, "
    "flag_unanswered, flag_unconfigured or unreadable",
    labelnames=["start", "reason"],
)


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
        # The team as the request names it: the resolver refuses a team that
        # isn't usable in the organization (403), and a named scope is
        # refused, never rewritten. A request that names no team is checked
        # in the team it resolved to, which the context read.
        await require_personal_scope_without_collaboration(
            ctx.user_id, ctx.org_id, named["X-Team-Id"] or ctx.team_id, context=ctx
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
    raise HTTPException(status_code=403, detail=COLLABORATION_REFUSED)


async def background_start_refusal(
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    *,
    default_team: DefaultTeamLookup | None = None,
) -> BackgroundRefusal | None:
    """None when work *user_id* set up to run without them may start in this
    scope: a schedule firing, a run a trigger starts, an Otto turn a schedule
    starts or an Otto follow-up. Otherwise why not, from the very read that
    refused it.

    It's the answer a signed-in request there gets
    (`require_personal_scope_without_collaboration`): the account's own grant,
    from the same 60 s shared cache, then the rollout flag. It is asked the
    other way round, so the common case reads no rollout: the account's own
    personal scope first, then whether the account may use organizations.

    The personal scope is looked up once a minute at most
    (`_personal_scope_of`). That lookup takes none of the scope's locks, but
    makes the account's personal org if it has none yet, as every first
    touch of an account does (`get_user_default_team`). It reads through the
    DatabaseManager where the process has no Prisma, as Otto's executor and
    the scheduler have none.

    Only starts ask. Work already running finishes, as a request already past
    the gate finishes its handler; whether its user is still a member there is
    checked in each of its writes (`backend.data.scoped_writes`).

    *default_team* replaces the lookup, for a test."""
    lookup = default_team or _personal_scope_of
    if await _personal_scope_from_lookup(user_id, organization_id, team_id, lookup):
        return None
    enabled, authoritative = await org_collaboration_answer(user_id)
    if enabled:
        return None
    if authoritative:
        return "off"
    return "flag_unanswered" if flag_backend.is_configured() else "flag_unconfigured"


async def background_start_allowed(
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    *,
    default_team: DefaultTeamLookup | None = None,
) -> bool:
    """Whether work *user_id* set up to run without them may start in this
    scope (`background_start_refusal`), for a caller that needs no reason,
    the gate's tests among them."""
    refusal = await background_start_refusal(
        user_id, organization_id, team_id, default_team=default_team
    )
    return refusal is None


def count_refused_background_start(
    start: BackgroundStart, reason: RefusalReason
) -> None:
    """Count a start the gate refused, by what was starting and why."""
    BACKGROUND_STARTS_REFUSED.labels(start, reason).inc()


async def _personal_scope_of(user_id: str) -> tuple[str | None, str | None]:
    """The account's personal org and its default team (`get_user_default_team`,
    through the DatabaseManager where this process has no Prisma)."""
    return await _cached_personal_scope(user_id) or (None, None)


@cached(maxsize=4096, ttl_seconds=ACCESS_CACHE_SECONDS, cache_none=False)
async def _cached_personal_scope(user_id: str) -> tuple[str, str | None] | None:
    """`_personal_scope_of`, kept a minute in this process. An account's
    personal org and its default team don't change: converting a personal
    org into a team org, which would give it a new one, isn't served. None,
    not cached, when the account has none and making one failed."""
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
    # (`backend.data.lock_policy.request_needs_locks`).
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
