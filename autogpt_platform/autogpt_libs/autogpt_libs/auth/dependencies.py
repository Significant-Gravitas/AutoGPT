"""
FastAPI dependency functions for JWT-based authentication and authorization.

These are the high-level dependency functions used in route definitions.
"""

import asyncio
import logging
import time
from collections import OrderedDict
from typing import Annotated

import fastapi
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .closed_accounts import AccountState, get_account_state, reject_closed_account
from .jwt_utils import get_jwt_payload, verify_user
from .models import RequestContext, User
from .permissions import (
    OrgAction,
    TeamAction,
    check_org_permission,
    check_team_permission,
)

optional_bearer = HTTPBearer(auto_error=False)

# Header name for admin impersonation
IMPERSONATION_HEADER_NAME = "X-Act-As-User-Id"

# The frontend signs the user out on this code (`account-banned.ts`).
ACCOUNT_BANNED_DETAIL = {
    "code": "account_banned",
    "message": "This account has been banned.",
}

# A request in an organization the caller can no longer act in: the frontend
# opens their personal organization on these exact words
# (`lost-organization.ts`), and the paid-feature check refuses with them too.
NOT_AN_ACTIVE_MEMBER_DETAIL = "User is not an active member of this organization"
ORGANIZATION_DELETED_DETAIL = "This organization has been deleted"

logger = logging.getLogger(__name__)

# Recently settled self-heals, id -> monotonic expiry: a confirmed row for the
# TTL, a failed heal (e.g. an email owned by another User) only for the
# backoff, so it can't storm.
_PROVISIONED_USER_IDS: "OrderedDict[str, float]" = OrderedDict()
_PROVISIONED_USER_IDS_MAX = 10_000
_PROVISIONED_USER_TTL_SECS = 15 * 60
_FAILED_HEAL_BACKOFF_SECS = 60
# Heals still running, id -> task: concurrent first requests for one user wait
# on the same probe instead of each running their own.
_HEALS_IN_FLIGHT: "dict[str, asyncio.Task[None]]" = {}


def _is_heal_settled(user_id: str) -> bool:
    """True while a recent heal outcome for *user_id* is still fresh."""
    expires_at = _PROVISIONED_USER_IDS.get(user_id)
    if expires_at is None:
        return False
    if expires_at <= time.monotonic():
        del _PROVISIONED_USER_IDS[user_id]
        return False
    return True


def _remember_heal(user_id: str, ttl: float) -> None:
    _PROVISIONED_USER_IDS[user_id] = time.monotonic() + ttl
    _PROVISIONED_USER_IDS.move_to_end(user_id)
    while len(_PROVISIONED_USER_IDS) > _PROVISIONED_USER_IDS_MAX:
        _PROVISIONED_USER_IDS.popitem(last=False)


async def _heal_platform_user(jwt_payload: dict) -> None:
    """Best-effort ``_ensure_platform_user`` for routes that authenticate
    through ``get_user_id`` alone, which ``get_request_context`` doesn't heal.

    Never raises, and is a no-op without the backend package or a connected DB.
    """
    user_id = jwt_payload.get("sub")
    if not user_id or _is_heal_settled(user_id):
        return

    heal = _HEALS_IN_FLIGHT.get(user_id)
    # A heal left behind by another event loop can't be awaited from this one.
    if heal is None or heal.get_loop() is not asyncio.get_running_loop():
        try:
            from backend.data.db import prisma  # deferred -- only needed at runtime
        except ImportError:
            return
        if not prisma.is_connected():
            return

        heal = asyncio.ensure_future(_settle_heal(user_id, jwt_payload))
        _HEALS_IN_FLIGHT[user_id] = heal
        heal.add_done_callback(lambda done: _forget_heal(user_id, done))
    # Shielded: a request that is cancelled must not cancel the heal that the
    # other requests for this user are waiting on.
    await asyncio.shield(heal)


def _forget_heal(user_id: str, heal: "asyncio.Future[None]") -> None:
    if _HEALS_IN_FLIGHT.get(user_id) is heal:
        del _HEALS_IN_FLIGHT[user_id]


async def _settle_heal(user_id: str, jwt_payload: dict) -> None:
    try:
        provisioned = await _ensure_platform_user(user_id, jwt_payload)
    except Exception:
        # A heal must never turn a request that would have worked into a 500.
        logger.warning(f"Platform user self-heal failed for {user_id}", exc_info=True)
        provisioned = False
    _remember_heal(
        user_id,
        _PROVISIONED_USER_TTL_SECS if provisioned else _FAILED_HEAL_BACKOFF_SECS,
    )


async def get_optional_user_id(
    request: fastapi.Request,
    credentials: Annotated[
        HTTPAuthorizationCredentials | None, fastapi.Security(optional_bearer)
    ] = None,
) -> str | None:
    """
    Attempts to extract the user ID ("sub" claim) from a Bearer JWT if provided.

    This dependency allows for both authenticated and anonymous access. If a valid bearer token is
    supplied, it parses the JWT and extracts the user ID. If the token is missing or invalid, it returns None,
    treating the request as anonymous.

    Authentication-service failures propagate for token-bearing requests; an unavailable
    verifier is not treated as an invalid token. Requests without a token remain anonymous.

    Args:
        credentials: Optional HTTPAuthorizationCredentials object from FastAPI Security dependency.

    Returns:
        The user ID (str) extracted from the JWT "sub" claim, or None if no valid token is present
        or its account is banned or closed.
    """
    if not credentials:
        return None

    try:
        payload = await get_jwt_payload(request, credentials)
    except fastapi.HTTPException as e:
        if e.status_code >= 500:
            raise
        logger.debug(f"Auth token validation failed (anonymous access): {e}")
        return None
    user_id = payload.get("sub")
    if not user_id:
        return None
    # A banned account, or one whose ban can't be read, reads these routes as
    # someone signed out would; they stay up either way.
    try:
        banned = await _is_banned(user_id)
    except Exception:
        logger.warning(f"Ban lookup failed for {user_id}; answering as anonymous")
        return None
    if banned:
        return None
    # A closed account is not banned (its owner signs in to keep it), so it is
    # checked on its own. Like a failed ban lookup, a failed check answers as
    # someone signed out: these routes are read-only, so that costs little.
    if await get_account_state(user_id) is not AccountState.OPEN:
        return None
    _count_request(user_id)
    return user_id


async def get_unbanned_jwt_payload(
    jwt_payload: dict = fastapi.Security(get_jwt_payload),
) -> dict:
    """``get_jwt_payload``, refused with 403 when the token's subject is banned.

    The resolvers below all read it, and FastAPI resolves it once per request.
    Under impersonation the subject is the admin, who may act as a banned user.
    Deleting an account does not ban it (its owner signs in to reopen it), so
    only the account deletion routes skip this check: a banned person may
    still delete their account (``get_user_id_allowing_closed``).
    """
    user_id = jwt_payload.get("sub")
    if not user_id:
        return jwt_payload
    if await _is_banned(user_id):
        raise fastapi.HTTPException(status_code=403, detail=ACCOUNT_BANNED_DETAIL)
    # The resolvers below refuse a closed account; they reuse this cached answer.
    if await get_account_state(user_id) is not AccountState.CLOSED:
        _count_request(user_id)
    return jwt_payload


async def _is_banned(user_id: str) -> bool:
    """False without the backend package or a connected DB, as the self-heal is:
    every process that serves these routes has both."""
    try:
        from backend.data import db  # deferred -- only needed at runtime
        from backend.data.user import is_user_banned  # deferred
    except ImportError:
        return False
    if not db.is_connected():
        return False
    return await is_user_banned(user_id)


def _count_request(user_id: str) -> None:
    """Counts toward the daily report of what accounts without a plan did."""
    try:
        from backend.data.api_activity import record_api_request  # deferred
    except ImportError:
        return
    record_api_request(user_id, "internal")


async def requires_user(
    jwt_payload: dict = fastapi.Security(get_unbanned_jwt_payload),
) -> User:
    """
    FastAPI dependency that requires a valid authenticated user.

    Raises:
        HTTPException: 401 for authentication failures, or for a user who
            closed their account
    """
    user = verify_user(jwt_payload, admin_only=False)
    # No heal here: routes guarded only by requires_user (POST /auth/user)
    # provision the row themselves.
    await reject_closed_account(user.user_id)
    return user


async def requires_admin_user(
    jwt_payload: dict = fastapi.Security(get_unbanned_jwt_payload),
) -> User:
    """
    FastAPI dependency that requires a valid admin user.

    Raises:
        HTTPException: 401 for authentication failures, or for an admin who
            closed their account; 403 for insufficient permissions
    """
    user = verify_user(jwt_payload, admin_only=True)
    await reject_closed_account(user.user_id)
    return user


async def get_user_id(
    request: fastapi.Request,
    jwt_payload: dict = fastapi.Security(get_unbanned_jwt_payload),
) -> str:
    """
    FastAPI dependency that returns the ID of the authenticated user.

    Supports admin impersonation via X-Act-As-User-Id header:
    - If the header is present and user is admin, returns the impersonated user ID
    - Otherwise returns the authenticated user's own ID
    - Logs all impersonation actions for audit trail

    Raises:
        HTTPException: 401 for authentication failures, a missing user ID, or
            a token whose own subject closed their account
        HTTPException: 403 if non-admin tries to use impersonation
    """
    return await _resolve_user_id(request, jwt_payload, allow_closed=False)


async def get_user_id_allowing_closed(
    request: fastapi.Request,
    jwt_payload: dict = fastapi.Security(get_jwt_payload),
) -> str:
    """``get_user_id`` that still resolves a closed or a banned account.

    Only for the account deletion routes: a repeat request for an account
    already closed still answers, and its owner can see when it will be erased
    and reopen it. A closed account is never self-healed: that would re-create
    the User row its erasure removes. A session-bound token for a banned
    account never reaches this dependency: a ban ends every session, so the
    session check answers it with 403 ``account_banned`` first, as on every
    other authenticated route.
    """
    return await _resolve_user_id(request, jwt_payload, allow_closed=True)


async def _resolve_user_id(
    request: fastapi.Request, jwt_payload: dict, *, allow_closed: bool
) -> str:
    subject = _token_subject(jwt_payload)
    check = get_account_state if allow_closed else reject_closed_account
    state = await check(subject)

    if state is AccountState.OPEN:
        # Self-heal a missing platform User row for the token's own subject.
        # Under impersonation that is the admin, never the target: the claims
        # describe the admin, and provisioning the target from them would be
        # wrong. Never for an account that is or may be closed: that would
        # re-create the User row its erasure removes.
        await _heal_platform_user(jwt_payload)

    return _impersonated_user_id(request, jwt_payload) or subject


def _token_subject(jwt_payload: dict) -> str:
    """The authenticated user's own ID, from the token's ``sub`` claim."""
    user_id = jwt_payload.get("sub")
    if not user_id:
        raise fastapi.HTTPException(
            status_code=401, detail="User ID not found in token"
        )
    return user_id


def _impersonated_user_id(request: fastapi.Request, jwt_payload: dict) -> str | None:
    """The user an admin acts as via the impersonation header, if any.

    Raises:
        HTTPException: 403 if a non-admin sends the header
    """
    impersonate_header = request.headers.get(IMPERSONATION_HEADER_NAME, "").strip()
    if not impersonate_header:
        return None

    # Verify the authenticated user is an admin
    authenticated_user = verify_user(jwt_payload, admin_only=False)
    if authenticated_user.role != "admin":
        raise fastapi.HTTPException(
            status_code=403, detail="Only admin users can impersonate other users"
        )

    # Log the impersonation for audit trail
    logger.info(
        f"Admin impersonation: {authenticated_user.user_id} ({authenticated_user.email}) "
        f"acting as user {impersonate_header} for requesting {request.method} {request.url}"
    )
    return impersonate_header


# ---------------------------------------------------------------------------
# Org / Workspace context resolution
# ---------------------------------------------------------------------------

ORG_HEADER_NAME = "X-Org-Id"
TEAM_HEADER_NAME = "X-Team-Id"


async def _ensure_platform_user(user_id: str, jwt_payload: dict) -> bool:
    """Provision the platform ``User`` row for a valid token that has none.

    Returns ``True`` when the row is known to exist afterwards (found, created,
    or created by a concurrent request), ``False`` when it declined to try or
    the attempt failed.

    The auth provider and the platform keep separate user tables, bridged only
    by the client calling ``POST /api/v1/auth/user`` after sign-in. Better Auth
    issues a session the moment the auth identity is created, so a request can
    legitimately arrive before that call has run — or when it never ran,
    because the OAuth flow lost the redirect that would have made it.

    The org bootstrap below cannot create an org for a user it cannot find, and
    nothing the client does later re-provisions, so such an account 400s on
    every org-scoped endpoint forever rather than transiently. Provisioning
    here from our own verified claims makes that self-healing.

    Best-effort once provisioning is attempted: a failure leaves the caller to
    run the org bootstrap and surface the same 400 as before, so this can only
    improve the outcome. (The probe below is deliberately outside that guard —
    if the database is unreachable the request has no context to resolve
    anyway, and the very next query would raise regardless.)
    """
    from backend.data.db import prisma  # deferred -- only needed at runtime

    # Only ever provision from claims that describe the user being resolved.
    # Under admin impersonation ``user_id`` is the target while the JWT
    # describes the admin, and provisioning from it would create the account
    # under the admin's email.
    if user_id != jwt_payload.get("sub"):
        logger.debug("Not provisioning %s from an impersonator's claims", user_id)
        return False
    if not jwt_payload.get("email"):
        # Nothing to provision with, so this account stays broken. Say so —
        # a silent return here is the exact failure mode this function exists
        # to end: bricked and invisible.
        logger.warning(f"Cannot provision user {user_id}: token carries no email claim")
        return False

    if await prisma.user.find_unique(where={"id": user_id}) is not None:
        return True

    from backend.data.user import get_or_create_user_with_status  # deferred

    try:
        # The uncached entry point: `get_or_create_user` memoizes for 5min
        # across the whole process, so a row deleted (or healed) out from
        # under a live cache entry would be masked for the rest of its TTL.
        result = await get_or_create_user_with_status(jwt_payload)
    except Exception:
        # A first page load fans out ~20 requests that all miss the probe
        # above, so all but one lose the create race and surface it as a
        # DatabaseError. Report only a failure that actually left the user
        # unprovisioned — otherwise one successful heal buries its own signal
        # under ~19 tracebacks claiming it failed.
        if await prisma.user.find_unique(where={"id": user_id}) is not None:
            # The row exists, so the account is not stranded — but this is not
            # necessarily a clean lost race: we may have created the row and
            # then failed inside ensure_personal_org. Keep the traceback at
            # WARNING, which LoggingIntegration attaches as a breadcrumb
            # without raising a Sentry event, so the detail survives without
            # the ~19-per-heal noise that reporting it as an error caused.
            logger.warning(
                f"Provisioning for user {user_id} raised, but the platform row "
                "exists; the caller's org bootstrap will finish or report",
                exc_info=True,
            )
            return True
        logger.error(f"On-demand provisioning failed for user {user_id}", exc_info=True)
        return False

    if not result.was_created:
        # Returning without raising is not proof we created anything: a
        # concurrent request can land its row between our probe and the
        # get-or-create's own lookup, which then simply reads it back. That
        # request reports the breach; this one would only double-count it.
        return True

    # ERROR, not WARNING: LoggingIntegration reports this to Sentry, and a
    # token with no platform user is an invariant breach worth seeing. Gated
    # on `was_created` so it fires exactly once for the account that was
    # missing rather than once per request in the fan-out above.
    logger.error(
        f"Provisioned a missing platform User row for {user_id} on first touch"
    )
    return True


async def _finish_account_bootstrap(jwt_payload: dict) -> None:
    """Run ``POST /auth/user``'s bootstrap for a row that never got one.

    The auth hook inserts a bare ``User`` row when the identity is created. If
    that session never reaches ``POST /auth/user`` (the OAuth flow lost its
    redirect), the org bootstrap below would leave the account without its
    marketplace Profile. It reports no sign-up for a row that owes one
    (``User.signupReported``): only ``POST /auth/user`` claims that, at the
    person's next sign-in, with that browser's Cookiebot answer.
    Only reached once ``_ensure_platform_user`` has confirmed the row for the
    token's own subject, and best-effort: the org bootstrap still runs after it.
    """
    from backend.data.user import get_or_create_user_with_status  # deferred

    try:
        await get_or_create_user_with_status(jwt_payload)
    except Exception:
        logger.warning(
            f"Account bootstrap failed for {jwt_payload.get('sub')}; "
            "falling back to the org bootstrap",
            exc_info=True,
        )


async def get_request_context(
    request: fastapi.Request,
    jwt_payload: dict = fastapi.Security(get_unbanned_jwt_payload),
) -> RequestContext:
    """
    FastAPI dependency that resolves the full org/workspace context for a request.

    Resolution order:
      1. Extract user_id from JWT (supports admin impersonation via X-Act-As-User-Id).
         401 when the token's own subject closed their account.
      2. Read X-Org-Id header; fall back to the user's personal org; fail if none.
      3. Validate that the user has an ACTIVE OrgMember row for that org.
      4. Read X-Team-Id header (optional). If set, validate that the
         workspace belongs to the org AND the user has an active TeamMember
         row. Fail closed when the requested workspace is unusable; silently
         widening an explicit team scope to org-home would make create calls
         land in a broader tenancy than the caller selected. Without it, a
         personal org acts in its default team, where its rows live.
      5. Populate all role flags and return a RequestContext.

    Steps 3 and 4 come from one read: the membership, with its org, and that
    org's team the request names (else its default team) with the caller's
    membership in it. The context carries what it read about the org and the
    team (``org_is_personal``, ``team_is_default``), so the checks after it
    don't read them again.
    """
    from backend.data.db import prisma  # deferred -- only needed at runtime

    # --- 1. user_id (reuse existing impersonation logic) ----------------------
    subject = _token_subject(jwt_payload)
    # Before anything below can self-heal the account's User row.
    account_state = await reject_closed_account(subject)
    user_id = _impersonated_user_id(request, jwt_payload) or subject

    # --- 2. org_id ------------------------------------------------------------
    org_id = request.headers.get(ORG_HEADER_NAME, "").strip() or None
    team_id: str | None = request.headers.get(TEAM_HEADER_NAME, "").strip() or None
    include = _membership_include(user_id, team_id)
    org_member = None

    if org_id is None:
        # Fall back to the user's personal org (an org where the user is the
        # sole owner, typically created at sign-up). The row found is the
        # user's membership of that org, so step 3 validates it as it is
        # rather than reading the same row again.
        personal_org = await prisma.orgmember.find_first(
            where={
                "userId": user_id,
                "isOwner": True,
                "Org": {"isPersonal": True, "deletedAt": None},
            },
            include=include,
            order={"createdAt": "asc"},
        )
        if personal_org is not None:
            org_id = personal_org.orgId
            org_member = personal_org
        else:
            # Self-heal: bootstrap the personal org. Sign-up and the startup
            # backfill cover normal accounts, but users created outside
            # get_or_create_user (e.g. seeded test accounts, direct DB
            # inserts) would otherwise 400 on every request forever.
            from backend.api.features.orgs.db import get_user_default_team  # deferred

            # Two things can be missing here, and only one of them used to be
            # recoverable: the personal org, or the platform User row the org
            # would hang off. Provision the user first so the bootstrap below
            # has something to work with.
            if account_state is AccountState.OPEN and await _ensure_platform_user(
                user_id, jwt_payload
            ):
                await _finish_account_bootstrap(jwt_payload)

            org_id, _ = await get_user_default_team(user_id)
            if org_id is None:
                # Deliberately WARNING, not ERROR. This state is permanent
                # until something heals it, and the client re-enters it on
                # every org-scoped request, so a Sentry event here fires at a
                # cadence the browser controls — thousands per broken account.
                # The bounded signals carry this instead: _ensure_platform_user
                # reports the failed provision once per request with a
                # traceback, and reports a successful heal once per account.
                logger.warning(
                    f"User {user_id} has no personal org and bootstrap "
                    "failed — account in inconsistent state"
                )
                raise fastapi.HTTPException(
                    status_code=400,
                    detail=(
                        "No organization context available. Your account may "
                        "be in an inconsistent state — please contact support."
                    ),
                )

    # --- 3. validate OrgMember ------------------------------------------------
    if org_member is None:
        org_member = await prisma.orgmember.find_unique(
            where={
                "orgId_userId": {"orgId": org_id, "userId": user_id},
            },
            include=include,
        )
    if org_member is None or org_member.status != "ACTIVE":
        raise fastapi.HTTPException(status_code=403, detail=NOT_AN_ACTIVE_MEMBER_DETAIL)
    # A soft-deleted org must not remain usable as request context —
    # delete_org keeps the row (deletedAt set) but memberships with it
    # no longer grant access.
    if org_member.Org is not None and org_member.Org.deletedAt is not None:
        raise fastapi.HTTPException(status_code=403, detail=ORGANIZATION_DELETED_DETAIL)

    is_org_owner = org_member.isOwner
    is_org_admin = org_member.isAdmin
    is_org_billing_manager = org_member.isBillingManager
    seat_status = "ACTIVE"  # validated above; seat assignment checked separately

    # --- 4. team_id (optional) -------------------------------------------
    org_is_personal = bool(org_member.Org is not None and org_member.Org.isPersonal)
    team, team_member = _context_team(org_member.Org, team_id, org_is_personal)
    if team_id is not None and team_member is None:
        # The named team isn't a live team of this org with the caller an
        # active member of it.
        logger.warning(
            f"Workspace {team_id} not valid in org {org_id} for the "
            "requesting user (user:<redacted>); rejecting explicit team scope"
        )
        raise fastapi.HTTPException(
            status_code=403,
            detail="User is not an active member of this workspace",
        )

    # --- 5. build context -----------------------------------------------------
    return RequestContext(
        user_id=user_id,
        org_id=org_id,
        team_id=team.id if team is not None else None,
        is_org_owner=is_org_owner,
        is_org_admin=is_org_admin,
        is_org_billing_manager=is_org_billing_manager,
        is_team_admin=team_member is not None and team_member.isAdmin,
        is_team_billing_manager=(
            team_member is not None and team_member.isBillingManager
        ),
        seat_status=seat_status,
        org_is_personal=org_is_personal,
        team_is_default=bool(team is not None and team.isDefault),
    )


def _membership_include(user_id: str, team_id: str | None) -> dict:
    """What `get_request_context` reads with the caller's membership, in the
    same round trip: its org, and that org's live team the request names, else
    its live default teams, each with the caller's active membership in it."""
    teams = (
        {"id": team_id, "archivedAt": None}
        if team_id is not None
        else {"isDefault": True, "archivedAt": None}
    )
    return {
        "Org": {
            "include": {
                "Teams": {
                    "where": teams,
                    "include": {
                        "Members": {"where": {"userId": user_id, "status": "ACTIVE"}}
                    },
                }
            }
        }
    }


def _context_team(org, team_id: str | None, org_is_personal: bool):
    """The team a request acts in and the caller's membership in it, from what
    `_membership_include` read: the team it names when the caller is an
    active member of it; without one, in a personal org, the default team the
    caller is an active member of, where its rows live; else none.

    Each team read holds the caller's membership in it or none. Of several,
    the first by `_default_team_rank` decides, as in
    `default_team_membership`."""
    teams = (org.Teams or []) if org is not None else []
    # Whether the org is personal is only known once it is read, so a team
    # org's default teams are read too and dropped here: no extra round trip.
    if team_id is None and not org_is_personal:
        return None, None
    joined = [(team, team.Members[0]) for team in teams if team.Members]
    if not joined:
        return None, None
    return min(joined, key=lambda pair: _default_team_rank(pair[0]))


def _default_team_rank(team) -> tuple:
    """Where a default team stands among its org's: the one made first, then
    by id. The database puts a personal org's rows in the first, and
    `get_user_default_team` reads it, so every pick of it ranks this way."""
    return (team.createdAt, team.id)


async def default_team_membership(user_id: str, org_id: str):
    """The caller's live membership in a personal organization's default team.

    A personal organization keeps its work in that one team (the database
    moves rows written at its org-home there), so a request that names no team
    acts in it. Without a live membership the request stays at org-home.
    `get_request_context` picks it from what it reads with the org membership
    (`_context_team`); both rank several by `_default_team_rank`. The
    backend's hand-built test contexts read it here.
    """
    from backend.data.db import prisma  # deferred -- only needed at runtime

    memberships = await prisma.teammember.find_many(
        where={
            "userId": user_id,
            "status": "ACTIVE",
            "Team": {"orgId": org_id, "isDefault": True, "archivedAt": None},
        },
        include={"Team": True},
    )
    return min(
        (membership for membership in memberships if membership.Team is not None),
        key=lambda membership: _default_team_rank(membership.Team),
        default=None,
    )


def requires_org_permission(
    *actions: OrgAction,
):
    """Factory returning a FastAPI dependency that enforces org-level permissions.

    The request is allowed only if the user holds **all** listed actions.

    Example::

        @router.delete("/org/{org_id}")
        async def delete_org(
            ctx: RequestContext = Security(requires_org_permission(OrgAction.DELETE_ORG)),
        ):
            ...
    """

    async def _dependency(
        ctx: RequestContext = fastapi.Security(get_request_context),
    ) -> RequestContext:
        for action in actions:
            if not check_org_permission(ctx, action):
                raise fastapi.HTTPException(
                    status_code=403,
                    detail=f"Missing org permission: {action.value}",
                )
        return ctx

    return _dependency


def requires_team_permission(
    *actions: TeamAction,
):
    """Factory returning a FastAPI dependency that enforces workspace-level permissions.

    The user must be in a workspace context (team_id is set) and
    hold **all** listed actions.

    Example::

        @router.post("/workspace/{ws_id}/agents")
        async def create_agent(
            ctx: RequestContext = Security(
                requires_team_permission(TeamAction.CREATE_AGENTS)
            ),
        ):
            ...
    """

    async def _dependency(
        ctx: RequestContext = fastapi.Security(get_request_context),
    ) -> RequestContext:
        if ctx.team_id is None:
            raise fastapi.HTTPException(
                status_code=400,
                detail="Workspace context required for this action",
            )
        for action in actions:
            if not check_team_permission(ctx, action):
                raise fastapi.HTTPException(
                    status_code=403,
                    detail=f"Missing workspace permission: {action.value}",
                )
        return ctx

    return _dependency


def requires_resource_permission(
    org_action: OrgAction,
    team_action: TeamAction,
):
    """Factory returning a FastAPI dependency for routes that read or change
    an org's workflows, runs, library or marketplace submissions.

    In org-home context the user must hold *org_action*; in a team context,
    *team_action* in that team as well. Every member may do there what a plain
    member may, whatever other role they hold (the matrix in ``permissions``).

    Example::

        @router.get("/executions")
        async def list_executions(
            ctx: RequestContext = Security(
                requires_resource_permission(
                    OrgAction.VIEW_RESOURCES, TeamAction.VIEW_EXECUTIONS
                )
            ),
        ):
            ...
    """

    async def _dependency(
        ctx: RequestContext = fastapi.Security(get_request_context),
    ) -> RequestContext:
        if not check_org_permission(ctx, org_action):
            raise fastapi.HTTPException(
                status_code=403,
                detail="Your role in this organization doesn't allow this.",
            )
        if ctx.team_id is not None and not check_team_permission(ctx, team_action):
            raise fastapi.HTTPException(
                status_code=403,
                detail="Your role in this workspace doesn't allow this.",
            )
        return ctx

    return _dependency
