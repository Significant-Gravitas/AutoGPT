"""
V2 External API - Tenancy resolution

Every v2 request acts inside exactly one organization, and optionally inside one
team within it. The tenant is bound to the credential: an API key is minted in
an org (`organizationId`) and may be pinned to a team (`teamIdRestriction`),
which is the same pair v1 external honours. A key with no org — every key
minted before orgs existed — acts in the caller's personal org, as does one
naming that org but no team, in its default team, where personal rows live.

A key that is not pinned to a team may select one per request with `X-Team-Id`,
matching the header the internal API uses. Without it, a key minted in a shared
org runs at org-home, which is what the web app does when no team is selected.

A key pinned to a team of a company org reaches only that team's rows, as the
web app shows them with that team selected: not the org's home, its other teams
or untagged rows. Every handler holds it there through the one rule in
`reaches`, used by `in_tenant` for a row read by id and `within_tenant` for a
listing, and passes `TenantContext.team_id_restriction` to its queries so pages
and counts agree. `backend/util/architecture_v2_team_scope_test.py` fails on a
route that does neither. A key in its owner's own personal scope is not held to
the personal org's default team, though one made in the app is stored pinned to
it: it reaches what its owner has in the personal org, untagged rows from before
orgs existed included, as the app shows a personal user.

Handlers depend on `require_permission`/`require_auth` from this module rather
than from `..middleware`, so no v2 endpoint can reach the database without a
membership-verified tenant.
"""

from collections.abc import Awaitable, Callable, Iterable
from typing import Literal, Optional, Protocol, TypeVar

from autogpt_libs.auth.dependencies import TEAM_HEADER_NAME
from fastapi import Header, HTTPException, Request, Security
from fastapi.security import HTTPAuthorizationCredentials
from prisma.enums import APIKeyPermission, GrantCapability
from pydantic import BaseModel
from starlette import status

from backend.api.external import middleware
from backend.api.org_rollout import CredentialScope, resolve_credential_scope
from backend.data.auth.base import APIAuthorizationInfo
from backend.data.db import prisma
from backend.data.entitlement import enforce_entitlement
from backend.data.grants import resolve_graph_grant
from backend.data.tenancy import resource_role_refusal
from backend.util.exceptions import NotAuthorizedError, NotFoundError

T = TypeVar("T", bound="TenantedRow")
OwnedT = TypeVar("OwnedT", bound="OwnedRow")


class TenantContext(BaseModel):
    """An authenticated caller with its organization and team resolved.

    Deliberately not an `APIAuthorizationInfo` subclass: `organization_id` is
    optional there and always resolved here, and a handler has no business
    reading a credential's hash metadata.
    """

    user_id: str
    scopes: list[APIKeyPermission]
    type: Literal["oauth", "api_key"]
    organization_id: str
    team_id: Optional[str] = None
    # The team of a company org the credential is pinned to, when it is: the
    # only team whose rows it reaches (`reaches`). Equal to `team_id` then;
    # None for a credential that isn't pinned, whatever team the request
    # selects, and for one in its owner's own personal scope.
    team_id_restriction: Optional[str] = None


async def require_auth(
    request: Request,
    api_key: Optional[str] = Security(middleware.api_key_header),
    bearer: Optional[HTTPAuthorizationCredentials] = Security(middleware.bearer_auth),
    requested_team: Optional[str] = Header(
        default=None,
        alias=TEAM_HEADER_NAME,
        description=(
            "Team to act in, within the organization the credentials belong to. "
            "Rejected for credentials already pinned to a team."
        ),
    ),
) -> TenantContext:
    """Require valid credentials, then resolve the tenant they act in.

    Every v2 route reaches this one dependency, so tests override it once and
    `tenancy_test` can assert no handler bypasses it.
    """
    auth = await middleware.resolve_request_auth(request.scope, api_key, bearer)
    if auth is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing authentication. Provide API key or access token.",
        )
    return await resolve_tenant(auth, requested_team)


def require_paid_permission(*permissions: APIKeyPermission):
    """`require_permission`, and a 402 for an account without an active plan.

    For routes that start work, store files or call out, as on the internal API.
    """
    check_permissions = require_permission(*permissions)

    async def check_plan(
        tenant: TenantContext = Security(check_permissions),
    ) -> TenantContext:
        await enforce_entitlement(tenant.user_id, tenant.organization_id)
        return tenant

    return check_plan


def require_permission(*permissions: APIKeyPermission):
    """Require the given scopes, and resolve the credential's tenant."""

    async def check_permissions(
        tenant: TenantContext = Security(
            require_auth, scopes=[p.value for p in permissions]
        ),
    ) -> TenantContext:
        if missing := [p for p in permissions if p not in tenant.scopes]:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Missing required permission(s): "
                f"{', '.join(p.value for p in missing)}",
            )
        return tenant

    return check_permissions


def require_billing_permission(*permissions: APIKeyPermission):
    """`require_permission`, for the organization's own wallet.

    An organization's credits are pooled, so the web app shows their balance,
    ledger and invoices only to its owner and billing managers; a credential
    acting in the organization is held to the same roles. In a personal
    organization the caller is always its owner.
    """

    async def check_billing_role(
        tenant: TenantContext = Security(require_permission(*permissions)),
    ) -> TenantContext:
        member = await prisma.orgmember.find_unique(
            where={
                "orgId_userId": {
                    "orgId": tenant.organization_id,
                    "userId": tenant.user_id,
                }
            }
        )
        if member is None or not (member.isOwner or member.isBillingManager):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    "Only the organization's owner or a billing manager can read "
                    "its credits"
                ),
            )
        return tenant

    return check_billing_role


# The permissions that reach the organization's workflows, runs, library and
# schedules. The MCP server holds a tool needing one to the caller's role, as
# `require_resource_permission` holds the REST routes.
RESOURCE_PERMISSIONS = frozenset(
    {
        APIKeyPermission.EXECUTE_GRAPH,
        APIKeyPermission.READ_GRAPH,
        APIKeyPermission.WRITE_GRAPH,
        APIKeyPermission.READ_LIBRARY,
        APIKeyPermission.WRITE_LIBRARY,
        APIKeyPermission.RUN_AGENT,
        APIKeyPermission.READ_RUN,
        APIKeyPermission.WRITE_RUN,
        APIKeyPermission.SHARE_RUN,
        APIKeyPermission.READ_RUN_REVIEW,
        APIKeyPermission.WRITE_RUN_REVIEW,
        APIKeyPermission.READ_SCHEDULE,
        APIKeyPermission.WRITE_SCHEDULE,
    }
)


def require_resource_permission(*permissions: APIKeyPermission):
    """`require_permission`, for the workflows, runs, library and schedules of
    the organization, and of the team when the request acts in one.

    The web app holds these to the caller's role there: a membership whose only
    role is billing manager covers spend, not these, and a credential acting
    there is held to the same. Such a credential keeps reading the
    organization's credits (`require_billing_permission`).
    """
    return _within_resource_role(require_permission(*permissions))


def require_paid_resource_permission(*permissions: APIKeyPermission):
    """`require_resource_permission`, and a 402 for an account without an
    active plan, as `require_paid_permission`."""
    return _within_resource_role(require_paid_permission(*permissions))


def _within_resource_role(
    check_permissions: Callable[..., Awaitable[TenantContext]],
):
    async def check_resource_role(
        tenant: TenantContext = Security(check_permissions),
    ) -> TenantContext:
        await assert_resource_role(tenant)
        return tenant

    return check_resource_role


async def assert_resource_role(tenant: TenantContext) -> None:
    """403 when the caller's role in the tenant's organization, or in its team,
    doesn't cover workflows, runs and the library (see
    `require_resource_permission`)."""
    if reason := await resource_role_refusal(
        tenant.user_id, tenant.organization_id, tenant.team_id
    ):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=reason)


async def resolve_tenant(
    auth: APIAuthorizationInfo, requested_team: Optional[str] = None
) -> TenantContext:
    """Resolve the org and team this request acts in, verifying membership."""
    scope = await resolve_credential_scope_of(auth)
    organization_id, team_id = scope.organization_id, scope.team_id
    if auth.team_id_restriction and team_id != auth.team_id_restriction:
        # A pinned credential resolves to its own team; anything else would
        # leave its reads unrestricted, so it is refused instead.
        raise NotAuthorizedError(
            f"These credentials are restricted to team {auth.team_id_restriction}"
        )

    if requested_team := (requested_team or "").strip():
        if auth.team_id_restriction and requested_team != auth.team_id_restriction:
            raise NotAuthorizedError(
                f"These credentials are restricted to team {auth.team_id_restriction}"
            )
        await _assert_active_team_member(auth.user_id, organization_id, requested_team)
        team_id = requested_team

    return TenantContext(
        user_id=auth.user_id,
        scopes=auth.scopes,
        type=auth.type,
        organization_id=organization_id,
        team_id=team_id,
        team_id_restriction=_team_restriction(auth, scope),
    )


def _team_restriction(
    auth: APIAuthorizationInfo, scope: CredentialScope
) -> Optional[str]:
    """The team the credential's reads are held to (`reaches`): the one it is
    pinned to in a company org.

    None in its owner's own personal scope, though a key made in the app is
    stored pinned to the personal org's default team: there it reaches what
    its owner has in the personal org, rows from before orgs existed included,
    as the app shows a personal user.
    """
    if scope.in_owners_personal_scope:
        return None
    return auth.team_id_restriction or None


class TenantedRow(Protocol):
    """Any resource row that records the organization and team it belongs to."""

    @property
    def organization_id(self) -> Optional[str]: ...

    @property
    def team_id(self) -> Optional[str]: ...


def reaches(
    auth: TenantContext, organization_id: Optional[str], team_id: Optional[str]
) -> bool:
    """Whether the credential reaches a row tagged with this organization and team.

    Never a row in another organization. Untagged rows (created before org
    tagging) stay visible to their owner, as everywhere else, except to a
    credential pinned to a team of a company organization
    (`TenantContext.team_id_restriction`): that reaches only its team's rows,
    as the web app shows them with that team selected, so not the
    organization's home, another team's or untagged ones.
    """
    # Schedules store an untagged organization as "".
    organization_id = organization_id or None
    if auth.team_id_restriction is not None:
        return (organization_id, team_id) == (
            auth.organization_id,
            auth.team_id_restriction,
        )
    return organization_id in (None, auth.organization_id)


async def reaches_or_shared(
    auth: TenantContext,
    organization_id: Optional[str],
    team_id: Optional[str],
    graph_id: str,
    graph_version: int,
) -> bool:
    """Whether the credential reaches a row of this workflow version tagged
    with this organization and team (`reaches`), or, for one pinned to a team,
    a row of its organization whose workflow version is shared with that team
    to view, as the web app's library shows it with that team selected."""
    if reaches(auth, organization_id, team_id):
        return True
    if auth.team_id_restriction is None or organization_id != auth.organization_id:
        return False
    grant = await resolve_graph_grant(
        auth.user_id,
        graph_id,
        capability=GrantCapability.VIEW,
        graph_version=graph_version,
        organization_id=auth.organization_id,
        team_id_restriction=auth.team_id_restriction,
    )
    return grant is not None


def in_tenant(resource: Optional[T], auth: TenantContext, what: str) -> T:
    """Return the resource, or 404 if it is missing or out of the credential's
    reach (`reaches`).

    Resolving the tenant is not enough on its own: the by-id lookups underneath
    v2 match on user id, so a key minted in one org would otherwise reach the
    same user's rows in another, and a key pinned to a team the same user's
    rows in the org's other teams. 404 rather than 403 — whether a resource
    exists elsewhere is not this credential's business.
    """
    if resource is None or not reaches(
        auth, resource.organization_id, resource.team_id
    ):
        raise NotFoundError(f"{what} not found")
    return resource


def within_tenant(resources: Iterable[T], auth: TenantContext) -> list[T]:
    """The resources among these the credential reaches (`reaches`), for a
    listing.

    A listing also passes `TenantContext.team_id_restriction` to its query, so
    its pages and counts hold only those rows; this keeps a row the query let
    through anyway out of the response.
    """
    return [r for r in resources if reaches(auth, r.organization_id, r.team_id)]


def pinned_scope(auth: TenantContext) -> tuple[Optional[str], Optional[str]]:
    """The organization and team a lookup by id narrows to: the credential's,
    for one pinned to a team, so it finds that team's row among the user's
    others; else (None, None), which leaves the lookup as it was. `in_tenant`
    judges the row it finds either way."""
    if auth.team_id_restriction is None:
        return None, None
    return auth.organization_id, auth.team_id_restriction


class OwnedRow(Protocol):
    """Any resource row that records the user who owns it: None for one its
    team or organization owns."""

    @property
    def user_id(self) -> str | None: ...


def owned_by_caller(resource: OwnedT, auth: TenantContext, what: str) -> OwnedT:
    """Return the resource, or 403 if another member of the org owns it.

    Org-visible reads show a colleague's rows; the writes beneath v2 match on
    the owner's id, so refuse before any of them runs. A row its team or the
    organization owns (no ``user_id``) is refused here too: a route that lets
    members change one checks their role there itself.
    """
    if resource.user_id is None:
        raise NotAuthorizedError(f"{what} belongs to a team or the organization")
    if resource.user_id != auth.user_id:
        raise NotAuthorizedError(
            f"{what} belongs to another member of this organization"
        )
    return resource


class CredentialTenancy(BaseModel):
    """Where a credential acts, independent of any request, and the team it
    is held to (`TenantContext.team_id_restriction`)."""

    organization_id: str
    team_id: Optional[str] = None
    team_id_restriction: Optional[str] = None


async def resolve_credential_tenancy(auth: APIAuthorizationInfo) -> CredentialTenancy:
    """The org and team a credential is bound to, independent of any request,
    and the team it is held to.

    Used by the MCP server, which authenticates outside the dependency chain
    and so cannot go through `resolve_tenant`.
    """
    scope = await resolve_credential_scope_of(auth)
    return CredentialTenancy(
        organization_id=scope.organization_id,
        team_id=scope.team_id,
        team_id_restriction=_team_restriction(auth, scope),
    )


async def resolve_credential_scope_of(auth: APIAuthorizationInfo) -> CredentialScope:
    """Where a credential acts (`resolve_credential_scope`), once its owner is
    checked to be an active member there."""
    if auth.organization_id:
        await _assert_active_org_member(auth.user_id, auth.organization_id)
        if auth.team_id_restriction:
            await _assert_active_team_member(
                auth.user_id, auth.organization_id, auth.team_id_restriction
            )
    try:
        return await resolve_credential_scope(
            auth.user_id, auth.organization_id, auth.team_id_restriction
        )
    except HTTPException as e:
        raise NotAuthorizedError(str(e.detail)) from e


async def _assert_active_org_member(user_id: str, organization_id: str) -> None:
    member = await prisma.orgmember.find_unique(
        where={"orgId_userId": {"orgId": organization_id, "userId": user_id}},
        include={"Org": True},
    )
    if member is None or member.status != "ACTIVE":
        raise NotAuthorizedError(
            "These credentials belong to an organization you are not an active "
            "member of"
        )
    if member.Org is not None and member.Org.deletedAt is not None:
        raise NotAuthorizedError("This organization has been deleted")


async def _assert_active_team_member(
    user_id: str, organization_id: str, team_id: str
) -> None:
    member = await prisma.teammember.find_unique(
        where={"teamId_userId": {"teamId": team_id, "userId": user_id}},
        include={"Team": True},
    )
    if (
        member is None
        or member.status != "ACTIVE"
        or (member.Team is not None and member.Team.archivedAt is not None)
    ):
        raise NotAuthorizedError(f"You are not an active member of team {team_id}")
    if member.Team is None or member.Team.orgId != organization_id:
        raise NotAuthorizedError(
            f"Team {team_id} does not belong to the organization these credentials "
            "act in"
        )
