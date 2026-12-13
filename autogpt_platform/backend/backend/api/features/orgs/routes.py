"""Organization management API routes."""

from typing import Annotated

from autogpt_libs.auth import (
    get_request_context,
    get_user_id,
    requires_org_permission,
    requires_user,
)
from autogpt_libs.auth.models import RequestContext
from autogpt_libs.auth.permissions import OrgAction, check_org_permission
from fastapi import APIRouter, HTTPException, Security

from backend.api.org_rollout import org_rollout_cleanup

from . import db as org_db
from .member_runs import stop_member_runs
from .model import (
    CreateAliasRequest,
    CreateOrgRequest,
    OrgAliasResponse,
    OrgMemberResponse,
    OrgResponse,
    TransferOwnershipRequest,
    UpdateMemberRequest,
    UpdateOrgData,
    UpdateOrgRequest,
)
from .rollout import (
    org_collaboration_enabled,
    require_org_collaboration,
    require_org_creation,
)

router = APIRouter()


def _verify_org_path(ctx: RequestContext, org_id: str) -> None:
    """Ensure the authenticated user's active org matches the path parameter.

    Prevents authorization bypass where a user sends X-Org-Id for org A
    but targets org B in the URL path.
    """
    if ctx.org_id != org_id:
        raise HTTPException(403, detail="Not a member of this organization")


@router.post(
    "",
    summary="Create organization",
    tags=["orgs"],
    dependencies=[Security(requires_user)],
)
async def create_org(
    request: CreateOrgRequest,
    user_id: Annotated[str, Security(get_user_id)],
) -> OrgResponse:
    """Create a team organization owned by the caller. Needs organizations
    turned on for the caller's own account."""
    await require_org_creation(user_id)
    return await org_db.create_org(
        name=request.name,
        slug=request.slug,
        user_id=user_id,
        description=request.description,
    )


@router.get(
    "",
    summary="List user organizations",
    tags=["orgs"],
    dependencies=[Security(requires_user)],
)
async def list_orgs(
    user_id: Annotated[str, Security(get_user_id)],
) -> list[OrgResponse]:
    orgs = await org_db.list_user_orgs(user_id)
    # An account whose only organization is its personal one gets it as
    # before, without the gate being asked.
    if all(org.is_personal for org in orgs):
        return orgs
    if await org_collaboration_enabled(user_id):
        return orgs
    return [org for org in orgs if org.is_personal]


@router.get(
    "/{org_id}",
    summary="Get organization details",
    tags=["orgs"],
)
async def get_org(
    org_id: str,
    ctx: Annotated[RequestContext, Security(get_request_context)],
) -> OrgResponse:
    await require_org_collaboration(ctx.user_id)
    if ctx.org_id != org_id:
        raise HTTPException(403, detail="Not a member of this organization")
    return await org_db.get_org(org_id)


@router.patch(
    "/{org_id}",
    summary="Update organization",
    tags=["orgs"],
)
async def update_org(
    org_id: str,
    request: UpdateOrgRequest,
    ctx: Annotated[
        RequestContext,
        Security(requires_org_permission(OrgAction.RENAME_ORG)),
    ],
) -> OrgResponse:
    await require_org_collaboration(ctx.user_id)
    _verify_org_path(ctx, org_id)
    return await org_db.update_org(
        org_id,
        UpdateOrgData(
            name=request.name,
            slug=request.slug,
            description=request.description,
            avatar_url=request.avatar_url,
        ),
    )


@router.delete(
    "/{org_id}",
    summary="Delete organization",
    tags=["orgs"],
    status_code=204,
)
@org_rollout_cleanup
async def delete_org(
    org_id: str,
    ctx: Annotated[
        RequestContext,
        Security(requires_org_permission(OrgAction.DELETE_ORG)),
    ],
) -> None:
    _verify_org_path(ctx, org_id)
    await org_db.delete_org(org_id)


# --- Members ---

# A member joins only by accepting an invitation (invitation_routes.py).


@router.get(
    "/{org_id}/members",
    summary="List organization members",
    tags=["orgs"],
)
async def list_members(
    org_id: str,
    ctx: Annotated[RequestContext, Security(get_request_context)],
) -> list[OrgMemberResponse]:
    await require_org_collaboration(ctx.user_id)
    if ctx.org_id != org_id:
        raise HTTPException(403, detail="Not a member of this organization")
    return await org_db.list_org_members(org_id)


@router.patch(
    "/{org_id}/members/{uid}",
    summary="Update member role",
    tags=["orgs"],
)
async def update_member(
    org_id: str,
    uid: str,
    request: UpdateMemberRequest,
    ctx: Annotated[
        RequestContext,
        Security(requires_org_permission(OrgAction.MANAGE_MEMBERS)),
    ],
) -> OrgMemberResponse:
    await require_org_collaboration(ctx.user_id)
    _verify_org_path(ctx, org_id)
    if request.is_billing_manager is not None and not check_org_permission(
        ctx, OrgAction.MANAGE_BILLING
    ):
        raise HTTPException(
            403, detail=f"Missing org permission: {OrgAction.MANAGE_BILLING.value}"
        )
    return await org_db.update_org_member(
        org_id=org_id,
        user_id=uid,
        is_admin=request.is_admin,
        is_billing_manager=request.is_billing_manager,
    )


@router.delete(
    "/{org_id}/members/{uid}",
    summary="Remove member from organization",
    tags=["orgs"],
    status_code=204,
)
@org_rollout_cleanup
async def remove_member(
    org_id: str,
    uid: str,
    ctx: Annotated[
        RequestContext,
        Security(requires_org_permission(OrgAction.MANAGE_MEMBERS)),
    ],
) -> None:
    _verify_org_path(ctx, org_id)
    await org_db.remove_org_member(org_id, uid, requesting_user_id=ctx.user_id)
    await stop_member_runs(org_id, uid)


@router.post(
    "/{org_id}/transfer-ownership",
    summary="Transfer organization ownership",
    tags=["orgs"],
)
async def transfer_ownership(
    org_id: str,
    request: TransferOwnershipRequest,
    ctx: Annotated[
        RequestContext,
        Security(requires_org_permission(OrgAction.DELETE_ORG)),
    ],
) -> None:
    await require_org_collaboration(ctx.user_id)
    _verify_org_path(ctx, org_id)
    await org_db.transfer_ownership(org_id, ctx.user_id, request.new_owner_id)


# --- Aliases ---


@router.get(
    "/{org_id}/aliases",
    summary="List organization aliases",
    tags=["orgs"],
)
async def list_aliases(
    org_id: str,
    ctx: Annotated[RequestContext, Security(get_request_context)],
) -> list[OrgAliasResponse]:
    await require_org_collaboration(ctx.user_id)
    if ctx.org_id != org_id:
        raise HTTPException(403, detail="Not a member of this organization")
    return await org_db.list_org_aliases(org_id)


@router.post(
    "/{org_id}/aliases",
    summary="Create organization alias",
    tags=["orgs"],
)
async def create_alias(
    org_id: str,
    request: CreateAliasRequest,
    ctx: Annotated[
        RequestContext,
        Security(requires_org_permission(OrgAction.RENAME_ORG)),
    ],
) -> OrgAliasResponse:
    await require_org_collaboration(ctx.user_id)
    _verify_org_path(ctx, org_id)
    return await org_db.create_org_alias(org_id, request.alias_slug, ctx.user_id)
