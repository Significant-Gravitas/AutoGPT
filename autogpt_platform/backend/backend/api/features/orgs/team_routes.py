"""Workspace management API routes (nested under /api/orgs/{org_id}/workspaces)."""

from typing import Annotated

from autogpt_libs.auth import get_request_context, requires_org_permission
from autogpt_libs.auth.models import RequestContext
from autogpt_libs.auth.permissions import OrgAction, check_org_permission
from fastapi import APIRouter, HTTPException, Security

from backend.api.org_rollout import org_rollout_cleanup
from backend.util.exceptions import NotFoundError

from . import db as org_db
from . import team_db as team_db
from .rollout import org_collaboration_enabled, require_org_collaboration
from .team_model import (
    AddTeamMemberRequest,
    CreateTeamRequest,
    TeamMemberResponse,
    TeamResponse,
    UpdateTeamMemberRequest,
    UpdateTeamRequest,
)

router = APIRouter()


async def _authorize_team_management(
    ctx: RequestContext, org_id: str, ws_id: str
) -> None:
    """Authorize a management action against the target workspace from the URL path.

    Independent of the caller's active team (X-Team-Id): allowed when the caller
    administers the target workspace directly, or holds org-level MANAGE_WORKSPACES
    over the org that owns it. The target workspace must belong to the path org.
    """
    if ctx.org_id != org_id:
        raise HTTPException(403, detail="Not a member of this organization")
    await team_db.get_team(ws_id, expected_org_id=org_id)
    if check_org_permission(ctx, OrgAction.MANAGE_WORKSPACES):
        return
    if await team_db.is_admin_of_team(ws_id, ctx.user_id):
        return
    raise HTTPException(
        403, detail="Must be a workspace admin or org admin to manage this workspace"
    )


@router.post(
    "",
    summary="Create workspace",
    tags=["orgs", "workspaces"],
)
async def create_team(
    org_id: str,
    request: CreateTeamRequest,
    ctx: Annotated[
        RequestContext,
        Security(requires_org_permission(OrgAction.CREATE_WORKSPACES)),
    ],
) -> TeamResponse:
    await require_org_collaboration(ctx.user_id)
    if ctx.org_id != org_id:
        raise HTTPException(403, detail="Not a member of this organization")
    return await team_db.create_team(
        org_id=org_id,
        name=request.name,
        user_id=ctx.user_id,
        description=request.description,
        join_policy=request.join_policy,
    )


@router.get(
    "",
    summary="List workspaces",
    tags=["orgs", "workspaces"],
)
async def list_teams(
    org_id: str,
    ctx: Annotated[RequestContext, Security(get_request_context)],
) -> list[TeamResponse]:
    if ctx.org_id != org_id:
        raise HTTPException(403, detail="Not a member of this organization")
    teams = await team_db.list_teams(org_id, ctx.user_id)
    if await org_collaboration_enabled(ctx.user_id):
        return teams
    # Without organizations, the personal organization's default team.
    _, default_team_id = await org_db.get_user_default_team(ctx.user_id)
    return [team for team in teams if team.id == default_team_id]


@router.get(
    "/{ws_id}",
    summary="Get workspace details",
    tags=["orgs", "workspaces"],
)
async def get_team(
    org_id: str,
    ws_id: str,
    ctx: Annotated[RequestContext, Security(get_request_context)],
) -> TeamResponse:
    await require_org_collaboration(ctx.user_id)
    return await _get_visible_team(ctx, org_id, ws_id)


@router.patch(
    "/{ws_id}",
    summary="Update workspace",
    tags=["orgs", "workspaces"],
)
async def update_team(
    org_id: str,
    ws_id: str,
    request: UpdateTeamRequest,
    ctx: Annotated[RequestContext, Security(get_request_context)],
) -> TeamResponse:
    await require_org_collaboration(ctx.user_id)
    await _authorize_team_management(ctx, org_id, ws_id)
    return await team_db.update_team(
        ws_id,
        {
            "name": request.name,
            "description": request.description,
            "joinPolicy": request.join_policy,
        },
    )


@router.delete(
    "/{ws_id}",
    summary="Delete workspace",
    tags=["orgs", "workspaces"],
    status_code=204,
)
@org_rollout_cleanup
async def delete_team(
    org_id: str,
    ws_id: str,
    ctx: Annotated[
        RequestContext,
        Security(requires_org_permission(OrgAction.MANAGE_WORKSPACES)),
    ],
) -> None:
    # Deliberate asymmetry with _authorize_team_management: team admins may
    # rename a team and manage its members, but deletion is destructive and
    # stays org-admin-only (MANAGE_WORKSPACES).
    #
    # MANAGE_WORKSPACES only proves the caller administers their *active*
    # org (ctx.org_id); without this guard an admin of org A could delete
    # a workspace in org B (the permission passes, and get_team only checks
    # the workspace is in the path org). Mirror every sibling route.
    if ctx.org_id != org_id:
        raise HTTPException(403, detail="Not a member of this organization")
    await team_db.get_team(ws_id, expected_org_id=org_id)
    await team_db.delete_team(ws_id)


@router.post(
    "/{ws_id}/join",
    summary="Self-join open workspace",
    tags=["orgs", "workspaces"],
)
async def join_team(
    org_id: str,
    ws_id: str,
    ctx: Annotated[RequestContext, Security(get_request_context)],
) -> TeamResponse:
    await require_org_collaboration(ctx.user_id)
    if ctx.org_id != org_id:
        raise HTTPException(403, detail="Not a member of this organization")
    return await team_db.join_team(ws_id, ctx.user_id, org_id)


@router.post(
    "/{ws_id}/leave",
    summary="Leave workspace",
    tags=["orgs", "workspaces"],
    status_code=204,
)
@org_rollout_cleanup
async def leave_team(
    org_id: str,
    ws_id: str,
    ctx: Annotated[RequestContext, Security(get_request_context)],
) -> None:
    if ctx.org_id != org_id:
        raise HTTPException(403, detail="Not a member of this organization")
    await team_db.leave_team(ws_id, ctx.user_id)


# --- Members ---


@router.get(
    "/{ws_id}/members",
    summary="List workspace members",
    tags=["orgs", "workspaces"],
)
async def list_members(
    org_id: str,
    ws_id: str,
    ctx: Annotated[RequestContext, Security(get_request_context)],
) -> list[TeamMemberResponse]:
    await require_org_collaboration(ctx.user_id)
    await _get_visible_team(ctx, org_id, ws_id)
    return await team_db.list_team_members(ws_id)


@router.post(
    "/{ws_id}/members",
    summary="Add member to workspace",
    tags=["orgs", "workspaces"],
)
async def add_member(
    org_id: str,
    ws_id: str,
    request: AddTeamMemberRequest,
    ctx: Annotated[RequestContext, Security(get_request_context)],
) -> TeamMemberResponse:
    await require_org_collaboration(ctx.user_id)
    await _authorize_team_management(ctx, org_id, ws_id)
    # Only someone who may manage the team learns whether the person they add
    # has organizations on.
    if not await org_collaboration_enabled(request.user_id):
        raise HTTPException(
            403, detail="Organizations are not enabled for the account you're adding"
        )
    return await team_db.add_team_member(
        ws_id=ws_id,
        user_id=request.user_id,
        org_id=org_id,
        is_admin=request.is_admin,
        is_billing_manager=request.is_billing_manager,
        invited_by=ctx.user_id,
    )


@router.patch(
    "/{ws_id}/members/{uid}",
    summary="Update workspace member role",
    tags=["orgs", "workspaces"],
)
async def update_member(
    org_id: str,
    ws_id: str,
    uid: str,
    request: UpdateTeamMemberRequest,
    ctx: Annotated[RequestContext, Security(get_request_context)],
) -> TeamMemberResponse:
    await require_org_collaboration(ctx.user_id)
    await _authorize_team_management(ctx, org_id, ws_id)
    return await team_db.update_team_member(
        ws_id=ws_id,
        user_id=uid,
        is_admin=request.is_admin,
        is_billing_manager=request.is_billing_manager,
    )


@router.delete(
    "/{ws_id}/members/{uid}",
    summary="Remove member from workspace",
    tags=["orgs", "workspaces"],
    status_code=204,
)
@org_rollout_cleanup
async def remove_member(
    org_id: str,
    ws_id: str,
    uid: str,
    ctx: Annotated[RequestContext, Security(get_request_context)],
) -> None:
    await _authorize_team_management(ctx, org_id, ws_id)
    await team_db.remove_team_member(ws_id, uid)


async def _get_visible_team(
    ctx: RequestContext, org_id: str, ws_id: str
) -> TeamResponse:
    """The workspace from the URL path, for a caller who may see it.

    An OPEN workspace, one the caller is an active member of, or any for a
    caller with org-level MANAGE_WORKSPACES; any other answers like an unknown id.
    """
    if ctx.org_id != org_id:
        raise HTTPException(403, detail="Not a member of this organization")
    team = await team_db.get_team(ws_id, expected_org_id=org_id)
    if (
        team.join_policy == "OPEN"
        or check_org_permission(ctx, OrgAction.MANAGE_WORKSPACES)
        or await team_db.is_member_of_team(ws_id, ctx.user_id)
    ):
        return team
    raise NotFoundError(f"Workspace {ws_id} not found")
