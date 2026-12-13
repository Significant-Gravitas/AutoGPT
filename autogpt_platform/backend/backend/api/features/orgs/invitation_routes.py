"""Invitation API routes for organization membership."""

import logging
from datetime import datetime, timedelta, timezone
from typing import Annotated

from autogpt_libs.auth import get_user_id, requires_org_permission, requires_user
from autogpt_libs.auth.models import RequestContext
from autogpt_libs.auth.permissions import OrgAction, check_org_permission
from fastapi import APIRouter, HTTPException, Security
from prisma.errors import UniqueViolationError
from prisma.models import OrgInvitation

from backend.api.org_rollout import org_rollout_cleanup
from backend.data.db import prisma
from backend.util.exceptions import NotFoundError

from . import db as org_db
from .model import CreateInvitationRequest, InvitationCreateResponse, InvitationResponse
from .rollout import require_org_collaboration

logger = logging.getLogger(__name__)

router = APIRouter()

INVITATION_TTL_DAYS = 7

# A personal organization bills only its owner, so a member could join one but
# never run anything there.
PERSONAL_ORG_INVITE_REFUSED = (
    "A personal organization has a single member. Create a team "
    "organization to invite people."
)
PERSONAL_ORG_JOIN_REFUSED = (
    "This invitation is to a personal organization, which has a single "
    "member. Ask the sender to invite you to a team organization."
)
BILLING_INVITE_LAPSED = (
    "The sender of this invitation can no longer make you a billing manager. "
    "Ask an owner to invite you again."
)


def _verify_org_path(ctx: RequestContext, org_id: str) -> None:
    """Ensure the authenticated user's active org matches the path parameter."""
    if ctx.org_id != org_id:
        raise HTTPException(403, detail="Not a member of this organization")


# --- Org-scoped invitation endpoints (under /api/orgs/{org_id}/invitations) ---

org_router = APIRouter()


@org_router.post(
    "",
    summary="Create invitation",
    tags=["orgs", "invitations"],
)
async def create_invitation(
    org_id: str,
    request: CreateInvitationRequest,
    ctx: Annotated[
        RequestContext,
        Security(requires_org_permission(OrgAction.MANAGE_MEMBERS)),
    ],
) -> InvitationCreateResponse:
    await require_org_collaboration(ctx.user_id)
    _verify_org_path(ctx, org_id)
    if request.is_billing_manager and not check_org_permission(
        ctx, OrgAction.MANAGE_BILLING
    ):
        raise HTTPException(
            403, detail=f"Missing org permission: {OrgAction.MANAGE_BILLING.value}"
        )

    org = await prisma.organization.find_unique(where={"id": org_id})
    if org is not None and org.isPersonal:
        raise HTTPException(409, detail=PERSONAL_ORG_INVITE_REFUSED)

    # Reject team IDs outside this org at create time. The accept path's
    # add_team_member re-validates (and silently skips failures), so
    # without this check a poisoned invitation would fail silently at
    # accept instead of loudly at create.
    team_ids = list(dict.fromkeys(request.team_ids))
    if team_ids:
        teams = await prisma.team.find_many(where={"id": {"in": team_ids}})
        valid_ids = {t.id for t in teams if t.orgId == org_id and t.archivedAt is None}
        invalid = [t for t in team_ids if t not in valid_ids]
        if invalid:
            raise HTTPException(
                400,
                detail=f"Teams not found in this organization: {invalid}",
            )

    expires_at = datetime.now(timezone.utc) + timedelta(days=INVITATION_TTL_DAYS)

    invitation = await prisma.orginvitation.create(
        data={
            "orgId": org_id,
            "email": request.email,
            "isAdmin": request.is_admin,
            "isBillingManager": request.is_billing_manager,
            "expiresAt": expires_at,
            "invitedByUserId": ctx.user_id,
            "teamIds": team_ids,
        }
    )

    # TODO: Send email via Postmark with invitation link
    # link = f"{frontend_base_url}/org/invite/{invitation.token}"

    return InvitationCreateResponse.from_db(invitation)


@org_router.get(
    "",
    summary="List pending invitations",
    tags=["orgs", "invitations"],
)
async def list_invitations(
    org_id: str,
    ctx: Annotated[
        RequestContext,
        Security(requires_org_permission(OrgAction.MANAGE_MEMBERS)),
    ],
) -> list[InvitationResponse]:
    await require_org_collaboration(ctx.user_id)
    _verify_org_path(ctx, org_id)
    invitations = await prisma.orginvitation.find_many(
        where={
            "orgId": org_id,
            "acceptedAt": None,
            "revokedAt": None,
            "expiresAt": {"gt": datetime.now(timezone.utc)},
        },
        order={"createdAt": "desc"},
    )
    return [InvitationResponse.from_db(inv) for inv in invitations]


@org_router.delete(
    "/{invitation_id}",
    summary="Revoke invitation",
    tags=["orgs", "invitations"],
    status_code=204,
)
@org_rollout_cleanup
async def revoke_invitation(
    org_id: str,
    invitation_id: str,
    ctx: Annotated[
        RequestContext,
        Security(requires_org_permission(OrgAction.MANAGE_MEMBERS)),
    ],
) -> None:
    _verify_org_path(ctx, org_id)
    invitation = await prisma.orginvitation.find_unique(where={"id": invitation_id})
    if invitation is None or invitation.orgId != org_id:
        raise NotFoundError(f"Invitation {invitation_id} not found")

    await prisma.orginvitation.update(
        where={"id": invitation_id},
        data={"revokedAt": datetime.now(timezone.utc)},
    )


# --- Token-based endpoints (under /api/invitations) ---


@router.post(
    "/{token}/accept",
    summary="Accept invitation",
    tags=["invitations"],
    dependencies=[Security(requires_user)],
)
async def accept_invitation(
    token: str,
    user_id: Annotated[str, Security(get_user_id)],
) -> dict:
    invitation = await prisma.orginvitation.find_unique(
        where={"token": token}, include={"Org": True}
    )
    if invitation is None:
        raise NotFoundError("Invitation not found")
    if invitation.acceptedAt is not None:
        raise HTTPException(400, detail="Invitation already accepted")
    if invitation.revokedAt is not None:
        raise HTTPException(400, detail="Invitation has been revoked")
    if invitation.expiresAt < datetime.now(timezone.utc):
        raise HTTPException(400, detail="Invitation has expired")

    if invitation.Org is None or invitation.Org.deletedAt is not None:
        raise NotFoundError("Invitation not found")

    # Verify the accepting user's email matches the invitation
    accepting_user = await prisma.user.find_unique(where={"id": user_id})
    if accepting_user is None:
        raise HTTPException(401, detail="User not found")
    if accepting_user.email.lower() != invitation.email.lower():
        raise HTTPException(
            403,
            detail="This invitation was sent to a different email address",
        )

    # Left pending, not revoked: it can be accepted if the owner converts the
    # org to a team.
    if invitation.Org.isPersonal:
        raise HTTPException(409, detail=PERSONAL_ORG_JOIN_REFUSED)
    if invitation.isBillingManager and not await _inviter_may_grant_billing(invitation):
        raise HTTPException(409, detail=BILLING_INVITE_LAPSED)

    # Joining needs organizations on for the account. A cached no may be older
    # than the invitation, which can itself turn them on, so it is asked again.
    await require_org_collaboration(user_id, recheck_refusal=True)

    # Add user to org (idempotent — handles race condition from concurrent accepts)
    try:
        await org_db.add_org_member(
            org_id=invitation.orgId,
            user_id=user_id,
            is_admin=invitation.isAdmin,
            is_billing_manager=invitation.isBillingManager,
            invited_by=invitation.invitedByUserId,
        )
    except UniqueViolationError:
        # User is already a member — treat as success (idempotent)
        pass

    # Add to specified workspaces. Failures are non-fatal (a team may have
    # been deleted between invite and accept) but must not be silent — the
    # user ends up an org member without the team access the invite
    # promised, which support needs to be able to trace.
    live_team_ids: set[str] = set()
    if invitation.teamIds:
        teams = await prisma.team.find_many(
            where={"id": {"in": invitation.teamIds}, "archivedAt": None}
        )
        live_team_ids = {t.id for t in teams}
    for ws_id in dict.fromkeys(invitation.teamIds):
        if ws_id not in live_team_ids:
            logger.warning(
                "Invitation accept: team %s in org %s is archived or gone; "
                "skipping it",
                ws_id,
                invitation.orgId,
            )
            continue
        try:
            from . import team_db as team_db

            await team_db.add_team_member(
                ws_id=ws_id,
                user_id=user_id,
                org_id=invitation.orgId,
                invited_by=invitation.invitedByUserId,
            )
        except Exception:
            logger.warning(
                "Invitation accept: failed to add user %s to team %s in "
                "org %s (team deleted?); continuing with org membership",
                user_id,
                ws_id,
                invitation.orgId,
                exc_info=True,
            )

    # Mark invitation as accepted
    await prisma.orginvitation.update(
        where={"id": invitation.id},
        data={"acceptedAt": datetime.now(timezone.utc), "targetUserId": user_id},
    )

    return {"orgId": invitation.orgId, "message": "Invitation accepted"}


async def _inviter_may_grant_billing(invitation: OrgInvitation) -> bool:
    """Whether the invitation's sender holds MANAGE_BILLING in its org right now."""
    inviter = await prisma.orgmember.find_first(
        where={
            "orgId": invitation.orgId,
            "userId": invitation.invitedByUserId,
            "status": "ACTIVE",
        }
    )
    return inviter is not None and (inviter.isOwner or inviter.isBillingManager)


@router.post(
    "/{token}/decline",
    summary="Decline invitation",
    tags=["invitations"],
    dependencies=[Security(requires_user)],
    status_code=204,
)
@org_rollout_cleanup
async def decline_invitation(
    token: str,
    user_id: Annotated[str, Security(get_user_id)],
) -> None:
    invitation = await prisma.orginvitation.find_unique(
        where={"token": token}, include={"Org": True}
    )
    if invitation is None:
        raise NotFoundError("Invitation not found")

    # State checks — same as accept_invitation
    if invitation.acceptedAt is not None:
        raise HTTPException(400, detail="Invitation already accepted")
    if invitation.revokedAt is not None:
        raise HTTPException(400, detail="Invitation already revoked")
    if invitation.expiresAt < datetime.now(timezone.utc):
        raise HTTPException(400, detail="Invitation has expired")

    if invitation.Org is None or invitation.Org.deletedAt is not None:
        raise NotFoundError("Invitation not found")

    # Verify the declining user's email matches the invitation
    declining_user = await prisma.user.find_unique(where={"id": user_id})
    if declining_user is None:
        raise HTTPException(401, detail="User not found")
    if declining_user.email.lower() != invitation.email.lower():
        raise HTTPException(
            403, detail="This invitation was sent to a different email address"
        )

    await prisma.orginvitation.update(
        where={"id": invitation.id},
        data={"revokedAt": datetime.now(timezone.utc)},
    )


@router.get(
    "/pending",
    summary="List pending invitations for current user",
    tags=["invitations"],
    dependencies=[Security(requires_user)],
)
async def list_pending_for_user(
    user_id: Annotated[str, Security(get_user_id)],
) -> list[InvitationResponse]:
    # A cached no is read again, as accepting does: the invitation itself can
    # turn organizations on for the person it invites.
    await require_org_collaboration(user_id, recheck_refusal=True)
    # Get user's email
    user = await prisma.user.find_unique(where={"id": user_id})
    if user is None:
        return []

    invitations = await prisma.orginvitation.find_many(
        where={
            "email": user.email.lower(),
            "acceptedAt": None,
            "revokedAt": None,
            "expiresAt": {"gt": datetime.now(timezone.utc)},
            "Org": {"is": {"deletedAt": None}},
        },
        order={"createdAt": "desc"},
    )
    return [InvitationResponse.from_db(inv) for inv in invitations]
