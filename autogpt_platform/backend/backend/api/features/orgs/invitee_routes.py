"""What an invitee does with an invitation (under /api/invitations): read it
through its link, and accept or decline it by id from their own list, so a
lost email isn't the end of it. Accepting itself is invitation_routes.py's."""

import asyncio
from typing import Annotated

from autogpt_libs.auth import get_user_id, requires_user
from fastapi import APIRouter, HTTPException, Security
from prisma.models import OrgInvitation, User

from backend.api.org_rollout import org_rollout_cleanup
from backend.data.db import prisma
from backend.data.proven_email import has_proven_email
from backend.util.exceptions import NotFoundError

from .invitation_routes import (
    decline_loaded_invitation,
    invitation_expired,
    join_from_invitation,
)
from .model import (
    InvitationAcceptResponse,
    InvitationDetailsResponse,
    InvitationStatus,
)
from .rollout import org_collaboration_enabled, require_org_collaboration

router = APIRouter()

ORG_CLOSED_TO_INVITEES = (
    "This organization can't take new members right now. Ask the person who "
    "invited you."
)
# The link may come by hand, from an install that sends no email.
EMAIL_NOT_PROVEN = (
    "Verify your email address to answer invitations here, or open the "
    "invitation's link. If it makes you an admin or billing manager and you "
    "can't verify your address, ask whoever invited you to invite you as a "
    "member and then give you the role."
)


@router.get(
    "/{token}/details",
    summary="Get invitation details",
    dependencies=[Security(requires_user)],
    responses={
        403: {"description": "The organization isn't taking new members"},
        404: {"description": "No invitation has this token"},
    },
)
async def get_invitation_details(
    token: str,
    user_id: Annotated[str, Security(get_user_id)],
) -> InvitationDetailsResponse:
    """What an invitation's link shows the signed-in account. An account it
    wasn't sent to sees only which organization it is for and, partly, the
    address it went to, so it knows which account to sign in with; and, as
    a member of that organization already, how to open it."""
    invitation = await prisma.orginvitation.find_unique(
        where={"token": token}, include={"Org": True}
    )
    if (
        invitation is None
        or invitation.Org is None
        or invitation.Org.deletedAt is not None
    ):
        raise NotFoundError("Invitation not found")
    user = await prisma.user.find_unique(where={"id": user_id})
    if user is None:
        raise HTTPException(401, detail="User not found")
    matches = user.email.lower() == invitation.email.lower()
    status = _status(invitation)
    if (
        matches
        and status == "pending"
        and not await org_collaboration_enabled(user_id, recheck_refusal=True)
    ):
        raise HTTPException(403, detail=ORG_CLOSED_TO_INVITEES)
    member, inviter = await asyncio.gather(
        prisma.orgmember.find_unique(
            where={"orgId_userId": {"orgId": invitation.orgId, "userId": user_id}}
        ),
        prisma.user.find_unique(where={"id": invitation.invitedByUserId}),
    )
    is_member = member is not None and member.status == "ACTIVE"
    if not matches:
        return InvitationDetailsResponse(
            org_id=invitation.orgId if is_member else None,
            org_name=invitation.Org.name,
            invited_by=None,
            email=_partly_hidden(invitation.email),
            email_matches=False,
            status=None,
            is_member=is_member,
            is_admin=None,
            is_billing_manager=None,
            expires_at=None,
        )
    return InvitationDetailsResponse(
        org_id=invitation.orgId,
        org_name=invitation.Org.name,
        invited_by=_inviter_label(inviter),
        email=invitation.email,
        email_matches=True,
        status=status,
        is_member=is_member,
        is_admin=invitation.isAdmin,
        is_billing_manager=invitation.isBillingManager,
        expires_at=invitation.expiresAt,
    )


@router.post(
    "/by-id/{invitation_id}/accept",
    summary="Accept invitation by id",
    dependencies=[Security(requires_user)],
    responses={
        403: {"description": "The account hasn't proved its email is its own"},
        404: {"description": "No invitation with this id was sent to this account"},
    },
)
async def accept_invitation_by_id(
    invitation_id: str,
    user_id: Annotated[str, Security(get_user_id)],
) -> InvitationAcceptResponse:
    await require_org_collaboration(user_id, recheck_refusal=True)
    invitation = await _own_invitation(invitation_id, user_id)
    return await join_from_invitation(invitation, user_id)


@router.post(
    "/by-id/{invitation_id}/decline",
    summary="Decline invitation by id",
    dependencies=[Security(requires_user)],
    status_code=204,
    responses={
        403: {"description": "The account hasn't proved its email is its own"},
        404: {"description": "No invitation with this id was sent to this account"},
    },
)
@org_rollout_cleanup
async def decline_invitation_by_id(
    invitation_id: str,
    user_id: Annotated[str, Security(get_user_id)],
) -> None:
    invitation = await _own_invitation(invitation_id, user_id)
    await decline_loaded_invitation(invitation, user_id)


async def _own_invitation(invitation_id: str, user_id: str) -> OrgInvitation:
    """An invitation sent to the signed-in account's address. Anyone else's is
    not found: an id, unlike a link's token, proves nothing about who holds
    it. Without the link, the account must also have proved the address is
    its own, or anyone signing up with it could take the invitation."""
    invitation = await prisma.orginvitation.find_unique(
        where={"id": invitation_id}, include={"Org": True}
    )
    user = await prisma.user.find_unique(where={"id": user_id})
    if (
        invitation is None
        or user is None
        or invitation.email.lower() != user.email.lower()
    ):
        raise NotFoundError("Invitation not found")
    if not await has_proven_email(user_id, invitation.email):
        raise HTTPException(403, detail=EMAIL_NOT_PROVEN)
    return invitation


def _status(invitation: OrgInvitation) -> InvitationStatus:
    if invitation.acceptedAt is not None:
        return "accepted"
    if invitation.revokedAt is not None:
        return "revoked"
    if invitation_expired(invitation):
        return "expired"
    return "pending"


def _inviter_label(inviter: User | None) -> str | None:
    """Who sent the invitation, as the invitee sees them: their name, or else
    their address."""
    if inviter is None:
        return None
    return inviter.name or inviter.email


def _partly_hidden(email: str) -> str:
    local, _, domain = email.partition("@")
    return f"{local[:1]}•••@{domain}" if domain else "•••"
