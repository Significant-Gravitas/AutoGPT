"""Invitation API routes for organization membership."""

import logging
from datetime import datetime, timedelta, timezone
from typing import Annotated
from uuid import uuid4

from autogpt_libs.auth import get_user_id, requires_org_permission, requires_user
from autogpt_libs.auth.models import RequestContext
from autogpt_libs.auth.permissions import OrgAction, check_org_permission
from fastapi import APIRouter, HTTPException, Query, Security
from prisma import Prisma
from prisma.errors import UniqueViolationError
from prisma.models import OrgInvitation, User
from prisma.types import OrgInvitationWhereInput

from backend.api.live_auth import requires_live_org_permission
from backend.api.org_rollout import org_rollout_cleanup
from backend.data.db import execute_raw_with_schema, prisma, transaction
from backend.data.org_access import forget_org_access_best_effort
from backend.data.proven_email import has_proven_email
from backend.data.tenancy import lock_live_org_permission_scope
from backend.util.exceptions import NotFoundError

from . import general_team
from .db import (
    TooManyOrganizationsError,
    check_membership_count,
    lock_org_membership,
)
from .invitation_email import invitation_join_url, send_invitation_email
from .invitation_limits import check_invitation_rate
from .invitation_list import described
from .invitation_refusal import NOT_SENT, InvitationRefusedError, refused_with
from .model import (
    CreateInvitationRequest,
    InvitationAcceptResponse,
    InvitationCreateResponse,
    InvitationResponse,
    UserInvitationResponse,
)
from .roles import require_owner_for_role_change, require_owner_for_role_holder
from .rollout import (
    COLLABORATION_REFUSED,
    org_collaboration_enabled,
    require_org_collaboration,
)
from .seats import assert_free_seat

logger = logging.getLogger(__name__)

router = APIRouter()

INVITATION_TTL_DAYS = 7

# A personal organization bills only its owner, so a member could join one but
# never run anything there.
PERSONAL_ORG_INVITE_REFUSED = (
    "A personal organization has a single member. Create a team "
    "organization to invite people."
)
# An install that doesn't verify addresses has accounts that never can, so the
# refusal also says the way round.
ROLE_INVITATION_NEEDS_A_PROVEN_EMAIL = (
    "Verify your email address to accept an invitation that makes you an admin "
    "or billing manager, or ask whoever invited you to invite you as a member "
    "and then give you the role."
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


async def _get_org_invitation(
    org_id: str, invitation_id: str, client: Prisma | None = None
) -> OrgInvitation:
    """Load an invitation, enforcing that it belongs to `org_id`.

    Cross-org lookups are reported as "not found" rather than "forbidden" so
    the endpoint does not leak the existence of other orgs' invitations.
    """
    db = client or prisma
    invitation = await db.orginvitation.find_unique(where={"id": invitation_id})
    if invitation is None or invitation.orgId != org_id:
        raise NotFoundError(f"Invitation {invitation_id} not found")
    return invitation


def invitation_expired(invitation: OrgInvitation) -> bool:
    """Whether *invitation* has run out. Its last instant counts as run out,
    as it does for the queries that keep only ``expiresAt > now``."""
    return invitation.expiresAt <= datetime.now(timezone.utc)


def _reject_if_not_pending(invitation: OrgInvitation) -> None:
    """Reject invitations that are no longer actionable (expiry is allowed)."""
    if invitation.acceptedAt is not None:
        raise HTTPException(400, detail="Invitation already accepted")
    if invitation.revokedAt is not None:
        raise HTTPException(400, detail="Invitation was revoked")


async def _lock_invitation_admin(
    client: Prisma,
    org_id: str,
    actor_user_id: str,
    target_user_id: str | None = None,
) -> RequestContext:
    """Lock the org's membership and return the inviter's live context."""
    actor = await lock_live_org_permission_scope(
        client,
        actor_user_id,
        org_id,
        OrgAction.MANAGE_MEMBERS,
        [target_user_id] if target_user_id is not None else None,
    )
    if actor is None:
        raise HTTPException(403, detail="Organization admin access was revoked")
    return actor


PERSONAL_ORG_INVITE_REFUSED = (
    "A personal organization has a single member. Create a team "
    "organization to invite people."
)


# --- Org-scoped invitation endpoints (under /api/orgs/{org_id}/invitations) ---

org_router = APIRouter()


@org_router.post(
    "",
    summary="Create invitation",
    tags=["orgs", "invitations"],
    responses=NOT_SENT,
)
async def create_invitation(
    org_id: str,
    request: CreateInvitationRequest,
    ctx: Annotated[
        RequestContext,
        Security(requires_org_permission(OrgAction.MANAGE_MEMBERS)),
    ],
) -> InvitationCreateResponse:
    _verify_org_path(ctx, org_id)
    if request.is_billing_manager and not check_org_permission(
        ctx, OrgAction.MANAGE_BILLING
    ):
        raise HTTPException(
            403, detail=f"Missing org permission: {OrgAction.MANAGE_BILLING.value}"
        )
    await require_org_collaboration(ctx.user_id)
    await check_invitation_rate(org_id)
    return await _create_invitation_locked(org_id, request, ctx.user_id)


async def _create_invitation_locked(
    org_id: str, request: CreateInvitationRequest, user_id: str
) -> InvitationCreateResponse:

    email = request.email.strip().lower()
    # An invitation stores each team once.
    team_ids = list(dict.fromkeys(request.team_ids))
    preliminary_target = await prisma.user.find_first(
        where={"email": {"equals": email, "mode": "insensitive"}}
    )
    try:
        async with transaction() as tx:
            actor = await _lock_invitation_admin(
                tx,
                org_id,
                user_id,
                preliminary_target.id if preliminary_target is not None else None,
            )
            require_owner_for_role_change(
                actor,
                is_admin=False,
                is_billing_manager=False,
                wants_admin=request.is_admin,
                wants_billing_manager=request.is_billing_manager,
            )
            org = await tx.organization.find_unique(where={"id": org_id})
            if org is not None and org.isPersonal:
                # A personal organization bills only its owner, so a member
                # could join it but never run anything there.
                raise HTTPException(409, detail=PERSONAL_ORG_INVITE_REFUSED)
            target_user = await tx.user.find_first(
                where={"email": {"equals": email, "mode": "insensitive"}}
            )
            if (target_user.id if target_user is not None else None) != (
                preliminary_target.id if preliminary_target is not None else None
            ):
                raise HTTPException(409, detail="Invitation target changed; retry")
            if target_user is not None:
                membership = await tx.orgmember.find_unique(
                    where={
                        "orgId_userId": {
                            "orgId": org_id,
                            "userId": target_user.id,
                        }
                    }
                )
                if membership is not None and membership.status == "ACTIVE":
                    raise HTTPException(409, detail="This user is already a member")

            pending = await tx.orginvitation.find_many(
                where={
                    "orgId": org_id,
                    "email": {"equals": email, "mode": "insensitive"},
                    "acceptedAt": None,
                    "revokedAt": None,
                }
            )
            if pending:
                await _replace_role_invitation(tx, actor, pending, request, email)
            await assert_free_seat(tx, org_id, user_id, accepting=False)

            if team_ids:
                teams = await tx.team.find_many(where={"id": {"in": team_ids}})
                valid_ids = {
                    team.id
                    for team in teams
                    if team.orgId == org_id and team.archivedAt is None
                }
                invalid = [team for team in team_ids if team not in valid_ids]
                if invalid:
                    raise HTTPException(
                        400,
                        detail=f"Teams not found in this organization: {invalid}",
                    )

            invitation = await tx.orginvitation.create(
                data={
                    "orgId": org_id,
                    "email": email,
                    "targetUserId": (
                        target_user.id if target_user is not None else None
                    ),
                    "isAdmin": request.is_admin,
                    "isBillingManager": request.is_billing_manager,
                    "expiresAt": datetime.now(timezone.utc)
                    + timedelta(days=INVITATION_TTL_DAYS),
                    "invitedByUserId": user_id,
                    "teamIds": team_ids,
                }
            )
    except UniqueViolationError as error:
        raise HTTPException(
            409, detail="A pending invitation already exists"
        ) from error

    if target_user is not None:
        # The account's cached "no access" answer would refuse the link it is
        # about to get.
        await forget_org_access_best_effort(target_user.id)
    return await _email_invitation(invitation)


async def _replace_role_invitation(
    client: Prisma,
    actor: RequestContext,
    pending: list[OrgInvitation],
    request: CreateInvitationRequest,
    email: str,
) -> None:
    """Revoke the one of *pending* to *email* so that *request*, a plain
    member's invitation, takes its place: the way round for someone who can't
    prove the address, which an admin's or billing manager's invitation needs
    (`ROLE_INVITATION_NEEDS_A_PROVEN_EMAIL`). Revoking one is the owner's.

    Any other invitation to *email* still pending refuses the new one, and so
    do ones only to other addresses, which the query's case-insensitive match
    lets through when *email* has a pattern's `_` in it."""
    replaced = next((row for row in pending if row.email.lower() == email), None)
    if (
        replaced is None
        or request.is_admin
        or request.is_billing_manager
        or not (replaced.isAdmin or replaced.isBillingManager)
    ):
        raise HTTPException(409, detail="A pending invitation already exists")
    require_owner_for_role_holder(
        actor,
        is_admin=replaced.isAdmin,
        is_billing_manager=replaced.isBillingManager,
    )
    revoked = await client.orginvitation.update_many(
        where={"id": replaced.id, "acceptedAt": None, "revokedAt": None},
        data={"revokedAt": datetime.now(timezone.utc)},
    )
    if revoked != 1:
        raise HTTPException(409, detail="Invitation changed concurrently; retry")


async def _email_invitation(invitation: OrgInvitation) -> InvitationCreateResponse:
    """Email *invitation*'s link and answer with it, so the link the inviter
    can copy is the one the email carries."""
    join_url = invitation_join_url(invitation.token)
    email_sent = await send_invitation_email(invitation, join_url)
    return InvitationCreateResponse.from_db(
        invitation, email_sent=email_sent, join_url=join_url
    )


@org_router.get(
    "",
    summary="List pending invitations",
    tags=["orgs", "invitations"],
)
async def list_invitations(
    org_id: str,
    ctx: Annotated[
        RequestContext,
        requires_live_org_permission(OrgAction.VIEW_INVITATIONS),
    ],
    include_expired: Annotated[
        bool,
        Query(
            description=(
                "Also return invitations whose expiresAt has passed. These are "
                "still resendable, so admins need them to recover a lapsed invite."
            )
        ),
    ] = False,
) -> list[InvitationResponse]:
    """Who is invited and hasn't answered, for the owner, admins and billing
    managers, with who sent each and the names of its teams, private ones too. An
    invitation's link and its token are never in it."""
    await require_org_collaboration(ctx.user_id)
    _verify_org_path(ctx, org_id)
    where: OrgInvitationWhereInput = {
        "orgId": org_id,
        "acceptedAt": None,
        "revokedAt": None,
    }
    if not include_expired:
        where["expiresAt"] = {"gt": datetime.now(timezone.utc)}
    invitations = await prisma.orginvitation.find_many(
        where=where,
        order={"createdAt": "desc"},
    )
    return await described(invitations, org_id)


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
    preliminary = await _get_org_invitation(org_id, invitation_id)
    async with transaction() as tx:
        actor = await _lock_invitation_admin(
            tx, org_id, ctx.user_id, preliminary.targetUserId
        )
        invitation = await _get_org_invitation(org_id, invitation_id, tx)
        require_owner_for_role_holder(
            actor,
            is_admin=invitation.isAdmin,
            is_billing_manager=invitation.isBillingManager,
        )
        changed = await tx.orginvitation.update_many(
            where={
                "id": invitation_id,
                "acceptedAt": None,
                "revokedAt": None,
            },
            data={"revokedAt": datetime.now(timezone.utc)},
        )
        if changed != 1:
            raise HTTPException(409, detail="Invitation is no longer available")


@org_router.post(
    "/{invitation_id}/resend",
    summary="Resend invitation",
    tags=["orgs", "invitations"],
    responses={
        400: {"description": "Invitation was already accepted or revoked"},
        403: {"description": "Not a member of this organization"},
        404: {"description": "Invitation not found in this organization"},
        **NOT_SENT,
    },
)
async def resend_invitation(
    org_id: str,
    invitation_id: str,
    ctx: Annotated[
        RequestContext,
        Security(requires_org_permission(OrgAction.MANAGE_MEMBERS)),
    ],
) -> InvitationCreateResponse:
    """Refresh a pending (possibly expired) invitation: new token, new TTL,
    and a new email to its address.

    Rotating the token invalidates any previously sent link, so a resend
    also acts as a soft revoke of the old email.
    """
    _verify_org_path(ctx, org_id)
    await require_org_collaboration(ctx.user_id)
    await check_invitation_rate(org_id, invitation_id)
    preliminary = await _get_org_invitation(org_id, invitation_id)
    async with transaction() as tx:
        actor = await _lock_invitation_admin(
            tx, org_id, ctx.user_id, preliminary.targetUserId
        )
        invitation = await _get_org_invitation(org_id, invitation_id, tx)
        require_owner_for_role_holder(
            actor,
            is_admin=invitation.isAdmin,
            is_billing_manager=invitation.isBillingManager,
        )
        _reject_if_not_pending(invitation)
        if invitation_expired(invitation):
            # An expired invitation gave its seat back; reviving it takes one.
            await assert_free_seat(tx, org_id, ctx.user_id, accepting=False)

        updated_count = await tx.orginvitation.update_many(
            where={
                "id": invitation_id,
                "acceptedAt": None,
                "revokedAt": None,
            },
            data={
                "token": str(uuid4()),
                "teamIds": await _surviving_team_ids(invitation, tx),
                "expiresAt": datetime.now(timezone.utc)
                + timedelta(days=INVITATION_TTL_DAYS),
            },
        )
        if updated_count == 0:
            current = await _get_org_invitation(org_id, invitation_id, tx)
            _reject_if_not_pending(current)
            raise HTTPException(400, detail="Invitation changed concurrently; retry")

        refreshed = await tx.orginvitation.find_unique(where={"id": invitation_id})
        if refreshed is None:
            raise NotFoundError(f"Invitation {invitation_id} not found")
        holder = await tx.user.find_first(
            where={"email": {"equals": refreshed.email, "mode": "insensitive"}}
        )

    # Like a new one, a revived invitation passes organizations on again: to
    # the account it was sent to, and to whichever account holds its address
    # now. Their cached "no access" answers would refuse the new link.
    reached = [refreshed.targetUserId, holder.id if holder is not None else None]
    if user_ids := [user_id for user_id in reached if user_id is not None]:
        await forget_org_access_best_effort(*user_ids)
    return await _email_invitation(refreshed)


async def _surviving_team_ids(
    invitation: OrgInvitation, client: Prisma | None = None
) -> list[str]:
    """Drop team IDs that no longer exist in the org, logging what was dropped.

    `create_invitation` validates team IDs up front, but a team can be deleted
    between create and resend. Accept only logs-and-skips such teams, so a
    resent invite would silently promise access it can no longer grant.
    Pruning here keeps the stored invitation honest about what it confers.
    """
    if not invitation.teamIds:
        return []

    db = client or prisma
    teams = await db.team.find_many(
        where={"id": {"in": invitation.teamIds}, "archivedAt": None}
    )
    valid_ids = {t.id for t in teams if t.orgId == invitation.orgId}
    surviving = [tid for tid in invitation.teamIds if tid in valid_ids]
    dropped = [tid for tid in invitation.teamIds if tid not in valid_ids]
    if dropped:
        logger.warning(
            f"Invitation resend: dropping teams {dropped} from invitation "
            f"{invitation.id} in org {invitation.orgId} (deleted since invite)"
        )
    return surviving


# --- Token-based endpoints (under /api/invitations) ---


@router.post(
    "/{token}/accept",
    summary="Accept invitation",
    tags=["invitations"],
    dependencies=[Security(requires_user)],
    responses=refused_with(400, 403, 409),
)
async def accept_invitation(
    token: str,
    user_id: Annotated[str, Security(get_user_id)],
) -> InvitationAcceptResponse:
    await require_open_to_invitee(user_id)
    invitation = await prisma.orginvitation.find_unique(
        where={"token": token}, include={"Org": True}
    )
    if invitation is None:
        raise NotFoundError("Invitation not found")
    return await join_from_invitation(invitation, user_id)


async def join_from_invitation(
    invitation: OrgInvitation, user_id: str
) -> InvitationAcceptResponse:
    """Make *user_id* a member through *invitation*, found by its link's token
    or by its id in the invitee's own list. The only way into an
    organization: the signed-in account's email must be the invitation's."""
    if invitation.acceptedAt is not None:
        raise InvitationRefusedError(
            400, "Invitation already accepted", "already_accepted"
        )
    if invitation.revokedAt is not None:
        raise InvitationRefusedError(400, "Invitation has been revoked", "revoked")
    if invitation_expired(invitation):
        raise InvitationRefusedError(400, "Invitation has expired", "expired")

    if invitation.Org is None or invitation.Org.deletedAt is not None:
        raise NotFoundError("Invitation not found")

    # Verify the accepting user's email matches the invitation
    accepting_user = await prisma.user.find_unique(where={"id": user_id})
    if accepting_user is None:
        raise HTTPException(401, detail="User not found")
    if accepting_user.email.lower() != invitation.email.lower():
        raise InvitationRefusedError(
            403,
            "This invitation was sent to a different email address",
            "sent_to_another_address",
        )

    # Before the join, so that failing to read it can't fail one that is done.
    sender = await prisma.user.find_unique(where={"id": invitation.invitedByUserId})

    accepted_at = datetime.now(timezone.utc)
    already_member = False
    async with transaction() as tx:
        # Joining is a membership like any other; first, as it sets the
        # transaction's isolation.
        try:
            await check_membership_count(tx, user_id, joining_org_id=invitation.orgId)
        except TooManyOrganizationsError as e:
            raise InvitationRefusedError(400, str(e), "too_many_organizations") from e
        await lock_org_membership(tx, invitation.orgId, user_id)
        # One that makes someone an admin or a billing manager is accepted
        # only by an account that has proved the address it was sent to is its
        # own, by its link or by its id alike.
        if (
            invitation.isAdmin or invitation.isBillingManager
        ) and not await has_proven_email(user_id, invitation.email, client=tx):
            raise InvitationRefusedError(
                403, ROLE_INVITATION_NEEDS_A_PROVEN_EMAIL, "email_not_proven"
            )
        if invitation.isBillingManager:
            await lock_org_membership(tx, invitation.orgId, invitation.invitedByUserId)
            if not await _inviter_may_grant_billing(invitation, client=tx):
                raise InvitationRefusedError(
                    409, BILLING_INVITE_LAPSED, "sender_may_not_give_role"
                )
        org = await tx.organization.find_first(
            where={"id": invitation.orgId, "deletedAt": None}
        )
        if org is None:
            raise NotFoundError("Invitation not found")
        if org.isPersonal:
            raise InvitationRefusedError(
                409, PERSONAL_ORG_JOIN_REFUSED, "personal_organization"
            )

        active_member = await tx.orgmember.find_unique(
            where={
                "orgId_userId": {
                    "orgId": invitation.orgId,
                    "userId": user_id,
                }
            }
        )
        if active_member is not None and active_member.status == "ACTIVE":
            revoked = await tx.orginvitation.update_many(
                where={
                    "id": invitation.id,
                    "token": invitation.token,
                    "acceptedAt": None,
                    "revokedAt": None,
                },
                data={"revokedAt": accepted_at, "targetUserId": user_id},
            )
            if revoked != 1:
                raise _no_longer_available()
            already_member = True

        if already_member:
            teams = []
        else:
            teams = await tx.team.find_many(
                where={
                    "orgId": invitation.orgId,
                    "archivedAt": None,
                    "OR": [
                        {"isDefault": True},
                        *(
                            [{"id": {"in": invitation.teamIds}}]
                            if invitation.teamIds
                            else []
                        ),
                    ],
                }
            )
        active_team_ids = {team.id for team in teams}
        for team_id in sorted(active_team_ids):
            await execute_raw_with_schema(
                'UPDATE {schema_prefix}"Team" SET "updatedAt" = "updatedAt" '
                'WHERE "id" = $1 AND "orgId" = $2',
                team_id,
                invitation.orgId,
                client=tx,
            )
        continue_accept = not already_member
        if continue_accept:
            await assert_free_seat(tx, invitation.orgId, user_id, accepting=True)
        # A team archived or deleted between invite and accept is skipped, not
        # fatal, but never silently: the member ends up without the team access
        # the invite promised, which support needs to be able to trace.
        skipped_team_ids = (
            [
                team_id
                for team_id in dict.fromkeys(invitation.teamIds)
                if team_id not in active_team_ids
            ]
            if continue_accept
            else []
        )
        for team_id in skipped_team_ids:
            logger.warning(
                "Invitation accept: team %s in org %s is archived or gone; "
                "skipping it",
                team_id,
                invitation.orgId,
            )

        claimed = (
            await tx.orginvitation.update_many(
                where={
                    "id": invitation.id,
                    "token": invitation.token,
                    "acceptedAt": None,
                    "revokedAt": None,
                    "expiresAt": {"gt": accepted_at},
                },
                data={"acceptedAt": accepted_at, "targetUserId": user_id},
            )
            if continue_accept
            else 1
        )
        if claimed != 1:
            raise _no_longer_available()

        if continue_accept:
            org_member = await tx.orgmember.upsert(
                where={
                    "orgId_userId": {
                        "orgId": invitation.orgId,
                        "userId": user_id,
                    }
                },
                data={
                    "create": {
                        "orgId": invitation.orgId,
                        "userId": user_id,
                        "isAdmin": invitation.isAdmin,
                        "isBillingManager": invitation.isBillingManager,
                        "status": "ACTIVE",
                        "invitedByUserId": invitation.invitedByUserId,
                    },
                    "update": {
                        "isAdmin": invitation.isAdmin,
                        "isBillingManager": invitation.isBillingManager,
                        "status": "ACTIVE",
                        "invitedByUserId": invitation.invitedByUserId,
                    },
                },
            )
            for team in sorted(teams, key=lambda team: team.id):
                # The default team's roles are the organization's
                # (`general_team`); another team's are the invitation's.
                is_admin, is_billing_manager = (
                    (general_team.is_admin(org_member), org_member.isBillingManager)
                    if team.isDefault
                    else (invitation.isAdmin, invitation.isBillingManager)
                )
                await tx.teammember.upsert(
                    where={"teamId_userId": {"teamId": team.id, "userId": user_id}},
                    data={
                        "create": {
                            "teamId": team.id,
                            "userId": user_id,
                            "isAdmin": is_admin,
                            "isBillingManager": is_billing_manager,
                            "status": "ACTIVE",
                            "invitedByUserId": invitation.invitedByUserId,
                        },
                        "update": {
                            "isAdmin": is_admin,
                            "isBillingManager": is_billing_manager,
                            "status": "ACTIVE",
                            "invitedByUserId": invitation.invitedByUserId,
                        },
                    },
                )

    if already_member:
        raise InvitationRefusedError(
            409, "This user is already a member", "already_a_member"
        )
    return InvitationAcceptResponse(
        orgId=invitation.orgId,
        message="Invitation accepted",
        invited_by=sender_label(sender),
    )


def _no_longer_available() -> InvitationRefusedError:
    """Answered, taken back or run out while this answer was on its way."""
    return InvitationRefusedError(
        409, "Invitation is no longer available", "no_longer_available"
    )


async def require_open_to_invitee(user_id: str) -> None:
    """Refuse an account that organizations aren't on for, asking the database
    before a no stands: the invitation may be newer than the cached answer."""
    if not await org_collaboration_enabled(user_id, recheck_refusal=True):
        raise InvitationRefusedError(403, COLLABORATION_REFUSED, "not_open_to_account")


async def _inviter_may_grant_billing(
    invitation: OrgInvitation, *, client: Prisma | None = None
) -> bool:
    """Whether the invitation's sender holds MANAGE_BILLING in its org right now."""
    inviter = await (client or prisma).orgmember.find_first(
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
    responses=refused_with(400, 403, 409),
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
    await decline_loaded_invitation(invitation, user_id)


async def decline_loaded_invitation(invitation: OrgInvitation, user_id: str) -> None:
    """Turn *invitation* down for *user_id*, whose email must be its own."""
    # State checks — same as join_from_invitation
    if invitation.acceptedAt is not None:
        raise InvitationRefusedError(
            400, "Invitation already accepted", "already_accepted"
        )
    if invitation.revokedAt is not None:
        raise InvitationRefusedError(400, "Invitation already revoked", "revoked")
    if invitation_expired(invitation):
        raise InvitationRefusedError(400, "Invitation has expired", "expired")

    if invitation.Org is None or invitation.Org.deletedAt is not None:
        raise NotFoundError("Invitation not found")

    # Verify the declining user's email matches the invitation
    declining_user = await prisma.user.find_unique(where={"id": user_id})
    if declining_user is None:
        raise HTTPException(401, detail="User not found")
    if declining_user.email.lower() != invitation.email.lower():
        raise InvitationRefusedError(
            403,
            "This invitation was sent to a different email address",
            "sent_to_another_address",
        )

    changed = await prisma.orginvitation.update_many(
        where={
            "id": invitation.id,
            "token": invitation.token,
            "acceptedAt": None,
            "revokedAt": None,
            "expiresAt": {"gt": datetime.now(timezone.utc)},
            "Org": {"is": {"deletedAt": None}},
        },
        data={"revokedAt": datetime.now(timezone.utc)},
    )
    if changed != 1:
        raise _no_longer_available()


@router.get(
    "/pending",
    summary="List pending invitations for current user",
    tags=["invitations"],
    dependencies=[Security(requires_user)],
)
async def list_pending_for_user(
    user_id: Annotated[str, Security(get_user_id)],
) -> list[UserInvitationResponse]:
    """The invitations sent to the signed-in account's address. An account
    that hasn't proved the address is its own (a verified email, or a Google
    sign-in) sees none, as anyone can sign up with an address and the list
    names each invitation's organization and who sent it; their emailed links
    still work."""
    await require_org_collaboration(user_id)
    user = await prisma.user.find_unique(where={"id": user_id})
    if user is None or not await has_proven_email(user_id, user.email):
        return []

    invitations = await prisma.orginvitation.find_many(
        where={
            "email": user.email.lower(),
            "acceptedAt": None,
            "revokedAt": None,
            "expiresAt": {"gt": datetime.now(timezone.utc)},
            "Org": {"is": {"deletedAt": None}},
        },
        include={"Org": True},
        order={"createdAt": "desc"},
    )
    if not invitations:
        return []
    senders = await prisma.user.find_many(
        where={"id": {"in": list({inv.invitedByUserId for inv in invitations})}}
    )
    names = {sender.id: sender_label(sender) for sender in senders}
    return [
        UserInvitationResponse.from_db(inv, names.get(inv.invitedByUserId))
        for inv in invitations
    ]


def sender_label(sender: User | None) -> str | None:
    """Who sent an invitation, as the email and its link tell the invitee: their
    name, or else their address. None once their account is gone."""
    return (sender.name or sender.email) if sender else None
