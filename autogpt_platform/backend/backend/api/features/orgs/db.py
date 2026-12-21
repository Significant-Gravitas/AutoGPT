"""Database operations for organization management."""

import asyncio
import logging
from asyncio import sleep
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone

from prisma import Prisma
from prisma.enums import (
    OrgAliasType,
    OrgMemberStatus,
    SeatStatus,
    SeatType,
    TeamJoinPolicy,
)
from prisma.errors import UniqueViolationError
from prisma.types import (
    OrganizationProfileUpdateInput,
    OrganizationUpdateInput,
    OrgMemberUpdateInput,
    OrgMemberWhereInput,
)

from backend.data.auth.api_key import revoke_api_keys
from backend.data.db import prisma, transaction
from backend.data.org_credit import forget_personal_org_owner
from backend.data.org_migration import (
    _sanitize_slug,
    _soft_delete_blocking_orphan,
    create_personal_org,
)
from backend.data.org_plan import forget_org_plan
from backend.data.organization_access import enable_for_owner_grant, lock_account_orgs
from backend.data.tenancy import resource_role_refusal
from backend.util.exceptions import NotFoundError

from .model import OrgAliasResponse, OrgMemberResponse, OrgResponse, UpdateOrgData

logger = logging.getLogger(__name__)

MAX_ORGS_PER_USER = 50
_OWNER_REMOVAL_REFUSED = "Cannot remove the org owner. Transfer ownership first."


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


async def _find_personal_org_member(user_id: str):
    # Ordered oldest-first so this agrees with get_request_context (auth) and
    # _find_owned_personal_org (org_migration) on the canonical personal org
    # when a user briefly has more than one.
    return await prisma.orgmember.find_first(
        where={
            "userId": user_id,
            "isOwner": True,
            "Org": {"is": {"isPersonal": True, "deletedAt": None}},
        },
        order={"createdAt": "asc"},
    )


async def _bootstrap_personal_org(user_id: str) -> str | None:
    """Create the personal org for a user who has none.

    The startup migration only covers users existing at boot — every NEW
    signup lands here on their first request. Redis-locked (single-key
    SET NX, cluster-safe) because a fresh login fires many API calls in
    parallel and each would otherwise race to create an org; losers wait
    for the winner instead.
    """
    from backend.data.redis_client import get_redis_async

    lock_key = f"personal-org-bootstrap:{user_id}"
    try:
        # Bounded: an unreachable redis must surface as a transient failure
        # (the caller 400s and the client retries), never as a hung socket
        # read stalling every first-touch request.
        redis = await asyncio.wait_for(get_redis_async(), timeout=10)
        acquired = await asyncio.wait_for(
            redis.set(lock_key, "1", nx=True, ex=30), timeout=10
        )
    except Exception:
        logger.error(
            f"Personal-org bootstrap lock unavailable for {user_id} "
            "(redis unreachable?) — failing closed",
            exc_info=True,
        )
        return None
    if not acquired:
        for _ in range(40):
            await sleep(0.25)
            member = await _find_personal_org_member(user_id)
            if member is not None:
                return member.orgId
        logger.error(
            f"Timed out waiting for concurrent personal-org bootstrap of {user_id}"
        )
        return None

    try:
        # Re-check under the lock — the row may have appeared between the
        # caller's miss and our acquisition.
        member = await _find_personal_org_member(user_id)
        if member is not None:
            return member.orgId

        user = await prisma.user.find_unique(where={"id": user_id})
        if user is None:
            logger.warning(f"Cannot bootstrap personal org: user {user_id} not found")
            return None

        local_part = user.email.split("@")[0] if user.email else "user"
        slug_base = _sanitize_slug(local_part) or "user"
        display_name = user.name or local_part
        try:
            org = await _create_personal_org_for_user(user_id, slug_base, display_name)
        except UniqueViolationError:
            # Lost a race with the sign-up path (ensure_personal_org doesn't
            # take this Redis lock) — the org already exists; re-read the
            # membership instead of surfacing a 500 to the first request.
            member = await _find_personal_org_member(user_id)
            if member is not None:
                logger.info(
                    f"Personal-org bootstrap for {user_id} lost creation race; "
                    "using existing org"
                )
                return member.orgId
            # No membership: a legacy orphan may be squatting on the user's
            # one-personal-per-user index slot — clear it and retry once so
            # a first-touch request self-heals instead of degrading.
            if await _soft_delete_blocking_orphan(user_id):
                try:
                    org = await _create_personal_org_for_user(
                        user_id, slug_base, display_name
                    )
                    logger.info(
                        f"Bootstrapped personal org {org.id} for user {user_id} "
                        "after clearing a blocking orphan"
                    )
                    return org.id
                except UniqueViolationError:
                    # A concurrent creator can win between the orphan clear
                    # and this retry — reconcile before reporting failure.
                    member = await _find_personal_org_member(user_id)
                    if member is not None:
                        return member.orgId
                    logger.error(
                        f"Personal-org bootstrap for {user_id} still failing "
                        "after orphan cleanup",
                        exc_info=True,
                    )
                    return None
            logger.error(
                f"Personal-org bootstrap for {user_id} hit a unique violation "
                "but no membership exists",
                exc_info=True,
            )
            return None
        logger.info(f"Bootstrapped personal org {org.id} for new user {user_id}")
        return org.id
    finally:
        try:
            await redis.delete(lock_key)
        except Exception:
            pass


async def get_user_default_team(
    user_id: str,
) -> tuple[str | None, str | None]:
    """Get the user's personal org ID and its default workspace ID.

    Self-healing: users created after the startup migration (i.e. every
    new signup) have no personal org yet — one is bootstrapped on first
    touch so their first request doesn't fail with "no org context".

    Returns (organization_id, team_id). Either may be None if the user
    row itself is missing or bootstrap failed.
    """
    member = await _find_personal_org_member(user_id)
    if member is not None:
        org_id = member.orgId
    else:
        org_id = await _bootstrap_personal_org(user_id)
        if org_id is None:
            logger.warning(
                f"User {user_id} has no personal org — "
                "account may be in inconsistent state"
            )
            return None, None

    workspace = await prisma.team.find_first(where={"orgId": org_id, "isDefault": True})
    ws_id = workspace.id if workspace else None
    return org_id, ws_id


async def resolve_default_tenancy(user_id: str) -> tuple[str | None, str | None]:
    """Best-effort default org/team for tenanting newly created rows.

    Wraps ``get_user_default_team`` so this lookup never aborts the operation
    that needs it: a raised lookup, or an unresolvable org, yields
    ``(None, None)``, and the writer then tries the personal org itself
    (``tenancy_for_new_row``).
    """
    try:
        return await get_user_default_team(user_id)
    except Exception:
        logger.warning(
            f"Default org/team lookup failed for user {user_id}; "
            "the writer tries the personal org itself",
            exc_info=True,
        )
        return None, None


async def resolve_member_tenancy(
    user_id: str, organization_id: str | None, team_id: str | None
) -> tuple[str | None, str | None]:
    """The org/team for something ``user_id`` creates or runs, given the ones
    it would inherit.

    A preset, a trigger or a run takes the org and team of what it comes from
    (its workflow, preset or parent run), which needn't be an org the user is
    in. As for a request, the pair is kept only if the user is an active
    member of the org and, when one is given, the team, checked the way
    ``get_request_context`` checks them, and is otherwise replaced by the
    user's own default. Unlike a request, a team
    the user isn't on doesn't fall back to the org's home: everyone in the org
    sees that, and what was made for a team mustn't spread to the whole org.
    A membership whose only role is billing manager doesn't count: that role
    covers spend, not creating or running workflows.
    Nothing to inherit stays ``(None, None)``.
    """
    if organization_id and await resource_role_refusal(
        user_id, organization_id, team_id
    ):
        return await resolve_default_tenancy(user_id)
    if not organization_id:
        return None, None
    if await is_active_member(user_id, organization_id, team_id):
        return organization_id, team_id
    return await resolve_default_tenancy(user_id)


async def is_active_member(
    user_id: str, organization_id: str, team_id: str | None
) -> bool:
    """Whether the user is an active member of the organization, which isn't
    deleted, and, when ``team_id`` is given, of that team within it, which isn't
    archived."""
    org_member = await prisma.orgmember.find_unique(
        where={"orgId_userId": {"orgId": organization_id, "userId": user_id}},
        include={"Org": True},
    )
    if (
        org_member is None
        or org_member.status != "ACTIVE"
        or (org_member.Org is not None and org_member.Org.deletedAt is not None)
    ):
        return False
    if not team_id:
        return True
    team_member = await prisma.teammember.find_unique(
        where={"teamId_userId": {"teamId": team_id, "userId": user_id}},
        include={"Team": True},
    )
    return (
        team_member is not None
        and team_member.status == "ACTIVE"
        and team_member.Team is not None
        and team_member.Team.orgId == organization_id
        and team_member.Team.archivedAt is None
    )


async def _create_personal_org_for_user(
    user_id: str,
    slug_base: str,
    display_name: str,
    replaces_org_id: str | None = None,
    check_first: Callable[[Prisma], Awaitable[None]] | None = None,
) -> OrgResponse:
    """Create a new personal org with all required records.

    Thin wrapper over the data-layer ``create_personal_org`` so the sign-up
    bootstrap, org conversion, and the backfill all share one record shape.
    Used here by conversion (spawning a new personal org when the old one
    becomes a team org).
    """
    org = await create_personal_org(
        user_id,
        slug_base,
        display_name,
        replaces_org_id=replaces_org_id,
        check_first=check_first,
    )
    return OrgResponse.from_db(org, member_count=1)


# ---------------------------------------------------------------------------
# Org CRUD
# ---------------------------------------------------------------------------


async def create_org(
    name: str,
    slug: str,
    user_id: str,
    description: str | None = None,
) -> OrgResponse:
    """Create a team organization and make the user the owner.

    The organizations journey makes its team organizations with the same rows
    (``TEAM_ORG_INSERT`` in ``frontend/src/playwright/journeys/organizations.ts``)
    while creating one is off in hosted CI; change both together.

    Raises:
        ValueError: If the slug is already taken by another org or alias.
    """
    existing_org = await prisma.organization.find_unique(where={"slug": slug})
    if existing_org:
        raise ValueError(f"Slug '{slug}' is already in use")
    existing_alias = await prisma.organizationalias.find_unique(
        where={"aliasSlug": slug}
    )
    if existing_alias:
        raise ValueError(f"Slug '{slug}' is already in use as an alias")

    # One transaction: a failure partway must not leave an org without its
    # default workspace, owner membership, profile, seat, or balance row.
    async with transaction() as tx:
        await _check_membership_count(tx, user_id)
        org = await tx.organization.create(
            data={
                "name": name,
                "slug": slug,
                "description": description,
                "isPersonal": False,
                "bootstrapUserId": user_id,
            }
        )

        await tx.orgmember.create(
            data={
                "orgId": org.id,
                "userId": user_id,
                "isOwner": True,
                "isAdmin": True,
                "status": OrgMemberStatus.ACTIVE,
            }
        )

        workspace = await tx.team.create(
            data={
                "name": "Default",
                "orgId": org.id,
                "isDefault": True,
                "joinPolicy": TeamJoinPolicy.OPEN,
                "createdByUserId": user_id,
            }
        )

        await tx.teammember.create(
            data={
                "teamId": workspace.id,
                "userId": user_id,
                "isAdmin": True,
                "status": OrgMemberStatus.ACTIVE,
            }
        )

        await tx.organizationprofile.create(
            data={
                "organizationId": org.id,
                "username": slug,
                "displayName": name,
            }
        )

        await tx.organizationseatassignment.create(
            data={
                "organizationId": org.id,
                "userId": user_id,
                "seatType": SeatType.FREE,
                "status": SeatStatus.ACTIVE,
                "assignedByUserId": user_id,
            }
        )

        # Create zero-balance row so credit operations don't need upsert
        await tx.orgbalance.create(data={"orgId": org.id, "balance": 0})

        # A granted creator's organization passes access on to its members
        # and invitees, whoever owns it later.
        await enable_for_owner_grant(tx, org.id, user_id)

    return OrgResponse.from_db(org, member_count=1)


async def list_user_orgs(user_id: str) -> list[OrgResponse]:
    """List the user's non-deleted organizations: personal first, then the
    rest in the order the user joined them."""
    memberships = await prisma.orgmember.find_many(
        where={
            "userId": user_id,
            "status": OrgMemberStatus.ACTIVE,
            "Org": {"is": {"deletedAt": None}},
        },
        include={"Org": True},
        # Oldest membership first, by createdAt like get_request_context's
        # default-org lookup; id only breaks exact ties.
        order=[{"createdAt": "asc"}, {"id": "asc"}],
    )
    orgs = [OrgResponse.from_db(m.Org) for m in memberships if m.Org is not None]
    return sorted(orgs, key=lambda org: not org.is_personal)


async def get_org(org_id: str) -> OrgResponse:
    """Get organization details."""
    org = await prisma.organization.find_unique(where={"id": org_id})
    if org is None or org.deletedAt is not None:
        raise NotFoundError(f"Organization {org_id} not found")
    return OrgResponse.from_db(org)


async def update_org(org_id: str, data: UpdateOrgData) -> OrgResponse:
    """Update organization fields. Creates a RENAME alias if slug changes.

    Only accepts the structured UpdateOrgData model — no arbitrary dict keys.
    """
    update_dict: OrganizationUpdateInput = {}
    if data.name is not None:
        update_dict["name"] = data.name
    if data.description is not None:
        update_dict["description"] = data.description
    if data.avatar_url is not None:
        update_dict["avatarUrl"] = data.avatar_url

    if data.slug is not None:
        existing = await prisma.organization.find_unique(where={"slug": data.slug})
        if existing and existing.id != org_id:
            raise ValueError(f"Slug '{data.slug}' is already in use")
        existing_alias = await prisma.organizationalias.find_unique(
            where={"aliasSlug": data.slug}
        )
        # Only a DIFFERENT org's alias blocks the slug — after a rename the
        # previous slug is stored as this org's own RENAME alias, and
        # renaming back must promote it, not fail with "already in use".
        if existing_alias and existing_alias.organizationId != org_id:
            raise ValueError(f"Slug '{data.slug}' is already in use as an alias")

        old_org = await prisma.organization.find_unique(where={"id": org_id})
        if old_org and old_org.slug != data.slug:
            if existing_alias:
                # Re-claiming our own alias as the primary slug.
                await prisma.organizationalias.delete(where={"aliasSlug": data.slug})
            await prisma.organizationalias.create(
                data={
                    "organizationId": org_id,
                    "aliasSlug": old_org.slug,
                    "aliasType": OrgAliasType.RENAME,
                }
            )
        update_dict["slug"] = data.slug

    if not update_dict:
        return await get_org(org_id)

    await prisma.organization.update(where={"id": org_id}, data=update_dict)

    # Sync OrganizationProfile when name or slug changes
    profile_update: OrganizationProfileUpdateInput = {}
    if data.name is not None:
        profile_update["displayName"] = data.name
    if data.slug is not None:
        profile_update["username"] = data.slug
    if profile_update:
        await prisma.organizationprofile.update(
            where={"organizationId": org_id},
            data=profile_update,
        )

    return await get_org(org_id)


async def delete_org(org_id: str) -> None:
    """Soft-delete an organization. Cannot delete personal orgs.

    Sets deletedAt instead of hard-deleting to preserve financial records.
    """
    org = await prisma.organization.find_unique(where={"id": org_id})
    if org is None:
        raise NotFoundError(f"Organization {org_id} not found")
    if org.isPersonal:
        raise ValueError("Cannot delete a personal organization.")
    if org.deletedAt is not None:
        raise ValueError("Organization is already deleted")

    now = datetime.now(timezone.utc)
    await prisma.organization.update(where={"id": org_id}, data={"deletedAt": now})
    await prisma.orginvitation.update_many(
        where={"orgId": org_id, "acceptedAt": None, "revokedAt": None},
        data={"revokedAt": now},
    )


async def convert_personal_org(org_id: str, user_id: str) -> OrgResponse:
    """Convert a personal org to a team org.

    Creates a new personal org for the user so they always have one.
    Existing resources (agents, store listings) stay in the team org —
    that's the point of converting. The team org's balance starts at zero;
    the user keeps their own credits.

    The old org becomes a team org in the transaction that creates the new
    personal org, so a failure leaves it untouched.
    """
    org = await prisma.organization.find_unique(where={"id": org_id})
    if org is None:
        raise NotFoundError(f"Organization {org_id} not found")
    if not org.isPersonal:
        raise ValueError("Organization is already a team org")

    slug_base = f"{_sanitize_slug(org.slug)}-personal-1"
    user = await prisma.user.find_unique(where={"id": user_id})
    display_name = user.name if user and user.name else org.name

    await _create_personal_org_for_user(
        user_id=user_id,
        slug_base=slug_base,
        display_name=display_name,
        replaces_org_id=org_id,
        # The new personal org is a membership like any other.
        check_first=lambda tx: _check_membership_count(tx, user_id),
    )
    # New runs bill the team org's balance now, not after the cached minute,
    # and its own plan, not its owner's, decides what its members may use.
    forget_personal_org_owner(org_id)
    forget_org_plan(org_id)

    return await get_org(org_id)


# ---------------------------------------------------------------------------
# Members
# ---------------------------------------------------------------------------


async def list_org_members(org_id: str) -> list[OrgMemberResponse]:
    """List all active members of an organization."""
    members = await prisma.orgmember.find_many(
        where={"orgId": org_id, "status": OrgMemberStatus.ACTIVE},
        include={"User": True},
    )
    return [OrgMemberResponse.from_db(m) for m in members]


async def add_org_member(
    org_id: str,
    user_id: str,
    is_admin: bool = False,
    is_billing_manager: bool = False,
    invited_by: str | None = None,
) -> OrgMemberResponse:
    """Add a member to an organization and its default workspace."""
    # A personal org bills the owner's own wallet, so a second member would
    # spend it with no billing permission of their own.
    if await prisma.organization.find_first(where={"id": org_id, "isPersonal": True}):
        raise ValueError("Cannot add a member to a personal organization.")

    async with transaction() as tx:
        await _check_membership_count(tx, user_id, joining_org_id=org_id)
        member = await tx.orgmember.create(
            data={
                "orgId": org_id,
                "userId": user_id,
                "isAdmin": is_admin,
                "isBillingManager": is_billing_manager,
                "status": OrgMemberStatus.ACTIVE,
                "invitedByUserId": invited_by,
            },
            include={"User": True},
        )

    default_ws = await prisma.team.find_first(
        where={"orgId": org_id, "isDefault": True}
    )
    if default_ws:
        await prisma.teammember.create(
            data={
                "teamId": default_ws.id,
                "userId": user_id,
                # Org admins get workspace admin on the default workspace,
                # matching what org creation grants the owner.
                "isAdmin": is_admin,
                "status": OrgMemberStatus.ACTIVE,
            }
        )

    return OrgMemberResponse.from_db(member)


async def _check_membership_count(
    tx: Prisma, user_id: str, *, joining_org_id: str | None = None
) -> None:
    """Refuse a membership past `MAX_ORGS_PER_USER`; the transaction's first call.

    Bounded at the write, because the listing has no page to truncate. The lock
    makes concurrent adds count one after another, which needs READ COMMITTED.
    """
    await lock_account_orgs(tx, user_id)
    where: OrgMemberWhereInput = {
        "userId": user_id,
        "status": OrgMemberStatus.ACTIVE,
        "Org": {"is": {"deletedAt": None}},
    }
    if joining_org_id:
        # Re-joining the same org stays the unique violation callers expect.
        where["orgId"] = {"not": joining_org_id}
    if await tx.orgmember.count(where=where) >= MAX_ORGS_PER_USER:
        raise ValueError(
            f"An account belongs to at most {MAX_ORGS_PER_USER} organizations"
        )


async def update_org_member(
    org_id: str, user_id: str, is_admin: bool | None, is_billing_manager: bool | None
) -> OrgMemberResponse:
    """Update a member's role flags."""
    member = await prisma.orgmember.find_unique(
        where={"orgId_userId": {"orgId": org_id, "userId": user_id}}
    )
    if member is None:
        raise NotFoundError(f"Member {user_id} not found in org {org_id}")
    if member.isOwner:
        raise ValueError(
            "Cannot change the owner's role flags directly. Use transfer-ownership."
        )

    update_data: OrgMemberUpdateInput = {}
    if is_admin is not None:
        update_data["isAdmin"] = is_admin
    if is_billing_manager is not None:
        update_data["isBillingManager"] = is_billing_manager

    if update_data:
        await prisma.orgmember.update(
            where={"orgId_userId": {"orgId": org_id, "userId": user_id}},
            data=update_data,
        )

    # Keep the default-workspace admin flag in step with the org role —
    # add_org_member grants it at add time, so promotion/demotion via PATCH
    # must sync it too or promoted admins stay denied on team-scoped checks.
    if is_admin is not None:
        default_ws = await prisma.team.find_first(
            where={"orgId": org_id, "isDefault": True}
        )
        if default_ws:
            await prisma.teammember.update_many(
                where={"teamId": default_ws.id, "userId": user_id},
                data={"isAdmin": is_admin},
            )

    members = await list_org_members(org_id)
    match = next((m for m in members if m.user_id == user_id), None)
    if match is None:
        raise NotFoundError(f"Member {user_id} not found in org {org_id} after update")
    return match


async def remove_org_member(org_id: str, user_id: str, requesting_user_id: str) -> None:
    """Remove a member from an organization and all its workspaces, and revoke
    the API keys they made in it.

    Guards:
    - Cannot remove the org owner (transfer ownership first)
    - Cannot remove yourself (use leave flow instead)
    - Cannot remove a user who has active schedules (transfer/cancel first)

    A member left with no organization gets a personal one on their next request.
    """
    member = await prisma.orgmember.find_unique(
        where={"orgId_userId": {"orgId": org_id, "userId": user_id}}
    )
    if member is None:
        raise NotFoundError(f"Member {user_id} not found in org {org_id}")
    if member.isOwner:
        raise ValueError(_OWNER_REMOVAL_REFUSED)
    if user_id == requesting_user_id:
        raise ValueError(
            "Cannot remove yourself from an organization. "
            "Ask another admin to remove you, or transfer ownership first."
        )

    # Check for active schedules
    # TODO: Check APScheduler for active schedules owned by this user in this org
    # For now, this is a placeholder for the schedule transfer requirement

    async with transaction() as tx:
        # Conditional on isOwner so a transfer that lands after the check above
        # leaves the new owner and their workspaces in place.
        removed = await tx.orgmember.delete_many(
            where={"orgId": org_id, "userId": user_id, "isOwner": False}
        )
        if removed != 1:
            # It passed the checks above, so it was removed meanwhile or made the owner.
            if await tx.orgmember.find_unique(
                where={"orgId_userId": {"orgId": org_id, "userId": user_id}}
            ):
                raise ValueError(_OWNER_REMOVAL_REFUSED)
            raise NotFoundError(f"Member {user_id} not found in org {org_id}")
        await tx.teammember.delete_many(
            where={"userId": user_id, "Team": {"is": {"orgId": org_id}}}
        )

    # A key acts in the organization it was made in, so it goes with the
    # membership. Revoked after the delete: from then on no key can be made
    # here, so this catches every one that was. Keys for the member's other
    # organizations are kept.
    await revoke_api_keys(prisma, {"userId": user_id, "organizationId": org_id})


async def transfer_ownership(
    org_id: str, current_owner_id: str, new_owner_id: str
) -> None:
    """Hand ownership to another member, who becomes an admin too; the old
    owner stays in the organization as an admin. The release only matches
    while the caller still owns the org, so a concurrent second transfer finds
    nothing to release."""
    if current_owner_id == new_owner_id:
        raise ValueError("Cannot transfer ownership to the same user")

    async with transaction() as tx:
        # An admin turning either owner's account on or off waits for the
        # transfer, so it reaches the organization where the transfer leaves it.
        await lock_account_orgs(tx, current_owner_id, new_owner_id)
        released = await tx.orgmember.update_many(
            where={"orgId": org_id, "userId": current_owner_id, "isOwner": True},
            data={"isOwner": False, "isAdmin": True},
        )
        if released != 1:
            raise ValueError("Current user is not the org owner")

        promoted = await tx.orgmember.update_many(
            where={"orgId": org_id, "userId": new_owner_id},
            data={"isOwner": True, "isAdmin": True},
        )
        if promoted != 1:
            raise NotFoundError(f"User {new_owner_id} is not a member of org {org_id}")


# ---------------------------------------------------------------------------
# Aliases
# ---------------------------------------------------------------------------


async def list_org_aliases(org_id: str) -> list[OrgAliasResponse]:
    """List all aliases for an organization."""
    aliases = await prisma.organizationalias.find_many(
        where={"organizationId": org_id, "removedAt": None}
    )
    return [OrgAliasResponse.from_db(a) for a in aliases]


async def create_org_alias(
    org_id: str, alias_slug: str, user_id: str
) -> OrgAliasResponse:
    """Create a new alias for an organization."""
    existing_org = await prisma.organization.find_unique(where={"slug": alias_slug})
    if existing_org:
        raise ValueError(f"Slug '{alias_slug}' is already used by an organization")

    existing_alias = await prisma.organizationalias.find_unique(
        where={"aliasSlug": alias_slug}
    )
    if existing_alias:
        raise ValueError(f"Slug '{alias_slug}' is already used as an alias")

    alias = await prisma.organizationalias.create(
        data={
            "organizationId": org_id,
            "aliasSlug": alias_slug,
            "aliasType": OrgAliasType.MANUAL,
            "createdByUserId": user_id,
        }
    )
    return OrgAliasResponse.from_db(alias)
