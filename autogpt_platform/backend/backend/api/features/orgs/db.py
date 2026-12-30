"""Database operations for organization management."""

import asyncio
import logging
from asyncio import sleep
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone

from autogpt_libs.auth.models import RequestContext
from autogpt_libs.auth.permissions import OrgAction
from prisma import Json, Prisma
from prisma.enums import OrgMemberStatus
from prisma.errors import UniqueViolationError
from prisma.models import Organization
from prisma.types import (
    OrgMemberInclude,
    OrgMemberWhereInput,
    TeamOrderByInput,
    TeamWhereInput,
)

from backend.data.auth.api_key import revoke_api_keys
from backend.data.company_profile import as_company_text, log_company_text
from backend.data.db import (
    TRANSACTION_TIMEOUT,
    execute_raw_with_schema,
    prisma,
    transaction,
)
from backend.data.expert_access import owned_rows_where
from backend.data.org_access import forget_org_access_best_effort, holds_grant
from backend.data.org_credit import forget_personal_org_owner
from backend.data.org_migration import (
    _sanitize_slug,
    _soft_delete_blocking_orphan,
    create_personal_org,
)
from backend.data.org_plan import forget_org_plan
from backend.data.organization_access import enable_for_owner_grant, lock_account_orgs
from backend.data.organization_settings import (
    company_workflow_managers,
    settings_dict,
    with_company_workflow_managers,
)
from backend.data.tenancy import (
    lock_live_org_membership_scope,
    lock_live_org_membership_scopes,
    lock_live_org_permission_scope,
    lock_live_org_scope,
    lock_live_team_scope,
)
from backend.util.exceptions import ConflictError, NotAuthorizedError, NotFoundError
from backend.util.json import SafeJson

from . import general_team, team_use
from .computers import OrgComputers, members_computers, with_members_computers
from .customer_setup_creation import fill_new_org
from .memory_model import SharedMemoryOrgAccess, SharedMemoryTeamAccess
from .model import (
    OrgAliasResponse,
    OrgMemberResponse,
    OrgResponse,
    UpdateOrgData,
)
from .roles import require_owner_for_role_change, require_owner_for_role_holder
from .rollout import CREATION_REFUSED
from .team_model import TeamResponse

logger = logging.getLogger(__name__)

MAX_ORGS_PER_USER = 50
_OWNER_REMOVAL_REFUSED = "Cannot remove the org owner. Transfer ownership first."


async def _lock_authorized_org_action(
    client: Prisma,
    org_id: str,
    actor_user_id: str | None,
    action: OrgAction,
    related_user_ids: list[str] | None = None,
) -> RequestContext | None:
    """Lock the org and check the actor may act; the actor's live context, or
    None for a system change.

    Raises:
        NotAuthorizedError: the actor's membership is gone ("access was
            revoked"), or their role there doesn't allow *action*
            (`lock_live_org_permission_scope`).
    """
    if actor_user_id is None:
        await lock_live_org_scope(client, org_id)
        return None
    actor = await lock_live_org_permission_scope(
        client,
        actor_user_id,
        org_id,
        action,
        related_user_ids,
    )
    if actor is None:
        raise NotAuthorizedError("Organization access was revoked")
    return actor


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _changed_settings(org: Organization, data: UpdateOrgData) -> dict | None:
    """*org*'s settings with what *data* changes in them and the rest kept, or
    None when it changes nothing there."""
    if (
        data.memory_hold_buffer is None
        and data.company_workflow_managers is None
        and not data.about_computers
    ):
        return None
    settings = settings_dict(org.settings)
    if data.memory_hold_buffer is not None:
        memory = settings.get("memory")
        if not isinstance(memory, dict):
            memory = {}
        settings["memory"] = {**memory, "holdBuffer": data.memory_hold_buffer}
    if data.about_computers:
        if org.isPersonal:
            raise ValueError(
                "Only a team organization decides about its members' computers"
            )
        settings = with_members_computers(
            settings,
            computers=data.members_computers_allowed,
            screens=data.members_screens_allowed,
        )
    if data.company_workflow_managers is not None:
        if org.isPersonal:
            raise ValueError(
                "Only a team organization decides who manages its workflows"
            )
        settings = with_company_workflow_managers(
            settings, data.company_workflow_managers
        )
    return settings


async def _audit_workflow_managers(
    tx: Prisma, org: Organization, settings: dict, actor_user_id: str
) -> None:
    """Who changed who may add and change *org*'s own workflows, if it changed."""
    before = company_workflow_managers(org.settings)
    after = company_workflow_managers(settings)
    if before == after:
        return
    await tx.auditlog.create(
        data={
            "organizationId": org.id,
            "actorUserId": actor_user_id,
            "entityType": "Organization",
            "entityId": org.id,
            "action": "COMPANY_WORKFLOW_MANAGERS_CHANGED",
            "beforeJson": SafeJson({"companyWorkflowManagers": before}),
            "afterJson": SafeJson({"companyWorkflowManagers": after}),
        }
    )


async def get_shared_memory_org_access(
    org_id: str, user_id: str
) -> SharedMemoryOrgAccess | None:
    """Return active org access without leaking a Prisma model over RPC."""
    member = await prisma.orgmember.find_first(
        where={
            "orgId": org_id,
            "userId": user_id,
            "status": "ACTIVE",
            "Org": {"deletedAt": None},
        }
    )
    if member is None:
        return None
    # Every active member reads and writes it, whatever their role.
    return SharedMemoryOrgAccess(
        is_admin=bool(member.isAdmin or member.isOwner),
        can_view=True,
        can_write=True,
    )


async def list_shared_memory_team_access(
    org_id: str, user_id: str
) -> list[SharedMemoryTeamAccess]:
    """Return the caller's active, non-archived teams for memory routing. Every
    active member reads and writes their team's memory, whatever their role."""
    memberships = await prisma.teammember.find_many(
        where={
            "userId": user_id,
            "status": "ACTIVE",
            "Team": {
                "is": {
                    "orgId": org_id,
                    "archivedAt": None,
                    "Org": {
                        "is": {
                            "deletedAt": None,
                            "Members": {
                                "some": {"userId": user_id, "status": "ACTIVE"}
                            },
                        }
                    },
                }
            },
        },
        include={"Team": True},
    )
    return [
        SharedMemoryTeamAccess(
            team_id=membership.teamId,
            name=membership.Team.name,
            is_admin=membership.isAdmin,
            can_view=True,
            can_write=True,
        )
        for membership in memberships
        if membership.Team is not None
    ]


async def get_shared_memory_hold_buffer(org_id: str) -> bool:
    """Return the review-buffer setting, failing closed when it is unavailable."""
    org = await prisma.organization.find_unique(where={"id": org_id})
    if org is None or org.deletedAt is not None:
        return True
    settings = settings_dict(org.settings)
    memory = settings.get("memory")
    if not isinstance(memory, dict):
        return True
    return bool(memory.get("holdBuffer", True))


async def get_org_computers(org_id: str) -> OrgComputers | None:
    """What *org_id* lets its members do with their own computers in it, read
    live: everything in a personal organization. None when there is no such
    organization, or no more."""
    org = await prisma.organization.find_unique(where={"id": org_id})
    if org is None or org.deletedAt is not None:
        return None
    if org.isPersonal:
        return OrgComputers(name=org.name)
    allowed = members_computers(settings_dict(org.settings))
    return OrgComputers(name=org.name, **allowed.model_dump())


async def _find_personal_org_member(
    user_id: str, include: OrgMemberInclude | None = None
):
    # Ordered oldest-first so this agrees with get_request_context (auth) and
    # _find_owned_personal_org (org_migration) on the canonical personal org
    # when a user briefly has more than one.
    return await prisma.orgmember.find_first(
        where={
            "userId": user_id,
            "isOwner": True,
            "Org": {"isPersonal": True, "deletedAt": None},
        },
        order={"createdAt": "asc"},
        include=include,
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

    workspace = await prisma.team.find_first(
        where={"orgId": org_id, **_DEFAULT_TEAM}, order=_DEFAULT_TEAM_ORDER
    )
    ws_id = workspace.id if workspace else None
    return org_id, ws_id


# An org's default team, for every read of it here: its oldest live team
# marked default, as the database picks a personal org's
# (`personal_default_team_id`, migration 20261104140000).
_DEFAULT_TEAM: TeamWhereInput = {"isDefault": True, "archivedAt": None}
_DEFAULT_TEAM_ORDER: list[TeamOrderByInput] = [{"createdAt": "asc"}, {"id": "asc"}]

# A personal org with its default team and that team's active members, which
# give the team's member count and the caller's own membership, with when they
# last used the team.
_WITH_DEFAULT_TEAM: OrgMemberInclude = {
    "Org": {
        "include": {
            "Members": {"where": {"status": OrgMemberStatus.ACTIVE}},
            "Teams": {
                "where": _DEFAULT_TEAM,
                "order_by": _DEFAULT_TEAM_ORDER,
                "take": 1,
                "include": {
                    "Members": {
                        "where": {"status": OrgMemberStatus.ACTIVE},
                        "include": {"Use": True},
                    }
                },
            },
        }
    }
}


async def get_personal_org_context(
    user_id: str,
) -> tuple[OrgResponse, TeamResponse | None] | None:
    """The user's personal org and its default team, as the workspace list
    shows it, read together: all a personal account needs to open its
    workspace (``GET /api/orgs/default``).

    The same canonical org `get_user_default_team` finds, bootstrapped the
    same way on first touch. None when the user has none and none could be
    made; the team is None when the org has no default team.
    """
    member = await _find_personal_org_member(user_id, _WITH_DEFAULT_TEAM)
    if member is None:
        if await _bootstrap_personal_org(user_id) is None:
            logger.warning(
                f"User {user_id} has no personal org — "
                "account may be in inconsistent state"
            )
            return None
        member = await _find_personal_org_member(user_id, _WITH_DEFAULT_TEAM)
    if member is None or member.Org is None:
        return None
    org = member.Org
    org_response = OrgResponse.from_db(org, member_count=len(org.Members or []))
    team = next(iter(org.Teams or []), None)
    if team is None:
        return org_response, None
    members = team.Members or []
    mine = next((row for row in members if row.userId == user_id), None)
    return org_response, TeamResponse.from_db(
        team,
        member_count=len(members),
        is_member=mine is not None,
        is_team_admin=mine is not None and mine.isAdmin,
        last_used_at=team_use.last_used_at(mine),
    )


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
    Nothing to inherit stays ``(None, None)``.
    """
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
    on_converted: Callable[[Prisma], Awaitable[object]] | None = None,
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
        on_converted=on_converted,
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
    *,
    needs_grant: bool = False,
    for_team_plan: bool = False,
) -> OrgResponse:
    """Create a team organization and make the user the owner. With
    *needs_grant*, only an admin's grant lets them, and it still has to. With
    *for_team_plan*, only together with the plan an admin set up for them. A
    *description*, an empty one too, is kept rather than the text AutoGPT's staff
    wrote with that plan.

    The organizations journey makes its team organizations with the same rows
    (``TEAM_ORG_INSERT`` in ``frontend/src/playwright/journeys/organizations.ts``)
    while creating one is off in hosted CI; change both together.

    Raises:
        ValueError: If the slug is already taken by another org or alias.
        NotAuthorizedError: The grant was taken back since it was asked for.
        ConflictError: The plan can't start with this organization any more.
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
    # default workspace, owner membership, profile, seat, or balance row, nor
    # without the plan and credits an admin set up for its buyer.
    async with transaction() as tx:
        await check_membership_count(tx, user_id)
        if needs_grant and not await holds_grant(tx, user_id):
            raise NotAuthorizedError(CREATION_REFUSED)
        org = await write_team_org(tx, name, slug, user_id, description)
        await log_company_text(tx, org.id, user_id, None, org.description)
        # A granted creator's organization passes access on to its members
        # and invitees, whoever owns it later.
        await enable_for_owner_grant(tx, org.id, user_id)
        has_team_plan = await fill_new_org(
            tx, org.id, user_id, keeps_its_text=description is not None
        )
        if for_team_plan and not has_team_plan:
            raise ConflictError(TEAM_PLAN_NOT_READY)
        if has_team_plan:
            # With the text that came with the plan, if any.
            org = await tx.organization.find_unique_or_raise(where={"id": org.id})
    if has_team_plan:
        await forget_org_access_best_effort(user_id)

    return OrgResponse.from_db(org, member_count=1)


TEAM_PLAN_NOT_READY = (
    "Your team plan can't start with this organization any more, so it wasn't "
    "created. Reload the page to see what changed."
)


async def write_team_org(
    tx: Prisma, name: str, slug: str, user_id: str, description: str | None = None
) -> Organization:
    """A team organization's rows, *user_id* its owner. The caller has counted
    their memberships (`check_membership_count`) in this transaction."""
    org = await tx.organization.create(
        data={
            "name": name,
            "slug": slug,
            "description": as_company_text(description),
            "isPersonal": False,
            "bootstrapUserId": user_id,
            "settings": "{}",
        }
    )

    await tx.orgmember.create(
        data={
            "orgId": org.id,
            "userId": user_id,
            "isOwner": True,
            "isAdmin": True,
            "status": "ACTIVE",
        }
    )

    workspace = await tx.team.create(
        data={
            "name": general_team.GENERAL_TEAM_NAME,
            "orgId": org.id,
            "isDefault": True,
            "joinPolicy": "OPEN",
            "createdByUserId": user_id,
        }
    )

    await tx.teammember.create(
        data={
            "teamId": workspace.id,
            "userId": user_id,
            "isAdmin": True,
            "status": "ACTIVE",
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
            "seatType": "FREE",
            "status": "ACTIVE",
            "assignedByUserId": user_id,
        }
    )

    # Create zero-balance row so credit operations don't need upsert
    await tx.orgbalance.create(data={"orgId": org.id, "balance": 0})
    return org


async def list_user_orgs(user_id: str) -> list[OrgResponse]:
    """List the user's non-deleted organizations: personal first, then the
    rest in the order the user joined them."""
    memberships = await prisma.orgmember.find_many(
        where={
            "userId": user_id,
            "status": "ACTIVE",
            "Org": {"deletedAt": None},
        },
        include={"Org": True},
        # Oldest membership first, by createdAt like get_request_context's
        # default-org lookup; id only breaks exact ties.
        order=[{"createdAt": "asc"}, {"id": "asc"}],
    )
    counts = await _active_member_counts(
        [m.Org.id for m in memberships if m.Org is not None]
    )
    orgs = [
        OrgResponse.from_db(m.Org, member_count=counts.get(m.Org.id, 0))
        for m in memberships
        if m.Org is not None
    ]
    return sorted(orgs, key=lambda org: not org.is_personal)


async def _active_member_count(org_id: str) -> int:
    """How many active members the organization has, as its member list
    shows them (`list_org_members`)."""
    return await prisma.orgmember.count(
        where={"orgId": org_id, "status": OrgMemberStatus.ACTIVE}
    )


async def _active_member_counts(org_ids: list[str]) -> dict[str, int]:
    """`_active_member_count` for each of *org_ids*, in one grouped read; an
    organization with none is left out."""
    if not org_ids:
        return {}
    rows = await prisma.orgmember.group_by(
        by=["orgId"],
        where={"orgId": {"in": org_ids}, "status": OrgMemberStatus.ACTIVE},
        count=True,
    )
    return {
        row["orgId"]: (row.get("_count") or {}).get("_all") or 0
        for row in rows
        if "orgId" in row
    }


async def is_org_member(org_id: str, user_id: str) -> bool:
    member = await prisma.orgmember.find_first(
        where={
            "orgId": org_id,
            "userId": user_id,
            "status": "ACTIVE",
            "Org": {"deletedAt": None},
        }
    )
    return member is not None


async def get_org(org_id: str) -> OrgResponse:
    """Get organization details."""
    org = await prisma.organization.find_unique(where={"id": org_id})
    if org is None or org.deletedAt is not None:
        raise NotFoundError(f"Organization {org_id} not found")
    return OrgResponse.from_db(org, member_count=await _active_member_count(org_id))


async def update_org(
    org_id: str,
    data: UpdateOrgData,
    actor_user_id: str | None = None,
) -> OrgResponse:
    """Update organization fields. Creates a RENAME alias if slug changes.

    Only accepts the structured UpdateOrgData model — no arbitrary dict keys.
    """
    async with prisma.tx(timeout=TRANSACTION_TIMEOUT) as tx:
        await _lock_authorized_org_action(
            tx, org_id, actor_user_id, OrgAction.RENAME_ORG
        )
        existing = None
        existing_alias = None
        if data.slug is not None:
            existing = await tx.organization.find_unique(where={"slug": data.slug})
            existing_alias = await tx.organizationalias.find_unique(
                where={"aliasSlug": data.slug}
            )

        current = await tx.organization.find_unique(where={"id": org_id})
        if current is None or current.deletedAt is not None:
            raise NotFoundError(f"Organization {org_id} not found")

        update_dict: dict = {}
        if data.name is not None:
            update_dict["name"] = data.name
        if data.description is not None:
            # An empty text clears it, for the next chats as well.
            update_dict["description"] = as_company_text(data.description)
        if data.avatar_url is not None:
            update_dict["avatarUrl"] = data.avatar_url
        if (settings := _changed_settings(current, data)) is not None:
            update_dict["settings"] = Json(settings)
        if data.slug is not None:
            if existing and existing.id != org_id:
                raise ValueError(f"Slug '{data.slug}' is already in use")
            if existing_alias and existing_alias.organizationId != org_id:
                raise ValueError(f"Slug '{data.slug}' is already in use as an alias")
            if current.slug != data.slug:
                if existing_alias:
                    await tx.organizationalias.delete(where={"aliasSlug": data.slug})
                await tx.organizationalias.create(
                    data={
                        "organizationId": org_id,
                        "aliasSlug": current.slug,
                        "aliasType": "RENAME",
                    }
                )
            update_dict["slug"] = data.slug

        if update_dict:
            await tx.organization.update(where={"id": org_id}, data=update_dict)
        if settings is not None and actor_user_id is not None:
            await _audit_workflow_managers(tx, current, settings, actor_user_id)
        if "description" in update_dict and actor_user_id is not None:
            await log_company_text(
                tx,
                org_id,
                actor_user_id,
                current.description,
                update_dict["description"],
            )

        profile_update: dict = {}
        if data.name is not None:
            profile_update["displayName"] = data.name
        if data.slug is not None:
            profile_update["username"] = data.slug
        if profile_update:
            await tx.organizationprofile.update(
                where={"organizationId": org_id}, data=profile_update
            )

    return await get_org(org_id)


async def delete_org(org_id: str, actor_user_id: str | None = None) -> None:
    """Soft-delete an organization. Cannot delete personal orgs.

    Sets deletedAt instead of hard-deleting to preserve financial records.
    """
    async with prisma.tx(timeout=TRANSACTION_TIMEOUT) as tx:
        await _lock_authorized_org_action(
            tx, org_id, actor_user_id, OrgAction.DELETE_ORG
        )
        await execute_raw_with_schema(
            'UPDATE {schema_prefix}"Organization" '
            'SET "updatedAt" = "updatedAt" WHERE "id" = $1',
            org_id,
            client=tx,
        )
        org = await tx.organization.find_unique(where={"id": org_id})
        if org is None:
            raise NotFoundError(f"Organization {org_id} not found")
        if org.isPersonal:
            raise ValueError("Cannot delete a personal organization.")
        if org.deletedAt is not None:
            raise ValueError("Organization is already deleted")

        now = datetime.now(timezone.utc)
        await tx.organization.update(where={"id": org_id}, data={"deletedAt": now})
        # A deleted org's pending invitations can no longer be accepted.
        await tx.orginvitation.update_many(
            where={"orgId": org_id, "acceptedAt": None, "revokedAt": None},
            data={"revokedAt": now},
        )
    # Its members are refused as no longer allowed there from now on, not
    # served by the plan its cached snapshot still holds for up to a minute.
    forget_org_plan(org_id)


async def convert_personal_org(org_id: str, user_id: str) -> OrgResponse:
    """Convert a personal org to a team org.

    Creates a new personal org for the user so they always have one.
    Existing resources (agents, store listings) stay in the team org —
    that's the point of converting. The team org's balance starts at zero;
    the user keeps their own credits.

    The old org becomes a team org in the transaction that creates the new
    personal org, so a failure leaves it untouched.
    """
    # Authorize under the live org lock; the flip itself happens in the
    # transaction that creates the new personal org (``replaces_org_id``),
    # which refuses an org that is no longer personal.
    async with prisma.tx(timeout=TRANSACTION_TIMEOUT) as tx:
        await _lock_authorized_org_action(tx, org_id, user_id, OrgAction.DELETE_ORG)
        org = await tx.organization.find_unique(where={"id": org_id})
        if org is None or org.deletedAt is not None:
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
        check_first=lambda tx: _check_conversion(tx, org_id, user_id),
        on_converted=lambda tx: _becomes_company(tx, org_id, user_id),
    )
    # New runs bill the team org's balance now, not after the cached minute,
    # and its own plan, not its owner's, decides what its members may use.
    forget_personal_org_owner(org_id)
    forget_org_plan(org_id)
    # A setup that went on it may have given them their access.
    await forget_org_access_best_effort(user_id)

    return await get_org(org_id)


async def _check_conversion(tx: Prisma, org_id: str, user_id: str) -> None:
    """The conversion's first statements. The new personal org is a
    membership like any other (`check_membership_count`). Then come the locks
    that `_becomes_company`'s writes to the default team take, in the order a
    live check takes them: every active member's org-user lock, the org's,
    then each live default team's. Taken by those writes, one member at a
    time, a member's lock would come after the org's, and a check holding it
    while it waits for the org's would deadlock with the conversion. They come
    before the flip writes the org's row, as a membership change locks that
    row only after the org's lock. Someone who joins between the members' read
    and the org's lock makes it a `ConflictError`: their lock would come too
    late."""
    await check_membership_count(tx, user_id)
    member_ids = await _active_member_ids(tx, org_id)
    await lock_live_org_membership_scopes(tx, org_id, [user_id, *member_ids])
    if set(await _active_member_ids(tx, org_id)) - set(member_ids):
        raise ConflictError(
            f"Someone joined organization {org_id} while it was being "
            "converted; try again"
        )
    default_teams = await tx.team.find_many(where={"orgId": org_id, **_DEFAULT_TEAM})
    for team_id in sorted(team.id for team in default_teams):
        await lock_live_team_scope(tx, team_id)


async def _becomes_company(tx: Prisma, org_id: str, user_id: str) -> None:
    """What the conversion writes with the flip. A granted owner's access
    passes on, as a new team org's would, and so does the plan an admin set
    up for them. The default team becomes General,
    and everyone active in the organization is in it with their organization
    role (`general_team`), as a personal organization's members from before
    that rule may not be: two statements, however many members there are.
    `_check_conversion` took their locks. A description from when it was one
    person's isn't what the company says about itself, so it goes."""
    await enable_for_owner_grant(tx, org_id, user_id)
    org = await tx.organization.find_unique_or_raise(where={"id": org_id})
    if org.description is not None:
        await tx.organization.update(where={"id": org_id}, data={"description": None})
        await log_company_text(tx, org_id, user_id, org.description, None)
    await fill_new_org(tx, org_id, user_id)
    await general_team.name_default_team_general(tx, org_id)
    member_ids = await _active_member_ids(tx, org_id)
    await general_team.add_to_default_teams(tx, org_id, member_ids)
    await general_team.mirror_org_roles(tx, org_id, member_ids)


async def _active_member_ids(client: Prisma, org_id: str) -> list[str]:
    members = await client.orgmember.find_many(
        where={"orgId": org_id, "status": OrgMemberStatus.ACTIVE}
    )
    return sorted(member.userId for member in members)


# ---------------------------------------------------------------------------
# Members
# ---------------------------------------------------------------------------


async def list_org_members(org_id: str) -> list[OrgMemberResponse]:
    """List all active members of an organization."""
    members = await prisma.orgmember.find_many(
        where={"orgId": org_id, "status": "ACTIVE"},
        include={"User": True},
    )
    return [OrgMemberResponse.from_db(m) for m in members]


async def lock_org_membership(client: Prisma, org_id: str, user_id: str) -> None:
    await lock_live_org_membership_scope(client, org_id, user_id)
    await execute_raw_with_schema(
        'UPDATE {schema_prefix}"User" SET "updatedAt" = "updatedAt" WHERE "id" = $1',
        user_id,
        client=client,
    )
    await execute_raw_with_schema(
        'UPDATE {schema_prefix}"Organization" '
        'SET "updatedAt" = "updatedAt" WHERE "id" = $1',
        org_id,
        client=client,
    )


async def assert_not_last_team_admin(client: Prisma, org_id: str, user_id: str) -> None:
    memberships = await client.teammember.find_many(
        where={
            "userId": user_id,
            "isAdmin": True,
            "status": "ACTIVE",
            # The default team's admins are the organization's
            # (`general_team`), so it never runs out of them.
            "Team": {"is": {"orgId": org_id, "archivedAt": None, "isDefault": False}},
        }
    )
    for team_id in sorted(membership.teamId for membership in memberships):
        await execute_raw_with_schema(
            'UPDATE {schema_prefix}"Team" SET "updatedAt" = "updatedAt" '
            'WHERE "id" = $1 AND "orgId" = $2',
            team_id,
            org_id,
            client=client,
        )
        other_admins = await client.teammember.count(
            where={
                "teamId": team_id,
                "userId": {"not": user_id},
                "isAdmin": True,
                "status": "ACTIVE",
            }
        )
        if other_admins == 0:
            raise ValueError(
                "Cannot remove this member while they are the last admin of a "
                "workspace. Promote another workspace member first."
            )


async def add_org_member(
    org_id: str,
    user_id: str,
    is_admin: bool = False,
    is_billing_manager: bool = False,
    invited_by: str | None = None,
) -> OrgMemberResponse:
    """Add a member to an organization and its default workspace."""
    async with transaction() as tx:
        await check_membership_count(tx, user_id, joining_org_id=org_id)
        await _lock_authorized_org_action(
            tx,
            org_id,
            invited_by,
            OrgAction.MANAGE_MEMBERS,
            [user_id],
        )
        await lock_org_membership(tx, org_id, user_id)
        member = await tx.orgmember.create(
            data={
                "orgId": org_id,
                "userId": user_id,
                "isAdmin": is_admin,
                "isBillingManager": is_billing_manager,
                "status": "ACTIVE",
                "invitedByUserId": invited_by,
            },
            include={"User": True},
        )
        await _revoke_pending_member_invitations(org_id, user_id, tx)

        # Every live default team, with the organization's roles there.
        for default_team in await tx.team.find_many(
            where={"orgId": org_id, **_DEFAULT_TEAM}
        ):
            await tx.teammember.create(
                data={
                    "teamId": default_team.id,
                    "userId": user_id,
                    "isAdmin": general_team.is_admin(member),
                    "isBillingManager": member.isBillingManager,
                    "status": "ACTIVE",
                }
            )

    return OrgMemberResponse.from_db(member)


class TooManyOrganizationsError(ValueError):
    """One more membership would pass `MAX_ORGS_PER_USER`."""


async def check_membership_count(
    tx: Prisma, user_id: str, *, joining_org_id: str | None = None
) -> None:
    """Refuse a membership past `MAX_ORGS_PER_USER`; the transaction's first call.

    Bounded at the write, because the listing has no page to truncate. The lock
    makes concurrent adds count one after another, which needs READ COMMITTED.
    """
    await lock_account_orgs(tx, user_id)
    where: OrgMemberWhereInput = {
        "userId": user_id,
        "status": "ACTIVE",
        "Org": {"deletedAt": None},
    }
    if joining_org_id:
        # Re-joining the same org stays the unique violation callers expect.
        where["orgId"] = {"not": joining_org_id}
    if await tx.orgmember.count(where=where) >= MAX_ORGS_PER_USER:
        raise TooManyOrganizationsError(
            f"An account belongs to at most {MAX_ORGS_PER_USER} organizations"
        )


async def update_org_member(
    org_id: str,
    user_id: str,
    is_admin: bool | None,
    is_billing_manager: bool | None,
    requesting_user_id: str | None = None,
) -> OrgMemberResponse:
    """Update a member's role flags. Only the owner changes them."""
    async with transaction() as tx:
        actor = await _lock_authorized_org_action(
            tx,
            org_id,
            requesting_user_id,
            OrgAction.MANAGE_MEMBERS,
            [user_id],
        )
        await lock_org_membership(tx, org_id, user_id)
        member = await tx.orgmember.find_unique(
            where={"orgId_userId": {"orgId": org_id, "userId": user_id}}
        )
        if member is None:
            raise NotFoundError(f"Member {user_id} not found in org {org_id}")
        if member.isOwner:
            raise ValueError(
                "Cannot change the owner's role flags directly. Use transfer-ownership."
            )
        require_owner_for_role_change(
            actor,
            is_admin=member.isAdmin,
            is_billing_manager=member.isBillingManager,
            wants_admin=is_admin,
            wants_billing_manager=is_billing_manager,
        )

        update_data: dict = {}
        if is_admin is not None:
            update_data["isAdmin"] = is_admin
        if is_billing_manager is not None:
            update_data["isBillingManager"] = is_billing_manager

        if update_data:
            await tx.orgmember.update(
                where={"orgId_userId": {"orgId": org_id, "userId": user_id}},
                data=update_data,
            )
            await _revoke_pending_member_invitations(org_id, user_id, tx)
            # Every live default team holds the new role too.
            await general_team.mirror_org_roles(tx, org_id, [user_id])

    members = await list_org_members(org_id)
    match = next((m for m in members if m.user_id == user_id), None)
    if match is None:
        raise NotFoundError(f"Member {user_id} not found in org {org_id} after update")
    return match


async def _revoke_pending_member_invitations(
    org_id: str,
    user_id: str,
    client: Prisma | None = None,
) -> None:
    db = client or prisma
    user = await db.user.find_unique(where={"id": user_id})
    filters: list[dict] = [{"targetUserId": user_id}]
    if user is not None and user.email:
        filters.append({"email": {"equals": user.email, "mode": "insensitive"}})
    await db.orginvitation.update_many(
        where={
            "orgId": org_id,
            "acceptedAt": None,
            "revokedAt": None,
            "OR": filters,
        },
        data={"revokedAt": datetime.now(timezone.utc)},
    )


def _resource_where(org_id: str, user_id: str, team_id: str | None) -> dict:
    where = {"organizationId": org_id, "userId": user_id}
    if team_id is not None:
        where["teamId"] = team_id
    return where


def _workspace_resource_where(org_id: str, user_id: str, team_id: str | None) -> dict:
    where = {
        "organizationId": org_id,
        "Workspace": {"is": {"userId": user_id}},
        "isDeleted": False,
    }
    if team_id is not None:
        where["teamId"] = team_id
    return where


async def assert_no_owned_resources(
    client: Prisma, org_id: str, user_id: str, team_id: str | None = None
) -> None:
    """Refuse removing a member who still owns what needs a new owner.

    An organization removal has handed over or deleted what they had there
    by now, so this catches only what slipped in meanwhile; a team removal
    still asks for their things in the team to be moved or deleted first.
    API keys aren't counted: a key goes with the membership it was made in,
    and each removal revokes the member's keys for the organization or the
    team it ends.
    """
    where = _resource_where(org_id, user_id, team_id)
    expert_where = {
        "organizationId": org_id,
        **owned_rows_where(user_id),
        "isArchived": False,
    }
    if team_id is not None:
        expert_where["teamId"] = team_id
    workspace_where = _workspace_resource_where(org_id, user_id, team_id)
    counts = [
        await client.agentgraph.count(where=where),
        await client.libraryagent.count(where={**where, "isDeleted": False}),
        await client.libraryfolder.count(where={**where, "isDeleted": False}),
        await client.agentpreset.count(where={**where, "isDeleted": False}),
        await client.integrationwebhook.count(where=where),
        await client.chatsession.count(where=where),
        await client.agentgraphexecution.count(
            where={
                **where,
                "executionStatus": {
                    "in": ["INCOMPLETE", "QUEUED", "RUNNING", "REVIEW"]
                },
            }
        ),
        await client.expert.count(where=expert_where),
        await client.userworkspacefile.count(where=workspace_where),
        await client.userworkspacefolder.count(where=workspace_where),
    ]
    if any(counts):
        scope = "workspace" if team_id is not None else "organization"
        raise ValueError(
            f"Cannot remove this member while they own active resources in the {scope}. "
            "Transfer or delete those resources first."
        )


async def assert_no_owned_schedules(
    org_id: str, user_id: str, team_ids: list[str], team_id: str | None = None
) -> None:
    from backend.util.clients import get_scheduler_client

    schedules = await get_scheduler_client().get_execution_schedules(
        user_id=user_id,
        organization_id=org_id,
        team_ids=team_ids,
        include_paused=True,
    )
    # Listed with the organization's visibility, which takes in its members'
    # org-home schedules too: only the member's own count.
    schedules = [
        schedule
        for schedule in schedules
        if schedule.user_id == user_id
        and schedule.organization_id == org_id
        and (team_id is None or schedule.team_id == team_id)
    ]
    if schedules:
        scope = "workspace" if team_id is not None else "organization"
        raise ValueError(
            f"Cannot remove this member while they own schedules in the {scope}. "
            "Delete those schedules first."
        )


async def start_org_member_removal(
    org_id: str, user_id: str, requesting_user_id: str
) -> None:
    """Check the member may be removed, and suspend their membership, so
    nothing new of theirs starts or is made in the organization while their
    part of it is cleared (`member_removal.py`)."""
    async with prisma.tx(timeout=TRANSACTION_TIMEOUT) as tx:
        actor = await _lock_authorized_org_action(
            tx,
            org_id,
            requesting_user_id,
            OrgAction.MANAGE_MEMBERS,
            [user_id],
        )
        await lock_org_membership(tx, org_id, user_id)
        member = await tx.orgmember.find_unique(
            where={"orgId_userId": {"orgId": org_id, "userId": user_id}}
        )
        if member is None or member.status != "ACTIVE":
            raise NotFoundError(f"Member {user_id} not found in org {org_id}")
        if member.isOwner:
            raise ValueError("Cannot remove the org owner. Transfer ownership first.")
        require_owner_for_role_holder(
            actor,
            is_admin=member.isAdmin,
            is_billing_manager=member.isBillingManager,
        )
        if user_id == requesting_user_id:
            raise ValueError("Cannot remove yourself from an organization.")
        other_memberships = await tx.orgmember.count(
            where={
                "userId": user_id,
                "status": "ACTIVE",
                "orgId": {"not": org_id},
                "Org": {"is": {"deletedAt": None}},
            }
        )
        if other_memberships == 0:
            raise ValueError(
                "Cannot remove this member — they have no other organization "
                "memberships and would be locked out."
            )
        await assert_not_last_team_admin(tx, org_id, user_id)
        await tx.orgmember.update(
            where={"orgId_userId": {"orgId": org_id, "userId": user_id}},
            data={"status": "SUSPENDED"},
        )


async def finalize_org_member_removal(
    org_id: str,
    user_id: str,
    requesting_user_id: str,
) -> None:
    """End the suspended membership once nothing of theirs is left in the
    organization: the invitations sent to them and those they sent are
    revoked, their memberships go, and the keys they made there are revoked
    with them, in the same transaction, so a removal that ends, however it
    ends, leaves none of their keys or invitations acting in the
    organization."""
    user = await prisma.user.find_unique(where={"id": user_id})
    async with prisma.tx(timeout=TRANSACTION_TIMEOUT) as tx:
        await _lock_authorized_org_action(
            tx,
            org_id,
            requesting_user_id,
            OrgAction.MANAGE_MEMBERS,
            [user_id],
        )
        await lock_org_membership(tx, org_id, user_id)
        current = await tx.orgmember.find_unique(
            where={"orgId_userId": {"orgId": org_id, "userId": user_id}}
        )
        if current is None or current.status != "SUSPENDED":
            raise NotFoundError(f"Member {user_id} not found in org {org_id}")
        if current.isOwner:
            raise ValueError("Cannot remove the org owner. Transfer ownership first.")
        await assert_not_last_team_admin(tx, org_id, user_id)
        await assert_no_owned_resources(tx, org_id, user_id)
        invitation_identity: list[dict[str, object]] = [
            {"targetUserId": user_id},
            {"invitedByUserId": user_id},
        ]
        if user is not None and user.email:
            invitation_identity.append(
                {"email": {"equals": user.email, "mode": "insensitive"}}
            )
        await tx.orginvitation.update_many(
            where={
                "orgId": org_id,
                "acceptedAt": None,
                "revokedAt": None,
                "OR": invitation_identity,
            },
            data={"revokedAt": datetime.now(timezone.utc)},
        )
        teams = await tx.team.find_many(where={"orgId": org_id})
        await tx.teammember.delete_many(
            where={"teamId": {"in": [team.id for team in teams]}, "userId": user_id}
        )
        await tx.orgmember.delete(
            where={"orgId_userId": {"orgId": org_id, "userId": user_id}}
        )
        # Keys for the member's other organizations are kept.
        await revoke_api_keys(tx, {"userId": user_id, "organizationId": org_id})


async def member_team_ids(org_id: str, user_id: str) -> list[str]:
    """The organization's teams the member is active in."""
    memberships = await prisma.teammember.find_many(
        where={
            "userId": user_id,
            "status": "ACTIVE",
            "Team": {"is": {"orgId": org_id}},
        }
    )
    return [membership.teamId for membership in memberships]


async def restore_org_member(
    org_id: str, user_id: str, requesting_user_id: str
) -> None:
    """Give back a membership whose removal failed part-way, unless the
    organization went meanwhile."""
    async with prisma.tx(timeout=TRANSACTION_TIMEOUT) as tx:
        await lock_live_org_membership_scopes(tx, org_id, [requesting_user_id, user_id])
        org = await tx.organization.find_first(where={"id": org_id, "deletedAt": None})
        if org is not None:
            await tx.orgmember.update_many(
                where={"orgId": org_id, "userId": user_id, "status": "SUSPENDED"},
                data={"status": "ACTIVE"},
            )


async def transfer_ownership(
    org_id: str, current_owner_id: str, new_owner_id: str
) -> None:
    """Hand ownership to another member, who becomes an admin too; the old
    owner stays in the organization as an admin."""
    if current_owner_id == new_owner_id:
        raise ValueError("Cannot transfer ownership to the same user")

    async with prisma.tx(timeout=TRANSACTION_TIMEOUT) as tx:
        # An admin turning either owner's account on or off waits for the
        # transfer, so it reaches the organization where the transfer leaves it.
        await lock_account_orgs(tx, current_owner_id, new_owner_id)
        await _lock_authorized_org_action(
            tx,
            org_id,
            current_owner_id,
            OrgAction.DELETE_ORG,
            [new_owner_id],
        )
        await execute_raw_with_schema(
            'UPDATE {schema_prefix}"Organization" '
            'SET "updatedAt" = "updatedAt" WHERE "id" = $1',
            org_id,
            client=tx,
        )
        org = await tx.organization.find_unique(where={"id": org_id})
        if org is None or org.deletedAt is not None:
            raise NotFoundError(f"Organization {org_id} not found")
        if org.isPersonal:
            raise ValueError("Cannot transfer ownership of a personal organization")
        current = await tx.orgmember.find_unique(
            where={"orgId_userId": {"orgId": org_id, "userId": current_owner_id}}
        )
        if current is None or not current.isOwner or current.status != "ACTIVE":
            raise ValueError("Current user is not the org owner")

        new = await tx.orgmember.find_unique(
            where={"orgId_userId": {"orgId": org_id, "userId": new_owner_id}}
        )
        if new is None or new.status != "ACTIVE":
            raise NotFoundError(f"User {new_owner_id} is not a member of org {org_id}")

        # Two statements, the old owner's first: the one-owner index is checked
        # row by row, so a single UPDATE that swaps both rows fails whenever the
        # database happens to reach the new owner's row first. The old owner
        # stays in the organization as an admin.
        await execute_raw_with_schema(
            """
            UPDATE {schema_prefix}"OrgMember"
            SET "isOwner" = false, "isAdmin" = true, "updatedAt" = NOW()
            WHERE "orgId" = $1 AND "isOwner" = true AND "userId" <> $2
            """,
            org_id,
            new_owner_id,
            client=tx,
        )
        await execute_raw_with_schema(
            """
            UPDATE {schema_prefix}"OrgMember"
            SET "isOwner" = true, "isAdmin" = true, "updatedAt" = NOW()
            WHERE "orgId" = $1 AND "userId" = $2
            """,
            org_id,
            new_owner_id,
            client=tx,
        )
        # Both hold their new organization roles in the default team as well.
        await general_team.mirror_org_roles(
            tx, org_id, [current_owner_id, new_owner_id]
        )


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
    async with prisma.tx(timeout=TRANSACTION_TIMEOUT) as tx:
        await _lock_authorized_org_action(tx, org_id, user_id, OrgAction.RENAME_ORG)
        org = await tx.organization.find_unique(where={"id": org_id})
        if org is None or org.deletedAt is not None:
            raise NotFoundError(f"Organization {org_id} not found")
        existing_org = await tx.organization.find_unique(where={"slug": alias_slug})
        if existing_org:
            raise ValueError(f"Slug '{alias_slug}' is already used by an organization")
        existing_alias = await tx.organizationalias.find_unique(
            where={"aliasSlug": alias_slug}
        )
        if existing_alias:
            raise ValueError(f"Slug '{alias_slug}' is already used as an alias")
        alias = await tx.organizationalias.create(
            data={
                "organizationId": org_id,
                "aliasSlug": alias_slug,
                "aliasType": "MANUAL",
                "createdByUserId": user_id,
            }
        )
    return OrgAliasResponse.from_db(alias)
