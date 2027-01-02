"""Database operations for workspace management."""

import logging
from collections.abc import Callable
from datetime import datetime, timezone
from typing import cast

from autogpt_libs.auth.models import RequestContext
from autogpt_libs.auth.permissions import OrgAction, TeamAction
from prisma import Prisma
from prisma.enums import OrgMemberStatus, TeamExpertManagers, TeamJoinPolicy
from prisma.errors import UniqueViolationError
from prisma.models import ExpertRoutine, Team, TeamMember
from prisma.types import TeamMemberUpdateInput, TeamUpdateInput, TeamWhereInput

from backend.copilot.scheduled_chats.forget import forget_failures
from backend.data.auth.api_key import revoke_api_keys
from backend.data.db import (
    TRANSACTION_TIMEOUT,
    execute_raw_with_schema,
    prisma,
    query_raw_with_schema,
    transaction,
)
from backend.data.expert_access import (
    ROUTINES_WHEN_ARCHIVED,
    all_team_experts_where,
)
from backend.data.tenancy import (
    lock_live_org_membership_scopes,
    lock_live_org_or_team_permission_scope,
    lock_live_org_permission_scope,
    lock_live_org_scope,
    lock_live_team_scope,
)
from backend.util.exceptions import (
    CodedError,
    ConflictError,
    NotAuthorizedError,
    NotFoundError,
)
from backend.util.json import SafeJson
from backend.util.text_limits import MAX_NAME_LENGTH

from . import general_team, team_details, team_use
from .db import assert_no_owned_resources, lock_org_membership
from .team_model import TeamMemberResponse, TeamNameTaken, TeamResponse

logger = logging.getLogger(__name__)

# Bounded at the create, because the listing has no page to truncate.
MAX_TEAMS_PER_ORG = 500
# The actor of an audit row for a change no person asked for.
_NO_PERSON = "system"


async def _lock_team_manager(
    client: Prisma,
    org_id: str,
    ws_id: str,
    actor_user_id: str,
    team_action: TeamAction,
    related_user_ids: list[str] | None = None,
) -> None:
    if (
        await lock_live_org_or_team_permission_scope(
            client,
            actor_user_id,
            org_id,
            ws_id,
            OrgAction.MANAGE_WORKSPACES,
            team_action,
            related_user_ids,
        )
        is None
    ):
        raise NotAuthorizedError("Workspace management access was revoked")


class TeamNameTakenError(CodedError, ValueError):
    """Another team of the organization, archived or not, has the name."""

    def __init__(self, name: str) -> None:
        code: TeamNameTaken = "team_name_taken"
        super().__init__(
            f"Another team in this organization is already called {name}.", code
        )


async def create_team(
    org_id: str,
    name: str,
    user_id: str,
    description: str | None = None,
    join_policy: str = "OPEN",
    require_live_permission: bool = False,
) -> TeamResponse:
    """Create a workspace and make the creator an admin."""
    async with transaction() as tx:
        await _check_team_count(tx, org_id)
        await lock_org_membership(tx, org_id, user_id)
        member = await tx.orgmember.find_first(
            where={
                "orgId": org_id,
                "userId": user_id,
                "status": OrgMemberStatus.ACTIVE,
                "Org": {"is": {"deletedAt": None}},
            }
        )
        if member is None or (
            require_live_permission and not (member.isOwner or member.isAdmin)
        ):
            raise NotAuthorizedError("Team creation access was revoked")
        if general_team.is_reserved_name(name):
            raise ValueError(general_team.RESERVED_NAME_REFUSAL)
        try:
            ws = await tx.team.create(
                data={
                    "name": name,
                    "orgId": org_id,
                    "description": description,
                    "joinPolicy": TeamJoinPolicy(join_policy),
                    "createdByUserId": user_id,
                }
            )
        except UniqueViolationError as e:
            raise TeamNameTakenError(name) from e
        membership = await tx.teammember.create(
            data={
                "teamId": ws.id,
                "userId": user_id,
                "isAdmin": True,
                "status": OrgMemberStatus.ACTIVE,
            }
        )

    return _team_response(ws, membership, member_count=1, redact_description=False)


async def _check_team_count(tx: Prisma, org_id: str) -> None:
    """Refuse a workspace past `MAX_TEAMS_PER_ORG`; the transaction's first call.

    The lock makes concurrent creates count one after another, which needs
    READ COMMITTED.
    """
    await tx.execute_raw("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
    await tx.execute_raw(
        "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
        f"org-teams:{org_id}",
    )
    if await tx.team.count(where={"orgId": org_id, "archivedAt": None}) >= (
        MAX_TEAMS_PER_ORG
    ):
        raise ValueError(
            f"An organization holds at most {MAX_TEAMS_PER_ORG} workspaces"
        )


async def _member_facts(
    team_ids: list[str], user_id: str
) -> tuple[dict[str, TeamMember], dict[str, int]]:
    """Compute per-caller membership and active member counts in bulk.

    Returns the caller's ACTIVE membership rows among ``team_ids``, by team and
    each with its use row (``TeamMemberUse``), plus a ``team_id -> active
    member count`` map. A fixed number of queries regardless of team count, so
    callers avoid an N+1 over the returned teams.
    """
    if not team_ids:
        return {}, {}

    caller_rows = await prisma.teammember.find_many(
        where={
            "teamId": {"in": team_ids},
            "userId": user_id,
            "status": OrgMemberStatus.ACTIVE,
        },
        include={"Use": True},
    )
    mine = {row.teamId: row for row in caller_rows}

    count_rows = await prisma.teammember.group_by(
        by=["teamId"],
        where={"teamId": {"in": team_ids}, "status": OrgMemberStatus.ACTIVE},
        count=True,
    )
    count_by_team = {
        row["teamId"]: (row.get("_count") or {}).get("_all") or 0
        for row in count_rows
        if "teamId" in row
    }
    return mine, count_by_team


def _team_response(
    ws: Team,
    membership: TeamMember | None,
    member_count: int,
    redact_description: bool,
) -> TeamResponse:
    """*ws* as the caller sees it, with their active *membership* of it."""
    return TeamResponse.from_db(
        ws,
        member_count=member_count,
        is_member=membership is not None,
        redact_description=redact_description,
        is_team_admin=membership is not None and membership.isAdmin,
        last_used_at=team_use.last_used_at(membership),
    )


async def _team_response_after_write(
    client: Prisma, ws: Team, user_id: str | None
) -> TeamResponse:
    """*ws* for the answer to a write by *user_id*: their active membership of
    it, with its use, and its active member count, read by *client*, which can
    see the write. As their list shows it, but for its description, never
    hidden here: their list hides a private team's from someone not in it, and
    a writer outside a private team is one who manages it."""
    membership = None
    if user_id is not None:
        membership = await client.teammember.find_first(
            where={
                "teamId": ws.id,
                "userId": user_id,
                "status": OrgMemberStatus.ACTIVE,
            },
            include={"Use": True},
        )
    member_count = await client.teammember.count(
        where={"teamId": ws.id, "status": OrgMemberStatus.ACTIVE}
    )
    return _team_response(ws, membership, member_count, redact_description=False)


async def list_teams(
    org_id: str,
    user_id: str,
    can_manage_workspaces: bool = False,
    detail_for: RequestContext | None = None,
) -> list[TeamResponse]:
    """List workspaces visible to the caller, with a per-caller is_member flag.

    Regular members see all OPEN workspaces plus PRIVATE ones they belong to.
    Org admins (can_manage_workspaces) additionally see PRIVATE workspaces they
    are not in — as name + member count only, with the description redacted
    ("governance without surveillance").

    With ``detail_for``, the caller's live context, each team also carries what
    the All teams page shows (`team_details.add_details`): its workflow count
    where they may view its workflows, and its admins for an org admin.
    """
    where: TeamWhereInput = {"orgId": org_id, "archivedAt": None}
    if not can_manage_workspaces:
        where["OR"] = [
            {"joinPolicy": "OPEN"},
            {
                "Members": {
                    "some": {"userId": user_id, "status": OrgMemberStatus.ACTIVE}
                }
            },
        ]

    workspaces = await prisma.team.find_many(where=where, order={"createdAt": "asc"})
    mine, count_by_team = await _member_facts([ws.id for ws in workspaces], user_id)
    teams = [
        _team_response(
            ws,
            mine.get(ws.id),
            count_by_team.get(ws.id, 0),
            redact_description=(
                can_manage_workspaces and ws.joinPolicy != "OPEN" and ws.id not in mine
            ),
        )
        for ws in workspaces
    ]
    if detail_for is None:
        return teams
    viewable = {
        ws.id
        for ws in workspaces
        if team_details.may_view_workflows(detail_for, ws, mine.get(ws.id))
    }
    return await team_details.add_details(
        org_id, teams, viewable, user_id, include_admins=can_manage_workspaces
    )


async def get_team(ws_id: str, expected_org_id: str | None = None) -> TeamResponse:
    """Get workspace details. Validates org ownership if expected_org_id is given."""
    ws = await prisma.team.find_unique(where={"id": ws_id})
    if ws is None or ws.archivedAt is not None:
        raise NotFoundError(f"Workspace {ws_id} not found")
    if expected_org_id and ws.orgId != expected_org_id:
        raise NotFoundError(f"Workspace {ws_id} not found in org {expected_org_id}")
    return TeamResponse.from_db(ws)


async def get_team_for_viewer(
    ws_id: str,
    org_id: str,
    user_id: str,
    can_manage_workspaces: bool = False,
    detail_for: RequestContext | None = None,
) -> TeamResponse:
    """Get workspace details with the same visibility rules as list_teams, and with
    ``detail_for``, the caller's live context, the workflow count by its rules too.

    OPEN workspaces and workspaces the caller belongs to are returned in full.
    Org admins (can_manage_workspaces) may view a PRIVATE workspace they are not
    in, but with the description redacted. A regular member asking for a PRIVATE
    workspace they don't belong to gets NotFoundError — the details route mirrors
    list visibility rather than exposing every team by id.
    """
    ws = await prisma.team.find_unique(where={"id": ws_id})
    if ws is None or ws.archivedAt is not None:
        raise NotFoundError(f"Workspace {ws_id} not found")
    if ws.orgId != org_id:
        raise NotFoundError(f"Workspace {ws_id} not found in org {org_id}")

    mine, count_by_team = await _member_facts([ws_id], user_id)
    membership = mine.get(ws_id)
    is_open = ws.joinPolicy == "OPEN"
    if not is_open and membership is None and not can_manage_workspaces:
        raise NotFoundError(f"Workspace {ws_id} not found")

    team = _team_response(
        ws,
        membership,
        count_by_team.get(ws_id, 0),
        redact_description=not is_open and membership is None,
    )
    if detail_for is None:
        return team
    return await team_details.with_workflow_count(
        team,
        user_id,
        viewable=team_details.may_view_workflows(detail_for, ws, membership),
    )


async def update_team(
    ws_id: str,
    data: dict[str, str | None],
    *,
    org_id: str | None = None,
    actor_user_id: str | None = None,
) -> TeamResponse:
    """Update workspace fields. Guards the default workspace's name and join
    policy, keeps the name General for it (`general_team`), and refuses a name
    another team has."""
    update_data = cast(
        TeamUpdateInput, {k: v for k, v in data.items() if v is not None}
    )
    if data.get("joinPolicy") is not None:
        update_data["joinPolicy"] = TeamJoinPolicy(data["joinPolicy"])
    if data.get("expertManagers") is not None:
        update_data["expertManagers"] = TeamExpertManagers(data["expertManagers"])
    async with prisma.tx(timeout=TRANSACTION_TIMEOUT) as tx:
        if org_id is not None and actor_user_id is not None:
            await _lock_team_manager(
                tx,
                org_id,
                ws_id,
                actor_user_id,
                TeamAction.MANAGE_SETTINGS,
            )
        else:
            if "name" in update_data:
                # A rename holds its organization's lock, as
                # `_lock_team_manager` takes it (`_check_new_name`).
                team = await tx.team.find_unique(where={"id": ws_id})
                if team is not None:
                    await lock_live_org_scope(tx, team.orgId)
            await lock_live_team_scope(tx, ws_id)
        current = await tx.team.find_unique(where={"id": ws_id})
        if (
            current is None
            or current.archivedAt is not None
            or (org_id is not None and current.orgId != org_id)
        ):
            raise NotFoundError(f"Workspace {ws_id} not found")
        if not update_data:
            return await _team_response_after_write(tx, current, actor_user_id)
        new_name = update_data.get("name")
        if new_name is not None and new_name != current.name:
            new_name = update_data["name"] = await _check_new_name(
                tx, current, new_name
            )
        if "joinPolicy" in update_data and current.isDefault:
            raise ValueError("Cannot change the default workspace's join policy")
        try:
            updated = await tx.team.update(where={"id": ws_id}, data=update_data)
        except UniqueViolationError as e:
            if new_name is None:
                raise
            raise TeamNameTakenError(new_name) from e
        if updated is None:
            raise NotFoundError(f"Workspace {ws_id} not found")
        if actor_user_id and updated.expertManagers != current.expertManagers:
            await _audit_expert_managers(tx, current, updated, actor_user_id)
        return await _team_response_after_write(tx, updated, actor_user_id)


async def _audit_expert_managers(
    tx: Prisma, before: Team, after: Team, actor_user_id: str
) -> None:
    """Who changed who may hire, change and archive the team's experts."""
    await tx.auditlog.create(
        data={
            "organizationId": after.orgId,
            "teamId": after.id,
            "actorUserId": actor_user_id,
            "entityType": "Team",
            "entityId": after.id,
            "action": "TEAM_EXPERT_MANAGERS_CHANGED",
            "beforeJson": SafeJson({"expertManagers": str(before.expertManagers)}),
            "afterJson": SafeJson({"expertManagers": str(after.expertManagers)}),
        }
    )


async def _check_new_name(tx: Prisma, team: Team, new_name: str) -> str:
    """The name to save for *team* when it is renamed *new_name*: *new_name*,
    or General for a company's default team, given in any case or spacing.

    Refuse General's name, in any such spelling, for any other team; and for a
    company's default team any other name, or General while another team has
    it (`general_team`). A personal organization's default team keeps its
    name. Every create and rename in the organization holds the
    organization's lock from before it reads names (`_lock_team_manager`, the
    fallback in `update_team`, and `lock_org_membership` in `create_team`), so
    they check names one at a time: of two that would each make a team
    General, the second reads the first's."""
    if not team.isDefault:
        if general_team.is_reserved_name(new_name):
            raise ValueError(general_team.RESERVED_NAME_REFUSAL)
        return new_name
    is_personal = await general_team.is_personal_org(tx, team.orgId)
    if is_personal or not general_team.is_reserved_name(new_name):
        raise ValueError(general_team.rename_refusal(team.name, is_personal))
    # Archived teams count, as in `general_team.name_default_team_general`.
    others = await query_raw_with_schema(
        'SELECT "name" FROM {schema_prefix}"Team" WHERE "orgId" = $1 AND "id" <> $2',
        team.orgId,
        team.id,
        client=tx,
    )
    for other in others:
        if general_team.is_reserved_name(other["name"]):
            raise ValueError(general_team.general_taken_refusal(other["name"]))
    return general_team.GENERAL_TEAM_NAME


async def delete_team(
    ws_id: str,
    *,
    org_id: str | None = None,
    actor_user_id: str | None = None,
) -> None:
    """Archive a workspace without widening its resources to org-home.

    Its member rows go with it, and deleting each one takes that member's
    org-user lock, then the org's and the team's (the ``TeamMember``
    trigger). So every member's org-user lock is taken first, in the order a
    live-tenancy barrier takes them: org-user (the actor and the members,
    sorted), org, team. Taken after the org's, a member's would wait on a
    barrier holding it shared while that barrier waits on the org. Someone
    who joins between the members' read and the org's lock makes it a
    `ConflictError`: their lock would come too late."""
    ws = await prisma.team.find_unique(where={"id": ws_id})
    if ws is None or ws.archivedAt is not None:
        raise NotFoundError(f"Workspace {ws_id} not found")
    async with prisma.tx(timeout=TRANSACTION_TIMEOUT) as tx:
        effective_org_id = org_id or ws.orgId
        member_ids = await _team_member_ids(tx, ws_id)
        if actor_user_id is not None:
            if (
                await lock_live_org_permission_scope(
                    tx,
                    actor_user_id,
                    effective_org_id,
                    OrgAction.MANAGE_WORKSPACES,
                    member_ids,
                )
                is None
            ):
                raise NotAuthorizedError("Workspace management access was revoked")
        else:
            await lock_live_org_membership_scopes(tx, effective_org_id, member_ids)
        await _lock_team(tx, ws_id)
        if set(await _team_member_ids(tx, ws_id)) - set(member_ids):
            raise ConflictError(
                f"Someone joined workspace {ws_id} while it was being deleted; "
                "try again"
            )
        current = await tx.team.find_unique(where={"id": ws_id})
        if (
            current is None
            or current.archivedAt is not None
            or current.orgId != effective_org_id
        ):
            raise NotFoundError(f"Workspace {ws_id} not found")
        if current.isDefault:
            raise ValueError("Cannot delete the default workspace")

        await tx.team.update(
            where={"id": ws_id},
            data={
                "archivedAt": datetime.now(timezone.utc),
                "name": f"{current.name:<{MAX_NAME_LENGTH}} [deleted {ws_id}]",
                "slug": None,
            },
        )
        routines = await _archive_experts(tx, effective_org_id, ws_id, actor_user_id)
        await tx.teammember.delete_many(where={"teamId": ws_id})
        await tx.teaminvite.delete_many(where={"teamId": ws_id})
        # A member's key restricted to the workspace also names it as its
        # team; it is revoked and kept, as leaving the workspace revokes it.
        await tx.apikey.delete_many(where={"teamId": ws_id, "teamIdRestriction": None})
        await tx.integrationcredential.delete_many(where={"teamId": ws_id})
        await revoke_api_keys(tx, {"teamIdRestriction": ws_id})
    for routine in routines:
        await forget_failures(routine)


async def _archive_experts(
    tx: Prisma, org_id: str, ws_id: str, actor_user_id: str | None
) -> list[ExpertRoutine]:
    """Archive the experts the team owns, as nobody can reach them to stop them
    once it is gone, take every connection they were given, and switch their routines
    off. The team's lock keeps a hire from adding one meanwhile. Returns the routines
    as they were."""
    await tx.expertcredential.delete_many(
        where={"Expert": {"is": all_team_experts_where(org_id, ws_id)}}
    )
    experts = await tx.expert.find_many(
        where={**all_team_experts_where(org_id, ws_id), "isArchived": False}
    )
    if not experts:
        return []
    ids = [expert.id for expert in experts]
    await tx.expert.update_many(where={"id": {"in": ids}}, data={"isArchived": True})
    routines = await tx.expertroutine.find_many(where={"expertId": {"in": ids}})
    await tx.expertroutine.update_many(
        where={"expertId": {"in": ids}}, data=ROUTINES_WHEN_ARCHIVED
    )
    await tx.auditlog.create_many(
        data=[
            {
                "organizationId": org_id,
                "teamId": ws_id,
                "actorUserId": actor_user_id or _NO_PERSON,
                "entityType": "Expert",
                "entityId": expert.id,
                "action": "TEAM_EXPERT_ARCHIVED",
                "afterJson": SafeJson({"withItsTeam": True}),
            }
            for expert in experts
        ]
    )
    return routines


async def join_team(ws_id: str, user_id: str, org_id: str) -> TeamResponse:
    """Join a team oneself: an open one as anybody in the organization, a private
    one as the organization's owner or an admin, who look into it anyway. That is
    recorded, and the list of its members says so (`TeamMemberResponse`)."""
    async with prisma.tx(timeout=TRANSACTION_TIMEOUT) as tx:
        if (
            await lock_live_org_permission_scope(
                tx, user_id, org_id, OrgAction.VIEW_RESOURCES
            )
            is None
        ):
            raise ValueError(
                f"User {user_id} is not an active member of the organization"
            )
        await _lock_team(tx, ws_id)
        ws = await tx.team.find_unique(where={"id": ws_id})
        if ws is None or ws.archivedAt is not None:
            raise NotFoundError(f"Workspace {ws_id} not found")
        if ws.orgId != org_id:
            raise ValueError("Workspace does not belong to this organization")
        is_private = ws.joinPolicy != "OPEN"
        if is_private and not await _is_org_admin(tx, org_id, user_id):
            raise ValueError("Cannot self-join a PRIVATE workspace. Request an invite.")
        existing = await tx.teammember.find_unique(
            where={"teamId_userId": {"teamId": ws_id, "userId": user_id}}
        )
        if existing is not None and existing.status != "ACTIVE":
            raise ValueError("Workspace membership is being removed")
        if existing is None:
            await _add_joiner(tx, ws, user_id, by_themselves=is_private)
        return await _team_response_after_write(tx, ws, user_id)


async def _is_org_admin(tx: Prisma, org_id: str, user_id: str) -> bool:
    """Whether they are its owner or an admin of it, under the lock of the caller."""
    member = await tx.orgmember.find_unique(
        where={"orgId_userId": {"orgId": org_id, "userId": user_id}}
    )
    return (
        member is not None
        and member.status == OrgMemberStatus.ACTIVE
        and (member.isOwner or member.isAdmin)
    )


async def _add_joiner(
    tx: Prisma, ws: Team, user_id: str, *, by_themselves: bool
) -> None:
    """Make *user_id* a member of *ws*: of the organization's default team with
    their organization role (`general_team`), of any other team as a plain
    member. *by_themselves*, into a private team nobody of which let them in, is
    recorded."""
    is_admin = is_billing_manager = False
    if ws.isDefault:
        org_member = await tx.orgmember.find_unique_or_raise(
            where={"orgId_userId": {"orgId": ws.orgId, "userId": user_id}}
        )
        is_admin = general_team.is_admin(org_member)
        is_billing_manager = org_member.isBillingManager
    await tx.teammember.create(
        data={
            "teamId": ws.id,
            "userId": user_id,
            "status": OrgMemberStatus.ACTIVE,
            "isAdmin": is_admin,
            "isBillingManager": is_billing_manager,
            "invitedByUserId": user_id if by_themselves else None,
        }
    )
    if by_themselves:
        await tx.auditlog.create(
            data={
                "organizationId": ws.orgId,
                "teamId": ws.id,
                "actorUserId": user_id,
                "entityType": "Team",
                "entityId": ws.id,
                "action": "TEAM_JOINED_BY_ORGANIZATION_ADMIN",
            }
        )


async def _team_member_ids(client: Prisma, ws_id: str) -> list[str]:
    """Everyone with a membership row in the team, whatever its status."""
    return [
        m.userId for m in await client.teammember.find_many(where={"teamId": ws_id})
    ]


async def _lock_team(client: Prisma, ws_id: str) -> None:
    await lock_live_team_scope(client, ws_id)
    await execute_raw_with_schema(
        'UPDATE {schema_prefix}"Team" SET "updatedAt" = "updatedAt" ' 'WHERE "id" = $1',
        ws_id,
        client=client,
    )


async def start_team_member_removal(
    ws_id: str,
    user_id: str,
    org_id: str | None,
    default_refusal: Callable[[str, bool], str],
    requesting_user_id: str,
    require_manage_permission: bool,
    last_admin_message: str,
) -> str:
    """Check the member may leave the team, and suspend their membership of
    it, so nothing new of theirs is made there while their part of it is
    cleared (`member_removal.py`). Returns the team's organization.

    *default_refusal* gives the message refusing the organization's default
    team, which nobody leaves on its own (given its name, and whether the
    organization is personal)."""
    team = await prisma.team.find_unique(where={"id": ws_id})
    if team is None or team.archivedAt is not None:
        raise NotFoundError(f"Workspace {ws_id} not found")
    if org_id is not None and team.orgId != org_id:
        raise NotFoundError(f"Workspace {ws_id} not found")
    async with prisma.tx(timeout=TRANSACTION_TIMEOUT) as tx:
        if require_manage_permission:
            await _lock_team_manager(
                tx,
                team.orgId,
                ws_id,
                requesting_user_id,
                TeamAction.MANAGE_MEMBERS,
                [user_id],
            )
        else:
            if (
                await lock_live_org_permission_scope(
                    tx,
                    requesting_user_id,
                    team.orgId,
                    OrgAction.VIEW_RESOURCES,
                    [user_id],
                )
                is None
            ):
                raise NotAuthorizedError("Workspace access was revoked")
            await _lock_team(tx, ws_id)
        current_team = await tx.team.find_unique(where={"id": ws_id})
        if current_team is None or current_team.archivedAt is not None:
            raise NotFoundError(f"Workspace {ws_id} not found")
        if current_team.isDefault:
            is_personal = await general_team.is_personal_org(tx, current_team.orgId)
            raise ValueError(default_refusal(current_team.name, is_personal))
        member = await tx.teammember.find_unique(
            where={"teamId_userId": {"teamId": ws_id, "userId": user_id}},
            include={"User": True},
        )
        if member is None or member.status != "ACTIVE":
            raise NotFoundError(f"Workspace membership for {user_id} not found")
        await _assert_not_last_admin(tx, ws_id, member, last_admin_message)
        await tx.teammember.update(
            where={"teamId_userId": {"teamId": ws_id, "userId": user_id}},
            data={"status": OrgMemberStatus.SUSPENDED},
        )
    return team.orgId


async def finalize_team_member_removal(
    ws_id: str,
    user_id: str,
    org_id: str,
    requesting_user_id: str,
    require_manage_permission: bool,
) -> None:
    """End the suspended membership once nothing of theirs is left in the
    team: their invitations are revoked, and their keys for the team go."""
    async with prisma.tx(timeout=TRANSACTION_TIMEOUT) as tx:
        if require_manage_permission:
            await _lock_team_manager(
                tx,
                org_id,
                ws_id,
                requesting_user_id,
                TeamAction.MANAGE_MEMBERS,
                [user_id],
            )
        else:
            if (
                await lock_live_org_permission_scope(
                    tx,
                    requesting_user_id,
                    org_id,
                    OrgAction.VIEW_RESOURCES,
                    [user_id],
                )
                is None
            ):
                raise NotAuthorizedError("Workspace access was revoked")
            await _lock_team(tx, ws_id)
        member = await tx.teammember.find_unique(
            where={"teamId_userId": {"teamId": ws_id, "userId": user_id}}
        )
        if member is None or member.status != "SUSPENDED":
            raise NotFoundError(f"Workspace membership for {user_id} not found")
        await assert_no_owned_resources(tx, org_id, user_id, ws_id)
        await tx.teaminvite.update_many(
            where={
                "teamId": ws_id,
                "targetUserId": user_id,
                "acceptedAt": None,
                "revokedAt": None,
            },
            data={"revokedAt": datetime.now(timezone.utc)},
        )
        await tx.teammember.delete(
            where={"teamId_userId": {"teamId": ws_id, "userId": user_id}}
        )
        await revoke_api_keys(tx, {"userId": user_id, "teamIdRestriction": ws_id})


async def restore_team_member(
    ws_id: str, org_id: str, user_id: str, requesting_user_id: str
) -> None:
    """Give back a team membership whose removal failed part-way, unless the
    organization went meanwhile."""
    async with prisma.tx(timeout=TRANSACTION_TIMEOUT) as tx:
        await lock_live_org_membership_scopes(tx, org_id, [requesting_user_id, user_id])
        org = await tx.organization.find_first(where={"id": org_id, "deletedAt": None})
        if org is not None:
            await tx.teammember.update_many(
                where={
                    "teamId": ws_id,
                    "userId": user_id,
                    "status": OrgMemberStatus.SUSPENDED,
                },
                data={"status": OrgMemberStatus.ACTIVE},
            )


async def list_team_members(ws_id: str) -> list[TeamMemberResponse]:
    """List all active members of a workspace."""
    members = await prisma.teammember.find_many(
        where={"teamId": ws_id, "status": OrgMemberStatus.ACTIVE},
        include={"User": True},
    )
    return [TeamMemberResponse.from_db(m) for m in members]


async def is_member_of_team(ws_id: str, user_id: str) -> bool:
    """Return True if the user is an active member of the workspace."""
    member = await prisma.teammember.find_unique(
        where={"teamId_userId": {"teamId": ws_id, "userId": user_id}}
    )
    return bool(member and member.status == "ACTIVE")


async def is_admin_of_team(ws_id: str, user_id: str) -> bool:
    """Return True if the user is an active admin of the workspace."""
    member = await prisma.teammember.find_unique(
        where={"teamId_userId": {"teamId": ws_id, "userId": user_id}}
    )
    return bool(member and member.isAdmin and member.status == "ACTIVE")


async def add_team_member(
    ws_id: str,
    user_id: str,
    org_id: str,
    is_admin: bool = False,
    is_billing_manager: bool = False,
    invited_by: str | None = None,
) -> TeamMemberResponse:
    """Add a member to a workspace. Must be an org member, workspace must belong to org."""
    already_member = ConflictError(
        f"User {user_id} is already a member of workspace {ws_id}"
    )
    try:
        async with prisma.tx(timeout=TRANSACTION_TIMEOUT) as tx:
            if invited_by is not None:
                await _lock_team_manager(
                    tx,
                    org_id,
                    ws_id,
                    invited_by,
                    TeamAction.MANAGE_MEMBERS,
                    [user_id],
                )
            else:
                await lock_org_membership(tx, org_id, user_id)
                await _lock_team(tx, ws_id)
            ws = await tx.team.find_unique(where={"id": ws_id})
            if ws is None or ws.archivedAt is not None or ws.orgId != org_id:
                raise ValueError(f"Workspace {ws_id} does not belong to org {org_id}")
            if ws.isDefault:
                is_personal = await general_team.is_personal_org(tx, ws.orgId)
                raise ValueError(general_team.add_refusal(ws.name, is_personal))
            org_member = await tx.orgmember.find_unique(
                where={"orgId_userId": {"orgId": org_id, "userId": user_id}}
            )
            if org_member is None or org_member.status != "ACTIVE":
                raise ValueError(
                    f"User {user_id} is not an active member of the organization"
                )
            existing = await tx.teammember.find_unique(
                where={"teamId_userId": {"teamId": ws_id, "userId": user_id}}
            )
            if existing:
                raise already_member
            member = await tx.teammember.create(
                data={
                    "teamId": ws_id,
                    "userId": user_id,
                    "isAdmin": is_admin,
                    "isBillingManager": is_billing_manager,
                    "status": OrgMemberStatus.ACTIVE,
                    "invitedByUserId": invited_by,
                },
                include={"User": True},
            )
    except UniqueViolationError as e:
        # Lost a race with a concurrent add of the same user.
        raise already_member from e
    return TeamMemberResponse.from_db(member)


async def update_team_member(
    ws_id: str,
    user_id: str,
    is_admin: bool | None,
    is_billing_manager: bool | None,
    *,
    org_id: str | None = None,
    requesting_user_id: str | None = None,
) -> TeamMemberResponse:
    """Update a workspace member's role flags."""
    update_data: TeamMemberUpdateInput = {}
    if is_admin is not None:
        update_data["isAdmin"] = is_admin
    if is_billing_manager is not None:
        update_data["isBillingManager"] = is_billing_manager

    team = await prisma.team.find_unique(where={"id": ws_id})
    if team is None or team.archivedAt is not None:
        raise NotFoundError(f"Workspace {ws_id} not found")
    async with prisma.tx(timeout=TRANSACTION_TIMEOUT) as tx:
        effective_org_id = org_id or team.orgId
        if requesting_user_id is not None:
            await _lock_team_manager(
                tx,
                effective_org_id,
                ws_id,
                requesting_user_id,
                TeamAction.MANAGE_MEMBERS,
                [user_id],
            )
        else:
            await lock_org_membership(tx, effective_org_id, user_id)
            await _lock_team(tx, ws_id)
        current_team = await tx.team.find_unique(where={"id": ws_id})
        if (
            current_team is None
            or current_team.archivedAt is not None
            or current_team.orgId != effective_org_id
        ):
            raise NotFoundError(f"Workspace {ws_id} not found")
        if current_team.isDefault:
            is_personal = await general_team.is_personal_org(tx, current_team.orgId)
            raise ValueError(general_team.roles_refusal(current_team.name, is_personal))
        member = await tx.teammember.find_unique(
            where={"teamId_userId": {"teamId": ws_id, "userId": user_id}},
            include={"User": True},
        )
        if member is None or member.status != "ACTIVE":
            raise NotFoundError(f"Workspace membership for {user_id} not found")
        if is_admin is False:
            await _assert_not_last_admin(
                tx,
                ws_id,
                member,
                "Cannot demote the team's last admin. "
                "Promote another member to admin first.",
            )
        if update_data:
            updated = await tx.teammember.update(
                where={"teamId_userId": {"teamId": ws_id, "userId": user_id}},
                data=update_data,
                include={"User": True},
            )
            if updated is None:
                raise NotFoundError(f"Workspace membership for {user_id} not found")
            member = updated

    return TeamMemberResponse.from_db(member)


async def _count_active_admins(tx: Prisma, ws_id: str) -> int:
    return await tx.teammember.count(
        where={"teamId": ws_id, "isAdmin": True, "status": "ACTIVE"}
    )


async def _assert_not_last_admin(
    tx: Prisma, ws_id: str, member: TeamMember | None, message: str
) -> None:
    """Raise ValueError (400) if ``member`` is the workspace's only active admin.

    Call in the same transaction as the write, after taking the live org
    membership locks (``_lock_team_manager``, ``lock_live_org_permission_scope``
    or ``lock_org_membership``): they hold the org's exclusive tenancy lock, so
    concurrent leave, remove and demote calls count admins one at a time.
    """
    if member is None or not member.isAdmin or member.status != "ACTIVE":
        return
    if await _count_active_admins(tx, ws_id) <= 1:
        raise ValueError(message)
