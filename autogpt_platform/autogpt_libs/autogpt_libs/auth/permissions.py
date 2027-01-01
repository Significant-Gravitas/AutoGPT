"""
Role-based permission checks for org-level and workspace-level actions.

Permission maps are pure data; check functions are pure functions operating
on a RequestContext -- no I/O, no database access.
"""

from enum import Enum

from .models import RequestContext


class OrgAction(str, Enum):
    DELETE_ORG = "DELETE_ORG"
    RENAME_ORG = "RENAME_ORG"
    MANAGE_MEMBERS = "MANAGE_MEMBERS"
    # List who is invited, to which role and to which teams, private ones
    # included, and until when. Sending an invitation, sending it again and
    # taking it back are MANAGE_MEMBERS.
    VIEW_INVITATIONS = "VIEW_INVITATIONS"
    MANAGE_WORKSPACES = "MANAGE_WORKSPACES"
    CREATE_WORKSPACES = "CREATE_WORKSPACES"
    MANAGE_BILLING = "MANAGE_BILLING"
    PUBLISH_TO_STORE = "PUBLISH_TO_STORE"
    TRANSFER_RESOURCES = "TRANSFER_RESOURCES"
    VIEW_ORG = "VIEW_ORG"
    VIEW_RESOURCES = "VIEW_RESOURCES"
    CREATE_RESOURCES = "CREATE_RESOURCES"
    EXECUTE_RESOURCES = "EXECUTE_RESOURCES"
    MANAGE_CREDENTIALS = "MANAGE_CREDENTIALS"
    SHARE_RESOURCES = "SHARE_RESOURCES"
    # Delete what the organization itself owns (OwnerType.ORG).
    DELETE_RESOURCES = "DELETE_RESOURCES"
    # Add or remove the organization's own connections, which every member
    # may use; MANAGE_CREDENTIALS is a member's own.
    MANAGE_ORG_CREDENTIALS = "MANAGE_ORG_CREDENTIALS"
    # Every member's charges to the organization's credits, and their totals by
    # team and person. A member without it sees their own charges, and a team's
    # admin those of their team (TeamAction.VIEW_SPEND).
    VIEW_SPEND = "VIEW_SPEND"
    # What each of those charges was for: its workflow, steps and run.
    VIEW_CHARGE_DETAILS = "VIEW_CHARGE_DETAILS"


class TeamAction(str, Enum):
    MANAGE_MEMBERS = "MANAGE_MEMBERS"
    MANAGE_SETTINGS = "MANAGE_SETTINGS"
    MANAGE_CREDENTIALS = "MANAGE_CREDENTIALS"
    # The charges for work in the team, everyone's, and their totals.
    VIEW_SPEND = "VIEW_SPEND"
    # What each of those charges was for: its workflow, steps and run.
    VIEW_CHARGE_DETAILS = "VIEW_CHARGE_DETAILS"
    CREATE_AGENTS = "CREATE_AGENTS"
    USE_CREDENTIALS = "USE_CREDENTIALS"
    VIEW_EXECUTIONS = "VIEW_EXECUTIONS"
    VIEW_AGENTS = "VIEW_AGENTS"
    EXECUTE_AGENTS = "EXECUTE_AGENTS"
    PUBLISH_AGENTS = "PUBLISH_AGENTS"
    DELETE_AGENTS = "DELETE_AGENTS"


class TeamAccess(str, Enum):
    """What a person may do with one team of their organization."""

    MEMBER = "member"
    VIEW = "view"  # looking at a team they aren't in; acting there takes joining


def team_access(
    *,
    is_org_owner: bool,
    is_org_admin: bool,
    org_is_personal: bool | None,
    team_is_live: bool,
    team_is_open: bool,
    is_active_team_member: bool,
) -> TeamAccess | None:
    """MEMBER for an active member of a live team. VIEW for someone in a team
    organization who isn't in the team and may look at its workflows, but not
    act on them: its owner and admins on any team, and anyone else in the
    organization on an OPEN team. None for anyone else, and for an archived
    team.

    ``org_is_personal is False``, not falsy: a caller that didn't read the
    fact (None) never makes a viewer, and a personal organization has none.
    """
    if not team_is_live:
        return None
    if is_active_team_member:
        return TeamAccess.MEMBER
    if org_is_personal is not False:
        return None
    if is_org_owner or is_org_admin or team_is_open:
        return TeamAccess.VIEW
    return None


# Org permission map: action -> set of roles that are allowed.
# Roles checked via RequestContext boolean flags.
# "member" is every active org member, whatever other role they hold.
_ORG_PERMISSIONS: dict[OrgAction, set[str]] = {
    OrgAction.DELETE_ORG: {"owner"},
    OrgAction.RENAME_ORG: {"owner", "admin"},
    OrgAction.MANAGE_MEMBERS: {"owner", "admin"},
    OrgAction.VIEW_INVITATIONS: {"owner", "admin", "billing_manager"},
    OrgAction.MANAGE_WORKSPACES: {"owner", "admin"},
    OrgAction.CREATE_WORKSPACES: {"owner", "admin"},
    OrgAction.MANAGE_BILLING: {"owner", "billing_manager"},
    OrgAction.PUBLISH_TO_STORE: {"member"},
    OrgAction.TRANSFER_RESOURCES: {"owner", "admin"},
    OrgAction.VIEW_ORG: {"member"},
    OrgAction.VIEW_RESOURCES: {"member"},
    OrgAction.CREATE_RESOURCES: {"member"},
    OrgAction.EXECUTE_RESOURCES: {"member"},
    OrgAction.MANAGE_CREDENTIALS: {"member"},
    OrgAction.SHARE_RESOURCES: {"member"},
    OrgAction.DELETE_RESOURCES: {"owner", "admin"},
    OrgAction.MANAGE_ORG_CREDENTIALS: {"owner", "admin"},
    OrgAction.VIEW_SPEND: {"owner", "admin", "billing_manager"},
    OrgAction.VIEW_CHARGE_DETAILS: {"owner", "admin"},
}

# Workspace permission map: action -> set of roles that are allowed.
# "team_member" is every member of the team, whatever other role they hold.
# "team_viewer" looks at a team they aren't in (`RequestContext.team_view_only`,
# `team_access`): they may see its workflows, nothing more.
_TEAM_PERMISSIONS: dict[TeamAction, set[str]] = {
    TeamAction.MANAGE_MEMBERS: {"team_admin"},
    TeamAction.MANAGE_SETTINGS: {"team_admin"},
    TeamAction.MANAGE_CREDENTIALS: {"team_admin"},
    TeamAction.VIEW_SPEND: {"team_admin", "team_billing_manager"},
    TeamAction.VIEW_CHARGE_DETAILS: {"team_admin"},
    TeamAction.CREATE_AGENTS: {"team_admin", "team_member"},
    TeamAction.USE_CREDENTIALS: {"team_admin", "team_member"},
    TeamAction.VIEW_EXECUTIONS: {"team_admin", "team_member"},
    TeamAction.VIEW_AGENTS: {"team_admin", "team_member", "team_viewer"},
    TeamAction.EXECUTE_AGENTS: {"team_admin", "team_member"},
    TeamAction.PUBLISH_AGENTS: {"team_admin", "team_member"},
    TeamAction.DELETE_AGENTS: {"team_admin"},
}


def _get_org_roles(ctx: RequestContext) -> set[str]:
    """Derive the set of org-level role tags from a RequestContext."""
    # Every member gets "member": owner, admin and billing manager each add to
    # what a plain member can do, and take nothing away from it.
    roles: set[str] = {"member"}
    if ctx.is_org_owner:
        roles.add("owner")
    if ctx.is_org_admin:
        roles.add("admin")
    if ctx.is_org_billing_manager:
        roles.add("billing_manager")
    return roles


def _get_team_roles(ctx: RequestContext) -> set[str]:
    """Derive the set of workspace-level role tags from a RequestContext."""
    # A team they only view: no member role, whatever the flags say.
    if ctx.team_view_only:
        return {"team_viewer"}
    roles: set[str] = set()
    if ctx.is_team_admin:
        roles.add("team_admin")
    if ctx.is_team_billing_manager:
        roles.add("team_billing_manager")
    # Every member of the team gets team_member: its admins and billing
    # managers add to what a plain member can do.
    if ctx.team_id is not None:
        roles.add("team_member")
    return roles


def check_org_permission(ctx: RequestContext, action: OrgAction) -> bool:
    """Return True if the RequestContext grants the given org-level action."""
    allowed_roles = _ORG_PERMISSIONS.get(action, set())
    return bool(_get_org_roles(ctx) & allowed_roles)


def check_team_permission(ctx: RequestContext, action: TeamAction) -> bool:
    """Return True if the RequestContext grants the given workspace-level action."""
    if ctx.team_id is None:
        return False
    allowed_roles = _TEAM_PERMISSIONS.get(action, set())
    return bool(_get_team_roles(ctx) & allowed_roles)
