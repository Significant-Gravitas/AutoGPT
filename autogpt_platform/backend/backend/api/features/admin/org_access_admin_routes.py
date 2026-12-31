"""Admin endpoints that turn organizations on or off for one account, or for
one team organization whoever owns it."""

from autogpt_libs.auth import User, requires_admin_user
from fastapi import APIRouter, HTTPException, Query, Security
from pydantic import BaseModel, Field

from backend.data.org_access import (
    OrgAccessGrantPage,
    OrgAccessStatus,
    find_user_id_by_email,
    get_org_access_status,
    grant_org_access,
    list_org_access_grants,
    revoke_org_access,
)
from backend.data.org_access_take_back import (
    OrgAccessTakenBack,
    take_back_org_access,
)
from backend.data.organization_access import (
    OrganizationAccessStatus,
    get_organization_access_status,
    set_organization_access,
)
from backend.util.models import MAX_PAGE
from backend.util.text_limits import MAX_ID_LENGTH

router = APIRouter(
    prefix="/admin/org-access",
    dependencies=[Security(requires_admin_user)],
)
# The writes record the admin the token is for (``admin.user_id``), never the
# account an admin acts as with X-Act-As-User-Id.


class EnableOrgAccessRequest(BaseModel):
    note: str | None = Field(
        default=None,
        max_length=500,
        description="Why the account gets organizations, e.g. the plan or trial.",
    )


class EnableOrgAccessByEmailRequest(EnableOrgAccessRequest):
    email: str = Field(min_length=3, max_length=320)


class EnableOrganizationAccessRequest(BaseModel):
    note: str | None = Field(
        default=None,
        max_length=500,
        description="Why the organization is switched on, e.g. the plan or invoice.",
    )


class TakeBackOrgAccessRequest(BaseModel):
    org_id: str = Field(
        max_length=MAX_ID_LENGTH,
        description="The organization whose setup is taken back: the one that doesn't "
        "keep the access on.",
    )


@router.get("", summary="List organization access")
async def list_org_access(
    search: str | None = Query(default=None, max_length=320),
    page: int = Query(default=1, ge=1, le=MAX_PAGE),
    page_size: int = Query(default=50, ge=1, le=200),
    without_plan: bool = Query(
        default=False,
        description=(
            "Only accounts that own no organization with a plan, and that no "
            "customer's setup waits for."
        ),
    ),
) -> OrgAccessGrantPage:
    """Accounts an admin has given organizations, newest first, with the team
    organizations each owns and whether those have a plan. Admin-only."""
    return await list_org_access_grants(
        search, page, page_size, without_plan=without_plan
    )


@router.get("/users/{user_id}", summary="Get organization access")
async def get_org_access(user_id: str) -> OrgAccessStatus:
    """Whether an account has organizations, and through which grant, with the
    team organizations it owns now. Admin-only."""
    return await get_org_access_status(user_id)


@router.put("/users/{user_id}", summary="Enable organization access")
async def enable_org_access(
    user_id: str,
    request: EnableOrgAccessRequest,
    admin: User = Security(requires_admin_user),
) -> OrgAccessStatus:
    """Give an account organizations, and switch on the team organizations it
    owns now: they pass organizations on to their members and invitees, whoever
    owns them later. Admin-only."""
    return await grant_org_access(user_id, admin.user_id, request.note)


@router.post("/by-email", summary="Enable organization access by email")
async def enable_org_access_by_email(
    request: EnableOrgAccessByEmailRequest,
    admin: User = Security(requires_admin_user),
) -> OrgAccessStatus:
    """Same as enabling by id, for an account found by its sign-in email."""
    user_id = await find_user_id_by_email(request.email)
    if user_id is None:
        raise HTTPException(status_code=404, detail="No account uses that email")
    return await grant_org_access(user_id, admin.user_id, request.note)


@router.delete("/users/{user_id}", summary="Disable organization access")
async def disable_org_access(
    user_id: str,
    admin: User = Security(requires_admin_user),
) -> OrgAccessStatus:
    """Take an account's organizations away, and switch off the team
    organizations it owns now. Those it only belongs to, or has handed to
    someone else, stay on. Memberships and data are kept. Admin-only."""
    return await revoke_org_access(user_id, admin.user_id)


@router.post(
    "/users/{user_id}/take-back",
    summary="Disable organization access if nothing else needs it",
)
async def take_back_access(
    user_id: str,
    request: TakeBackOrgAccessRequest,
    admin: User = Security(requires_admin_user),
) -> OrgAccessTakenBack:
    """Take away the organizations a customer's setup gave an account, as disabling
    them does, unless something else needs them; then nothing changes and the answer
    says what does. Admin-only."""
    return await take_back_org_access(user_id, request.org_id, admin.user_id)


@router.get("/orgs/{org_id}", summary="Get a team organization's access")
async def get_organization_access(org_id: str) -> OrganizationAccessStatus:
    """Whether a team organization passes organizations on to its members and
    invitees, and who switched it on. Admin-only."""
    return await get_organization_access_status(org_id)


@router.put("/orgs/{org_id}", summary="Enable a team organization's access")
async def enable_organization_access(
    org_id: str,
    request: EnableOrganizationAccessRequest,
    admin: User = Security(requires_admin_user),
) -> OrganizationAccessStatus:
    """Let a team organization's members and invitees use organizations,
    whoever owns it. An organization already on keeps its note. Admin-only."""
    return await set_organization_access(org_id, admin.user_id, True, request.note)


@router.delete("/orgs/{org_id}", summary="Disable a team organization's access")
async def disable_organization_access(
    org_id: str,
    admin: User = Security(requires_admin_user),
) -> OrganizationAccessStatus:
    """Take organizations away from a team organization's members and invitees,
    whoever owns it; accounts with access of their own keep it. Memberships and
    data are kept. Admin-only."""
    return await set_organization_access(org_id, admin.user_id, False, None)
