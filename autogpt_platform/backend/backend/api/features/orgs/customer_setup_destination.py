"""Where a customer's setup goes: on an organization of theirs that the admin
chose, on a new one, or on the one they create.

It is settled when an admin saves the setup, which keeps the chosen
organization's id or the new one's name, and is only checked when the setup is
applied: a setup whose place is gone waits for an admin, and never goes
somewhere else.
"""

from typing import Literal

from prisma import Prisma
from prisma.models import OrgCustomerSetup
from pydantic import BaseModel, Field

from backend.data.db import query_raw_with_schema
from backend.data.org_customer_setup import CustomerSetupTerms, same_name
from backend.data.proven_email import accounts_with_proven_email
from backend.util.exceptions import PrivateConflictError

# Why a setup can't go where it was meant to: the chosen organization has a
# plan now, or isn't theirs any more; or they have one of the new one's name.
Obstacle = Literal["organization_unavailable", "name_taken"]


class OwnedOrg(BaseModel):
    """A live team organization an account owns."""

    id: str
    owner_id: str
    name: str
    created_by_owner: bool
    # A canceled or ended one counts, and so does a tier this version of the
    # code doesn't know.
    has_plan: bool

    @property
    def takes_a_setup(self) -> bool:
        return self.created_by_owner and not self.has_plan


class ChangedCustomerSetup(CustomerSetupTerms):
    create_another: bool = Field(
        default=False,
        description=(
            "Create the named organization although the account already "
            "created another that has no plan: the admin was asked, and chose."
        ),
    )


class OrganizationOption(BaseModel):
    id: str
    name: str


class SetupChoice(BaseModel):
    """The account created team organizations that have no plan, and the setup
    doesn't say it is for one of them. The admin saves it again with the id of
    one of them, or with ``create_another``."""

    without_plan: list[OrganizationOption]
    # What the setup called the organization, if anything.
    named: str | None
    # Whether the account has shown the address is its own. Until it has, these
    # may be someone else's organizations.
    email_verified: bool


class Destination(BaseModel):
    organization_id: str | None = None
    organization_name: str | None = None


async def settle(
    user_id: str | None,
    request: ChangedCustomerSetup,
    instead_of: OrgCustomerSetup | None = None,
) -> Destination | SetupChoice:
    """Where the setup goes, or the choice the admin has to make first. A
    change *instead_of* a setup that leaves its place alone doesn't ask or
    refuse again what its save settled.

    Raises:
        PrivateConflictError: the account can't have it where it asks."""
    asked = Destination(
        organization_id=request.organization_id,
        organization_name=request.organization_name,
    )
    stays = instead_of is not None and asked == Destination(
        organization_id=instead_of.organizationId,
        organization_name=instead_of.organizationName,
    )
    if stays and asked != Destination():
        return asked
    orgs = await owned_team_orgs(user_id) if user_id is not None else []
    if asked.organization_id is not None:
        return _the_chosen(orgs, asked.organization_id)
    name = asked.organization_name
    fitting = [org for org in orgs if org.takes_a_setup]
    named = [org for org in orgs if name is not None and same_name(org.name, name)]
    meant = fitting if name is None else [org for org in named if org.takes_a_setup]
    verified = user_id in await accounts_with_proven_email([user_id] if user_id else [])
    account = "This account" if verified else _UNVERIFIED_ACCOUNT
    if len(meant) == 1:
        return Destination(organization_id=meant[0].id)
    if name is not None and named:
        raise PrivateConflictError(_already_theirs(account, named))
    if fitting and not (name is not None and request.create_another):
        options = [OrganizationOption(id=org.id, name=org.name) for org in fitting]
        return SetupChoice(without_plan=options, named=name, email_verified=verified)
    if name is None and orgs and not stays:
        raise PrivateConflictError(_only_others(account, orgs))
    return asked


def org_to_fill(orgs: list[OwnedOrg], setup: OrgCustomerSetup) -> OwnedOrg | None:
    """Which of its account's *orgs* the setup goes on. None when it is for a
    new one, or can't go on the one chosen (:func:`obstacle`). One that says
    neither was saved before they had any, and goes on the only one they
    created since that has no plan."""
    fitting = [org for org in orgs if org.takes_a_setup]
    if setup.organizationId is not None:
        fitting = [org for org in fitting if org.id == setup.organizationId]
    elif setup.organizationName is not None:
        return None
    return fitting[0] if len(fitting) == 1 else None


def obstacle(orgs: list[OwnedOrg], setup: OrgCustomerSetup) -> Obstacle | None:
    """What keeps the setup from going where it was meant to, among its
    account's *orgs*."""
    if setup.organizationId is not None:
        return None if org_to_fill(orgs, setup) else "organization_unavailable"
    name = setup.organizationName
    if name is not None and any(same_name(org.name, name) for org in orgs):
        return "name_taken"
    return None


async def owned_team_orgs(user_id: str, client: Prisma | None = None) -> list[OwnedOrg]:
    """The live team organizations *user_id* owns, oldest first."""
    return await owned_team_orgs_of([user_id], client=client)


async def owned_team_orgs_of(
    user_ids: list[str], client: Prisma | None = None
) -> list[OwnedOrg]:
    """:func:`owned_team_orgs` of several accounts, by ``owner_id``."""
    return await query_raw_with_schema(
        _OWNED_TEAM_ORGS, user_ids, model=OwnedOrg, client=client
    )


def _the_chosen(orgs: list[OwnedOrg], org_id: str) -> Destination:
    if not any(org.id == org_id and org.takes_a_setup for org in orgs):
        raise PrivateConflictError(
            "That organization can't take this setup any more: it has a plan now, "
            "or isn't theirs. Choose again."
        )
    return Destination(organization_id=org_id)


_UNVERIFIED_ACCOUNT = "This account, which hasn't verified the email,"


def _already_theirs(account: str, called_that: list[OwnedOrg]) -> str:
    name = called_that[0].name
    with_plan = any(org.has_plan for org in called_that)
    what = "Change it" if with_plan else "Set its plan"
    return (
        f"{account} already owns {name}{', with a plan' if with_plan else ''}. "
        f"{what} under Team plans, or give another name."
    )


def _only_others(account: str, orgs: list[OwnedOrg]) -> str:
    planned = [org.name for org in orgs if org.has_plan]
    if planned:
        return (
            f"{account} owns {', '.join(planned)}, which already has a plan. "
            "Change that plan under Team plans, or give an organization name to "
            "set up another one."
        )
    return (
        f"{account} owns {', '.join(org.name for org in orgs)}, which someone "
        "else created. Set its plan under Team plans, or give an organization "
        "name to set up another one."
    )


_OWNED_TEAM_ORGS = """
    SELECT o."id", owner."userId" AS owner_id, o."name",
        o."bootstrapUserId" IS NOT DISTINCT FROM owner."userId" AS created_by_owner,
        plan."planTier" IS NOT NULL AS has_plan
    FROM {schema_prefix}"Organization" o
    JOIN {schema_prefix}"OrgMember" owner ON owner."orgId" = o."id"
    LEFT JOIN {schema_prefix}"OrganizationSubscription" plan
        ON plan."organizationId" = o."id"
    WHERE owner."userId" = ANY($1::text[])
      AND owner."isOwner" = true
      AND owner."status" = 'ACTIVE'
      AND o."isPersonal" = false
      AND o."archivedAt" IS NULL
      AND o."deletedAt" IS NULL
    ORDER BY owner."joinedAt", o."id"
"""
