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
from backend.data.setup_refusals import PrivateSetupConflictError
from backend.util.text_limits import MAX_ID_LENGTH

from .customer_setup_account import ExistingAccount

PlaceKind = Literal[
    "on_theirs",
    "on_a_new_one",
    "on_the_one_they_create",
    # The rest wait for an admin. The chosen organization has a plan now, or
    # isn't theirs any more; they have one of the new one's name; or nothing
    # was chosen and it could go on several.
    "organization_unavailable",
    "name_taken",
    "choice_needed",
]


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
    confirmed_account_id: str | None = Field(
        default=None,
        max_length=MAX_ID_LENGTH,
        description=(
            "The account that already uses the email, when the admin was asked "
            "and confirmed that it is the customer's."
        ),
    )


class OrganizationOption(BaseModel):
    id: str
    name: str


class SetupChoice(BaseModel):
    """What the admin has to settle before the setup is saved, one thing at a
    time. Either the email belongs to an account they haven't confirmed
    (``account``), and they save it again with ``confirmed_account_id``. Or the
    account created team organizations that have no plan, and the setup doesn't
    say it is for one of them: they save it again with the id of one of them, or
    with ``create_another``."""

    account: ExistingAccount | None = None
    without_plan: list[OrganizationOption] = []
    # What the setup called the organization, if anything.
    named: str | None = None


class Destination(BaseModel):
    """What the admin chose: one of the two, or neither."""

    organization_id: str | None = None
    organization_name: str | None = None

    @classmethod
    def of(cls, setup: OrgCustomerSetup) -> "Destination":
        return cls(
            organization_id=setup.organizationId,
            organization_name=setup.organizationName,
        )


class Place(BaseModel):
    """Where a setup goes now: on ``org``, on a new organization of the name it
    gives, or on the one they create; or why it waits for an admin."""

    kind: PlaceKind
    org: OwnedOrg | None = None


def place_of(orgs: list[OwnedOrg], chosen: Destination) -> Place:
    """The one decision of where a setup goes, among the organizations its
    account owns. A sign-in, an admin's save, the list of those waiting and the
    creation of an organization all ask it, so that none of them can use up a
    setup that another would leave to an admin."""
    fitting = [org for org in orgs if org.takes_a_setup]
    if chosen.organization_id is not None:
        found = [org for org in fitting if org.id == chosen.organization_id]
        if not found:
            return Place(kind="organization_unavailable")
        return Place(kind="on_theirs", org=found[0])
    if chosen.organization_name is not None:
        taken = any(same_name(org.name, chosen.organization_name) for org in orgs)
        return Place(kind="name_taken" if taken else "on_a_new_one")
    # It was saved before they had any.
    if len(fitting) > 1:
        return Place(kind="choice_needed")
    if fitting:
        return Place(kind="on_theirs", org=fitting[0])
    return Place(kind="on_the_one_they_create")


async def settle(
    user_id: str | None,
    request: ChangedCustomerSetup,
    instead_of: OrgCustomerSetup | None = None,
) -> Destination | SetupChoice:
    """What to save of where the setup goes (:func:`place_of`), or the choice
    the admin has to make first. A change *instead_of* a setup that leaves its
    place alone doesn't ask or refuse again what its save settled.

    Only an account that has proved the address, or claimed the setup, settles
    it: another's organizations may have nothing to do with the customer. The
    place is then left as the admin gave it, and decided when it is applied.

    Raises:
        PrivateSetupConflictError: the account can't have it where it asks."""
    asked = Destination(
        organization_id=request.organization_id,
        organization_name=request.organization_name,
    )
    is_unchanged = instead_of is not None and asked == Destination.of(instead_of)
    if is_unchanged and asked != Destination():
        return asked
    if user_id is None or not await _is_theirs(user_id, instead_of):
        if asked.organization_id is not None:
            raise PrivateSetupConflictError(_NOT_AVAILABLE, "organization_unavailable")
        return asked
    orgs = await owned_team_orgs(user_id)
    name = asked.organization_name
    of_that_name = [
        org for org in orgs if name is not None and same_name(org.name, name)
    ]
    place = place_of(orgs, _by_id_if_theirs(asked, of_that_name))
    if place.org is not None:
        return Destination(organization_id=place.org.id)
    if place.kind == "organization_unavailable":
        raise PrivateSetupConflictError(_NOT_AVAILABLE, "organization_unavailable")
    if place.kind == "name_taken":
        raise PrivateSetupConflictError(_already_theirs(of_that_name), "owns_that_name")
    # A new one, or one they create: is it plain that none of these is meant?
    without_plan = [org for org in orgs if org.takes_a_setup]
    is_chosen = place.kind == "on_a_new_one" and request.create_another
    if without_plan and not is_chosen:
        return SetupChoice(
            without_plan=[
                OrganizationOption(id=o.id, name=o.name) for o in without_plan
            ],
            named=name,
        )
    if place.kind == "on_the_one_they_create" and orgs and not is_unchanged:
        raise _only_others(orgs)
    return asked


async def _is_theirs(user_id: str, setup: OrgCustomerSetup | None) -> bool:
    if setup is not None and setup.claimedByUserId == user_id:
        return True
    return user_id in await accounts_with_proven_email([user_id])


def _by_id_if_theirs(asked: Destination, of_that_name: list[OwnedOrg]) -> Destination:
    """The name of the one organization they have that takes a setup means that
    one, not a new one."""
    free = [org for org in of_that_name if org.takes_a_setup]
    return Destination(organization_id=free[0].id) if len(free) == 1 else asked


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


_NOT_AVAILABLE = (
    "That organization can't take this setup any more: it has a plan now, or "
    "isn't theirs. Choose again."
)


def _already_theirs(called_that: list[OwnedOrg]) -> str:
    name = called_that[0].name
    with_plan = any(org.has_plan for org in called_that)
    what = "change" if with_plan else "set"
    return (
        f"This account already owns {name}{', with a plan' if with_plan else ''}. "
        f"Open its record to {what} its plan, or give another name."
    )


def _only_others(orgs: list[OwnedOrg]) -> PrivateSetupConflictError:
    planned = [org.name for org in orgs if org.has_plan]
    if planned:
        return PrivateSetupConflictError(
            f"This account owns {', '.join(planned)}, which already has a plan. "
            "Open its record to change that plan, or give an organization name to "
            "set up another one.",
            "owns_one_with_a_plan",
        )
    return PrivateSetupConflictError(
        f"This account owns {', '.join(org.name for org in orgs)}, which someone "
        "else created. Open its record to set its plan, or give an organization "
        "name to set up another one.",
        "owns_one_somebody_else_created",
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
