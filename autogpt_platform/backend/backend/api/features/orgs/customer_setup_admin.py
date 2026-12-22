"""What an admin does with customers' setups: save one, see those waiting,
change one, cancel one. ``backend.data.org_customer_setup`` says what a setup
is, and ``customer_setup`` how it reaches the customer."""

import logging
from datetime import datetime, timezone
from typing import Literal

from prisma.errors import UniqueViolationError
from prisma.models import OrgCustomerSetup, OrgMember, User
from pydantic import BaseModel, Field, field_validator

from backend.copilot.rate_limit import SubscriptionTier
from backend.data.db import transaction
from backend.data.org_access import (
    find_user_id_by_email,
    forget_org_access_best_effort,
    remove_grant,
)
from backend.data.org_customer_setup import CustomerSetupTerms, audit, has_ended
from backend.data.org_plan import plan_from_row
from backend.data.org_plan_summary import OrgPlanSummary, org_plan_summary
from backend.data.organization_access import lock_account_orgs
from backend.data.user import get_user_email_verification
from backend.util.exceptions import ConflictError, NotFoundError
from backend.util.text_limits import MAX_EMAIL_LENGTH

from .customer_setup import AppliedSetup, apply_customer_setup
from .model import one_email_address

logger = logging.getLogger(__name__)

# What a waiting setup waits for: the person to sign up; to prove the address
# is theirs; to sign in; or to create their organization. An ended one waits
# for an admin.
SetupState = Literal[
    "no_account", "email_not_verified", "next_sign_in", "organization", "ended"
]
MAX_LISTED = 200


class NewCustomerSetup(CustomerSetupTerms):
    email: str = Field(min_length=3, max_length=MAX_EMAIL_LENGTH)

    @field_validator("email")
    @classmethod
    def _normalize_email(cls, email: str) -> str:
        return one_email_address(email)


class PendingCustomerSetup(BaseModel):
    id: str
    email: str
    state: SetupState
    tier: SubscriptionTier
    seats: int
    ends_at: datetime | None
    note: str | None
    credits: int | None
    credit_reference: str | None
    organization_name: str | None
    created_at: datetime


class CustomerSetupResult(BaseModel):
    """Exactly one of the two: where the setup went, or the setup that waits."""

    organization: OrgPlanSummary | None = None
    organization_created: bool = False
    pending: PendingCustomerSetup | None = None


async def set_up_customer(
    admin_user_id: str, request: NewCustomerSetup
) -> CustomerSetupResult:
    """Save a setup for *request.email*, and apply it at once as far as the
    account allows.

    Raises:
        ConflictError: one already waits for that address, or the account's
            own organizations leave it unclear where this one goes.
        ValueError: the last day has passed, or several accounts match.
    """
    _refuse_a_past_end(request)
    user_id = await find_user_id_by_email(request.email)
    if user_id is not None:
        await _refuse_if_unclear(user_id, request.organization_name)
    try:
        async with transaction() as tx:
            setup = await OrgCustomerSetup.prisma(tx).create(
                data={
                    **request.columns(),
                    "email": request.email,
                    "setByUserId": admin_user_id,
                }
            )
            await audit(tx, admin_user_id, setup.id, "create", _audited(request))
    except UniqueViolationError as error:
        raise ConflictError(
            f"A setup for {request.email} is already waiting. Change that one instead."
        ) from error
    return await _applied_or_pending(setup.id, user_id)


async def change_setup(
    setup_id: str, admin_user_id: str, terms: CustomerSetupTerms
) -> CustomerSetupResult:
    """Replace what a waiting setup gives, and apply it if that now can be."""
    _refuse_a_past_end(terms)
    setup = await _waiting(setup_id)
    user_id = setup.claimedByUserId or await find_user_id_by_email(setup.email)
    if user_id is not None:
        await _refuse_if_unclear(user_id, terms.organization_name)
    async with transaction() as tx:
        changed = await OrgCustomerSetup.prisma(tx).update_many(
            where={"id": setup_id},
            data={**terms.columns(), "setByUserId": admin_user_id},
        )
        if changed != 1:
            raise NotFoundError(_GONE)
        await audit(tx, admin_user_id, setup_id, "change", _audited(terms))
    return await _applied_or_pending(setup_id, user_id)


async def cancel_setup(setup_id: str, admin_user_id: str) -> None:
    """Remove a waiting setup, and the organization access it gave, so nobody
    is left able to create an organization that has no plan."""
    setup = await _waiting(setup_id)
    user_id = setup.claimedByUserId
    async with transaction() as tx:
        if user_id is not None:
            await lock_account_orgs(tx, user_id)
        # As it was read: one claimed or applied since keeps what it gave.
        canceled = await OrgCustomerSetup.prisma(tx).delete_many(
            where={"id": setup_id, "claimedByUserId": user_id}
        )
        if canceled != 1:
            raise ConflictError(
                "The customer signed in while this was being canceled. Reload "
                "to see where it stands."
            )
        if user_id is not None and setup.gaveAccess:
            await remove_grant(tx, user_id, admin_user_id)
        await audit(tx, admin_user_id, setup_id, "cancel")
    if user_id is not None:
        await forget_org_access_best_effort(user_id)


async def list_setups() -> list[PendingCustomerSetup]:
    """The setups waiting, newest first."""
    setups = await OrgCustomerSetup.prisma().find_many(
        order=[{"createdAt": "desc"}, {"id": "asc"}], take=MAX_LISTED
    )
    # An account's address keeps the case it signed up with.
    accounts = await User.prisma().find_many(
        where={
            "email": {"in": [setup.email for setup in setups], "mode": "insensitive"}
        }
    )
    ids = {account.email.lower(): account.id for account in accounts}
    return [await _pending(setup, ids.get(setup.email)) for setup in setups]


async def _applied_or_pending(
    setup_id: str, user_id: str | None
) -> CustomerSetupResult:
    applied: AppliedSetup | None = None
    if user_id is not None:
        try:
            applied = await apply_customer_setup(user_id)
        except Exception:
            # It is saved, and their next sign-in applies it.
            logger.exception(f"Customer setup {setup_id} saved but not applied yet")
    if applied is not None:
        return CustomerSetupResult(
            organization=await org_plan_summary(applied.org_id),
            organization_created=applied.created,
        )
    setup = await _waiting(setup_id)
    return CustomerSetupResult(pending=await _pending(setup, user_id))


async def _pending(
    setup: OrgCustomerSetup, user_id: str | None
) -> PendingCustomerSetup:
    return PendingCustomerSetup(
        id=setup.id,
        email=setup.email,
        state=await _state(setup, user_id),
        tier=SubscriptionTier(setup.planTier),
        seats=setup.seats,
        ends_at=setup.endsAt,
        note=setup.note,
        credits=setup.credits,
        credit_reference=setup.creditReference,
        organization_name=setup.organizationName,
        created_at=setup.createdAt,
    )


async def _state(setup: OrgCustomerSetup, user_id: str | None) -> SetupState:
    if has_ended(setup):
        return "ended"
    if setup.claimedByUserId is not None:
        return "organization"
    if user_id is None:
        return "no_account"
    if not await get_user_email_verification(user_id):
        return "email_not_verified"
    return "next_sign_in"


async def _refuse_if_unclear(user_id: str, name: str | None) -> None:
    """A setup goes on the one team organization the account owns without a
    plan, or on a new one. Refuse the cases where that isn't plainly what the
    admin means, rather than give paid value to the wrong organization."""
    memberships = await OrgMember.prisma().find_many(
        where={
            "userId": user_id,
            "isOwner": True,
            "status": "ACTIVE",
            "Org": {"isPersonal": False, "archivedAt": None, "deletedAt": None},
        },
        include={"Org": {"include": {"Subscription": True}}},
        order={"joinedAt": "asc"},
    )
    orgs = [member.Org for member in memberships if member.Org is not None]
    without = [org.name for org in orgs if plan_from_row(org.Subscription) is None]
    planned = [org.name for org in orgs if plan_from_row(org.Subscription)]
    if len(without) > 1:
        raise ConflictError(
            f"This account owns {len(without)} team organizations without a plan "
            f"({', '.join(without)}). Set the plan of the right one under Team plans."
        )
    if without or not planned:
        return
    if name is None:
        raise ConflictError(
            f"This account owns {', '.join(planned)}, which already has a plan. "
            "Change that plan under Team plans, or give an organization name to "
            "set up another one."
        )
    if name.lower() in {org.lower() for org in planned}:
        raise ConflictError(
            f"This account already owns {name}, with a plan. Change it under Team "
            "plans, or give another name."
        )


_GONE = "This setup isn't waiting any more: it was applied or canceled."


async def _waiting(setup_id: str) -> OrgCustomerSetup:
    setup = await OrgCustomerSetup.prisma().find_unique(where={"id": setup_id})
    if setup is None:
        raise NotFoundError(_GONE)
    return setup


def _refuse_a_past_end(terms: CustomerSetupTerms) -> None:
    if terms.ends_at is not None and terms.ends_at <= datetime.now(timezone.utc):
        raise ValueError("The plan's last day has already passed")


def _audited(terms: CustomerSetupTerms) -> dict[str, object]:
    return terms.model_dump(mode="json", include=set(CustomerSetupTerms.model_fields))
