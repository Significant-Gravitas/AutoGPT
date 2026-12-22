"""What an admin does with customers' setups: save one, see those waiting,
change one, cancel one. ``backend.data.org_customer_setup`` says what a setup
is, and ``customer_setup`` how it reaches the customer."""

import asyncio
import logging
from datetime import datetime
from typing import Literal

import prisma.types
from prisma.errors import UniqueViolationError
from prisma.models import OrgCustomerSetup
from pydantic import BaseModel, Field, field_validator

from backend.copilot.rate_limit import SubscriptionTier
from backend.data.db import transaction
from backend.data.org_access import (
    forget_org_access_best_effort,
    remove_grant,
)
from backend.data.org_customer_setup import (
    CustomerSetupTerms,
    applied_setup,
    audit,
    has_ended,
    same_name,
)
from backend.data.org_plan import end_has_passed
from backend.data.org_plan_summary import OrgPlanSummary, org_plan_summary
from backend.data.organization_access import lock_account_orgs
from backend.data.proven_email import (
    accounts_signing_in_with,
    accounts_with_proven_email,
)
from backend.data.user import is_user_refused
from backend.util.exceptions import ConflictError, NotFoundError, PrivateConflictError
from backend.util.text_limits import MAX_EMAIL_LENGTH

from .customer_setup import (
    OwnedOrg,
    apply_customer_setup,
    name_is_taken,
    org_to_fill,
    owned_team_orgs,
)
from .model import one_email_address

logger = logging.getLogger(__name__)

# What a waiting setup waits for: the person to sign up; to prove the address
# is theirs; to sign in; or to create their organization. An ended one, one for
# an account that is closed or banned, and one naming an organization they have
# already that it can't go on, wait for an admin.
SetupState = Literal[
    "no_account",
    "email_not_verified",
    "next_sign_in",
    "organization",
    "account_unavailable",
    "name_taken",
    "ended",
]


class ChangedCustomerSetup(CustomerSetupTerms):
    create_another: bool = Field(
        default=False,
        description=(
            "Create the named organization although the account already "
            "created another that has no plan: the admin was asked, and chose."
        ),
    )


class NewCustomerSetup(ChangedCustomerSetup):
    email: str = Field(min_length=3, max_length=MAX_EMAIL_LENGTH)

    @field_validator("email")
    @classmethod
    def _normalize_email(cls, email: str) -> str:
        email = email.strip()
        # Sign-up takes no other characters, so it would wait forever, and a
        # pasted invisible or look-alike one can't be seen on the page.
        if not (email.isascii() and email.isprintable()):
            raise ValueError(
                "email has a character that isn't a plain letter, digit or "
                "symbol. Type it instead of pasting it"
            )
        return one_email_address(email)


class PendingCustomerSetup(BaseModel):
    id: str
    email: str
    state: SetupState
    # None for a tier this server doesn't know, saved by a newer one.
    tier: SubscriptionTier | None
    seats: int
    ends_at: datetime | None
    note: str | None
    credits: int | None
    credit_reference: str | None
    organization_name: str | None
    created_at: datetime


class PendingCustomerSetupPage(BaseModel):
    setups: list[PendingCustomerSetup]
    total: int
    page: int
    page_size: int


class SetupChoice(BaseModel):
    """The account created team organizations that have no plan, and the setup
    doesn't say it is for one of them. The admin saves it again, naming one of
    them, or with ``create_another``."""

    without_plan: list[str]
    # What the setup called the organization, if anything.
    named: str | None


class CustomerSetupResult(BaseModel):
    """Exactly one of: where the setup went, the setup that waits, or the
    choice to make first, with nothing saved."""

    organization: OrgPlanSummary | None = None
    organization_created: bool = False
    credits_skipped: bool = Field(
        default=False,
        description="The organization had this payment reference's credits already.",
    )
    pending: PendingCustomerSetup | None = None
    choice: SetupChoice | None = None


async def set_up_customer(
    admin_user_id: str, request: NewCustomerSetup
) -> CustomerSetupResult:
    """Save a setup for *request.email*, and apply it at once as far as the
    account allows, unless the admin has to choose an organization first.

    Raises:
        ConflictError: one already waits for that address, or the account's
            own organizations leave it unclear where this one goes.
        ValueError: the last day has passed.
    """
    _refuse_a_past_end(request)
    user_id = (await accounts_signing_in_with([request.email])).get(request.email)
    if user_id is not None and (choice := await _choice_to_make(user_id, request)):
        return CustomerSetupResult(choice=choice)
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
            "A setup for this address is already waiting. Change that one instead."
        ) from error
    return await _applied_or_pending(setup.id, user_id)


async def change_setup(
    setup_id: str, admin_user_id: str, terms: ChangedCustomerSetup
) -> CustomerSetupResult:
    """Replace what a waiting setup gives, and apply it if that now can be."""
    _refuse_a_past_end(terms)
    setup = await _waiting(setup_id)
    user_id = await _account_of(setup)
    if user_id is not None and (
        choice := await _choice_to_make(user_id, terms, instead_of=setup)
    ):
        return CustomerSetupResult(choice=choice)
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
        as_read: prisma.types.OrgCustomerSetupWhereInput = {
            "id": setup_id,
            "claimedByUserId": user_id,
        }
        current = await OrgCustomerSetup.prisma(tx).find_first(where=as_read)
        canceled = await OrgCustomerSetup.prisma(tx).delete_many(where=as_read)
        if current is None or canceled != 1:
            raise ConflictError(
                "The customer signed in while this was being canceled. Reload "
                "to see where it stands."
            )
        if user_id is not None and current.gaveAccess:
            await remove_grant(tx, user_id, admin_user_id)
        await audit(tx, admin_user_id, setup_id, "cancel")
    if user_id is not None:
        await forget_org_access_best_effort(user_id)


async def list_setups(page: int, page_size: int) -> PendingCustomerSetupPage:
    """The setups waiting, newest first."""
    setups = await OrgCustomerSetup.prisma().find_many(
        order=[{"createdAt": "desc"}, {"id": "asc"}],
        skip=(page - 1) * page_size,
        take=page_size,
    )
    return PendingCustomerSetupPage(
        setups=await _with_states(setups),
        total=await OrgCustomerSetup.prisma().count(),
        page=page,
        page_size=page_size,
    )


async def _applied_or_pending(
    setup_id: str, user_id: str | None
) -> CustomerSetupResult:
    """Apply what can be, then say where this setup stands: an account that
    claimed one before gets that one first, and another request may have
    applied this one."""
    if user_id is not None:
        try:
            await apply_customer_setup(user_id)
        except Exception:
            # It is saved, and their next sign-in applies it.
            logger.exception(f"Customer setup {setup_id} saved but not applied yet")
    setup = await OrgCustomerSetup.prisma().find_unique(where={"id": setup_id})
    if setup is not None:
        (pending,) = await _with_states([setup])
        return CustomerSetupResult(pending=pending)
    applied = await applied_setup(setup_id)
    if applied is None:
        raise NotFoundError(_GONE)
    return CustomerSetupResult(
        organization=await org_plan_summary(applied.org_id),
        organization_created=applied.created,
        credits_skipped=applied.credits_skipped,
    )


async def _with_states(setups: list[OrgCustomerSetup]) -> list[PendingCustomerSetup]:
    accounts = await accounts_signing_in_with([setup.email for setup in setups])
    owners = {
        setup.id: setup.claimedByUserId or accounts.get(setup.email) for setup in setups
    }
    user_ids = list({user_id for user_id in owners.values() if user_id is not None})
    proven = await accounts_with_proven_email(user_ids)
    refusals = await asyncio.gather(*(is_user_refused(user) for user in user_ids))
    refused = {user for user, is_refused in zip(user_ids, refusals) if is_refused}
    named = [setup for setup in setups if setup.organizationName is not None]
    taken = await asyncio.gather(
        *(_names_a_taken_org(setup, owners[setup.id]) for setup in named)
    )
    name_taken = {setup.id for setup, is_taken in zip(named, taken) if is_taken}
    return [
        _pending(setup, _state(setup, owners[setup.id], proven, refused, name_taken))
        for setup in setups
    ]


async def _names_a_taken_org(setup: OrgCustomerSetup, user_id: str | None) -> bool:
    if user_id is None:
        return False
    return name_is_taken(await owned_team_orgs(user_id), setup.organizationName)


async def _account_of(setup: OrgCustomerSetup) -> str | None:
    if setup.claimedByUserId is not None:
        return setup.claimedByUserId
    return (await accounts_signing_in_with([setup.email])).get(setup.email)


def _pending(setup: OrgCustomerSetup, state: SetupState) -> PendingCustomerSetup:
    return PendingCustomerSetup(
        id=setup.id,
        email=setup.email,
        state=state,
        tier=_known_tier(setup.planTier),
        seats=setup.seats,
        ends_at=setup.endsAt,
        note=setup.note,
        credits=setup.credits,
        credit_reference=setup.creditReference,
        organization_name=setup.organizationName,
        created_at=setup.createdAt,
    )


def _known_tier(tier: str) -> SubscriptionTier | None:
    return SubscriptionTier(tier) if tier in set(SubscriptionTier) else None


def _state(
    setup: OrgCustomerSetup,
    user_id: str | None,
    proven: set[str],
    refused: set[str],
    name_taken: set[str],
) -> SetupState:
    if has_ended(setup):
        return "ended"
    if user_id is None:
        return "no_account"
    if user_id in refused:
        return "account_unavailable"
    if setup.claimedByUserId is None and user_id not in proven:
        return "email_not_verified"
    if setup.id in name_taken:
        return "name_taken"
    return "next_sign_in" if setup.claimedByUserId is None else "organization"


async def _choice_to_make(
    user_id: str,
    request: ChangedCustomerSetup,
    instead_of: OrgCustomerSetup | None = None,
) -> SetupChoice | None:
    """The choice the admin has to make before this can be saved. None when it
    is plain where it goes: on the one team organization the account created
    that has no plan, or on a new one. A change *instead_of* a setup that
    leaves its name alone doesn't ask or refuse again what its save settled:
    only which of several organizations an unnamed one is for.

    Raises:
        PrivateConflictError: neither can be meant, as the account already
            owns the organization named, or only others."""
    name = request.organization_name
    orgs = await owned_team_orgs(user_id)
    if org_to_fill(orgs, name) is not None:
        return None
    keeps_name = instead_of is not None and _names_same(
        instead_of.organizationName, name
    )
    if keeps_name and name is not None:
        return None
    if name is not None:
        _refuse_a_name_they_own(name, [o for o in orgs if same_name(o.name, name)])
    without_plan = [org.name for org in orgs if org.takes_a_setup]
    if without_plan and not (name is not None and request.create_another):
        return SetupChoice(without_plan=list(dict.fromkeys(without_plan)), named=name)
    if name is None and orgs and not keeps_name:
        raise PrivateConflictError(_only_others(orgs))
    return None


def _names_same(one: str | None, other: str | None) -> bool:
    if one is None or other is None:
        return one is other
    return same_name(one, other)


def _refuse_a_name_they_own(name: str, called_that: list[OwnedOrg]) -> None:
    if not called_that:
        return
    with_plan = any(org.has_plan for org in called_that)
    what = "Change it" if with_plan else "Set its plan"
    raise PrivateConflictError(
        f"This account already owns {name}{', with a plan' if with_plan else ''}. "
        f"{what} under Team plans, or give another name."
    )


def _only_others(orgs: list[OwnedOrg]) -> str:
    planned = [org.name for org in orgs if org.has_plan]
    if planned:
        return (
            f"This account owns {', '.join(planned)}, which already has a plan. "
            "Change that plan under Team plans, or give an organization name to "
            "set up another one."
        )
    return (
        f"This account owns {', '.join(org.name for org in orgs)}, which someone "
        "else created. Set its plan under Team plans, or give an organization "
        "name to set up another one."
    )


_GONE = "This setup isn't waiting any more: it was applied or canceled."


async def _waiting(setup_id: str) -> OrgCustomerSetup:
    setup = await OrgCustomerSetup.prisma().find_unique(where={"id": setup_id})
    if setup is None:
        raise NotFoundError(_GONE)
    return setup


def _refuse_a_past_end(terms: CustomerSetupTerms) -> None:
    if end_has_passed(terms.ends_at):
        raise ValueError("The plan's last day has already passed")


def _audited(terms: CustomerSetupTerms) -> dict[str, object]:
    return terms.model_dump(mode="json", include=set(CustomerSetupTerms.model_fields))
