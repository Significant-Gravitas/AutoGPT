"""What an admin does with customers' setups: save one, see those waiting,
change one, cancel one. ``backend.data.org_customer_setup`` says what a setup
is, and ``customer_setup`` how it reaches the customer."""

import asyncio
import logging
from datetime import datetime
from typing import Literal

import prisma.types
from prisma import Prisma
from prisma.errors import UniqueViolationError
from prisma.models import AccountDeletionRequest, Organization, OrgCustomerSetup
from pydantic import BaseModel, Field, field_validator
from pydantic_core import PydanticCustomError

from backend.copilot.rate_limit import SubscriptionTier
from backend.data.db import execute_raw_with_schema, transaction
from backend.data.org_access import (
    forget_org_access_best_effort,
    remove_grant,
)
from backend.data.org_customer_setup import (
    CustomerSetupTerms,
    applied_setup,
    audit,
    give_access,
    has_ended,
    known_tier,
)
from backend.data.org_plan import end_has_passed
from backend.data.org_plan_summary import OrgPlanSummary, org_plan_summary
from backend.data.organization_access import (
    forget_members_best_effort,
    lock_account_orgs,
    set_owned_orgs,
)
from backend.data.payment_reference import credited_org, setup_with_reference
from backend.data.proven_email import (
    accounts_signing_in_with,
    accounts_with_proven_email,
)
from backend.data.setup_refusals import (
    CHARACTER_IN_ADDRESS,
    LastDayPassedError,
    PrivateSetupConflictError,
    SetupConflictError,
    SetupGoneError,
)
from backend.data.user import is_user_refused
from backend.util.text_limits import MAX_EMAIL_LENGTH

from .customer_setup import apply_customer_setup
from .customer_setup_account import (
    account_signing_in_with,
    account_that_claimed,
    refuse_another_account,
)
from .customer_setup_destination import (
    ChangedCustomerSetup,
    Destination,
    OwnedOrg,
    SetupChoice,
    owned_team_orgs_of,
    place_of,
    settle,
)
from .model import one_email_address

logger = logging.getLogger(__name__)

# What a waiting setup waits for: the person to sign up; to prove the address
# is theirs; to sign in; or to create their organization. The rest wait for an
# admin: one that ended, one whose account lost its organization access or is
# closed or banned, and one that can't go where it was meant to.
SetupState = Literal[
    "no_account",
    "email_not_verified",
    "next_sign_in",
    "organization",
    "tier_unknown",
    "access_revoked",
    "account_unavailable",
    "organization_unavailable",
    "name_taken",
    "choice_needed",
    "ended",
]


def typed_address(email: str) -> str:
    """*email* as a setup keeps it: trimmed, and in lowercase."""
    email = email.strip()
    # Sign-up takes no other characters, so it would wait forever, and a
    # pasted invisible or look-alike one can't be seen on the page.
    if not (email.isascii() and email.isprintable()):
        raise PydanticCustomError(
            CHARACTER_IN_ADDRESS,
            # Worded as the check of any other field is.
            "Value error, email has a character that isn't a plain letter, digit or "
            "symbol. Type it instead of pasting it",
        )
    return one_email_address(email)


class NewCustomerSetup(ChangedCustomerSetup):
    email: str = Field(min_length=3, max_length=MAX_EMAIL_LENGTH)

    _typed_address = field_validator("email")(typed_address)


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
    # The organization of theirs it goes on, if one was chosen.
    organization_id: str | None
    # That organization's name, or the name of the one to create.
    organization_name: str | None
    # What was written about the company.
    about: str | None
    # Canceling it turns organizations off for the account again.
    gave_access: bool
    created_at: datetime


class PendingCustomerSetupPage(BaseModel):
    setups: list[PendingCustomerSetup]
    total: int
    page: int
    page_size: int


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
    account allows, unless the admin has to confirm the account or choose an
    organization first.

    Raises:
        ConflictError: one already waits for that address, the account is
            being erased or became another one meanwhile, its own organizations
            leave it unclear where this one goes, or the payment reference was
            used before.
        ValueError: the last day has passed.
    """
    refuse_a_past_end(request)
    account = await account_signing_in_with(request.email)
    if account and account.is_to_be_confirmed(request.confirmed_account_id):
        return CustomerSetupResult(choice=SetupChoice(account=account))
    user_id = account.id if account else None
    place = await settle(user_id, request)
    if isinstance(place, SetupChoice):
        return CustomerSetupResult(choice=place)
    terms = request.model_copy(update=place.model_dump())
    try:
        async with transaction() as tx:
            await hold_account(tx, user_id)
            await refuse_another_account(tx, request.email, account)
            # Before its payment reference, the order that applying it takes.
            setup = await OrgCustomerSetup.prisma(tx).create(
                data={
                    **terms.columns(),
                    "email": request.email,
                    "setByUserId": admin_user_id,
                }
            )
            await _refuse_a_used_reference(tx, terms, request.email)
            await audit(tx, admin_user_id, setup.id, "create", _audited(terms))
    except UniqueViolationError as error:
        raise SetupConflictError(
            "A setup for this address is already waiting. Change that one instead.",
            "setup_already_waiting",
        ) from error
    return await applied_or_pending(setup.id, user_id)


async def change_setup(
    setup_id: str, admin_user_id: str, request: ChangedCustomerSetup
) -> CustomerSetupResult:
    """Replace what a waiting setup gives, and apply it if that now can be. One
    that stopped when the account lost its access goes on, access included. The
    admin confirms the account first, also one that claimed it at a sign-in."""
    refuse_a_past_end(request)
    setup = await waiting_setup(setup_id)
    user_id = setup.claimedByUserId
    # One that was claimed belongs to that account already.
    is_claimed = user_id is not None
    account = (
        await account_that_claimed(user_id, setup.email)
        if user_id is not None
        else await account_signing_in_with(setup.email)
    )
    if is_claimed and account is None:
        raise SetupConflictError(
            "The account that has this setup can't sign in any more. Move the setup "
            "to another address, or cancel it.",
            "account_cannot_sign_in",
        )
    if account:
        if account.is_to_be_confirmed(request.confirmed_account_id):
            return CustomerSetupResult(choice=SetupChoice(account=account))
        user_id = account.id
    place = await settle(user_id, request, instead_of=setup)
    if isinstance(place, SetupChoice):
        return CustomerSetupResult(choice=place)
    terms = request.model_copy(update=place.model_dump())
    # A closed or banned account gets nothing, its access included.
    refused = user_id is not None and await is_user_refused(user_id)
    restored: str | None = None
    async with transaction() as tx:
        refused = await hold_account(tx, user_id) or refused
        if not is_claimed:
            await refuse_another_account(tx, setup.email, account)
        before = await hold_setup(tx, setup_id)
        # Every term is written anew, so another save's terms may be replaced. Only
        # whom they are for was read, and confirmed, before.
        if before is not None and (before.email, before.claimedByUserId) != (
            setup.email,
            setup.claimedByUserId,
        ):
            raise SetupConflictError(
                "This setup changed hands while it was being saved, so nothing was. "
                "Save it again to check the account that has it now.",
                "setup_changed",
            )
        if before is not None and before.creditReference != terms.credit_reference:
            await _refuse_a_used_reference(tx, terms, before.email)
        changed = await OrgCustomerSetup.prisma(tx).update_many(
            where={"id": setup_id},
            data={
                **terms.columns(),
                "setByUserId": admin_user_id,
                **({} if refused else {"accessRevoked": False}),
            },
        )
        if before is None or changed != 1:
            raise SetupGoneError()
        if before.accessRevoked and not refused:
            restored = before.claimedByUserId
        if restored is not None:
            await give_access(tx, before, restored, admin_user_id)
        await audit(tx, admin_user_id, setup_id, "change", _audited(terms))
    if restored is not None:
        await forget_org_access_best_effort(restored)
    return await applied_or_pending(setup_id, user_id)


async def hold_account(
    tx: Prisma, user_id: str | None, *, also: str | None = None
) -> bool:
    """The transaction's first call: hold the account a setup is saved for, so
    its erasure (``account_erasure/database.py``), which takes the same lock,
    either finds the setup or has begun and is seen here. Whether the account
    is closed, waiting for that. *also* holds the account that loses it."""
    if held := [held for held in (user_id, also) if held is not None]:
        await lock_account_orgs(tx, *held)
    if user_id is None:
        return False
    closed = await AccountDeletionRequest.prisma(tx).find_first(
        where={"userId": user_id}
    )
    if closed is not None and closed.startedAt is not None:
        raise SetupConflictError(
            "This account is being erased, so nothing was saved. Save it again "
            "once that is done.",
            "account_being_erased",
        )
    return closed is not None


async def hold_setup(tx: Prisma, setup_id: str) -> OrgCustomerSetup | None:
    """The setup as it is, held until *tx* ends. Before its payment reference,
    as applying it holds the two in that order."""
    await execute_raw_with_schema(
        'SELECT 1 FROM {schema_prefix}"OrgCustomerSetup" WHERE "id" = $1 FOR UPDATE',
        setup_id,
        client=tx,
    )
    return await OrgCustomerSetup.prisma(tx).find_unique(where={"id": setup_id})


async def _refuse_a_used_reference(
    tx: Prisma, terms: CustomerSetupTerms, email: str
) -> None:
    """A payment adds its credits once, whatever it is saved for: refuse a
    reference that an organization's credits or a setup waiting for an address
    other than *email* has."""
    if terms.credit_reference is None:
        return
    org = await credited_org(tx, terms.credit_reference)
    if org is not None:
        raise PrivateSetupConflictError(
            f"This payment reference was already used: its credits went to {org.name}.",
            "invoice_used",
        )
    waiting = await setup_with_reference(tx, terms.credit_reference, email)
    if waiting is not None:
        raise PrivateSetupConflictError(
            "This payment reference is already on the setup waiting for "
            f"{waiting.email}.",
            "invoice_on_a_setup",
        )


async def cancel_setup(setup_id: str, admin_user_id: str) -> None:
    """Remove a waiting setup, and the organization access it gave, as taking
    that access back does (``revoke_org_access``), so nobody is left able to
    create or use an organization that has no plan. One with a plan stays on."""
    setup = await waiting_setup(setup_id)
    user_id = setup.claimedByUserId
    async with transaction() as tx:
        if user_id is not None:
            await lock_account_orgs(tx, user_id)
        # As it was read: one claimed or applied since keeps what it gave, and one
        # moved since is another address's.
        as_read: prisma.types.OrgCustomerSetupWhereInput = {
            "id": setup_id,
            "email": setup.email,
            "claimedByUserId": user_id,
        }
        current = await OrgCustomerSetup.prisma(tx).find_first(where=as_read)
        canceled = await OrgCustomerSetup.prisma(tx).delete_many(where=as_read)
        if current is None or canceled != 1:
            raise SetupConflictError(
                "The customer signed in while this was being canceled, or it was "
                "moved. Reload to see where it stands.",
                "setup_changed",
            )
        switched = await take_back_access(tx, current, admin_user_id)
        await audit(tx, admin_user_id, setup_id, "cancel")
    if user_id is not None:
        await forget_org_access_best_effort(user_id)
        await forget_members_best_effort(switched)


async def take_back_access(
    tx: Prisma, setup: OrgCustomerSetup, admin_user_id: str
) -> list[str]:
    """Take back the organization access *setup* gave the account that claimed
    it, if it gave any, and switch off their organizations that have no plan.
    The ids of those, for :func:`forget_members_best_effort`."""
    if setup.claimedByUserId is None or not setup.gaveAccess:
        return []
    await remove_grant(tx, setup.claimedByUserId, admin_user_id)
    return await set_owned_orgs(
        tx, setup.claimedByUserId, admin_user_id, False, None, keep_planned=True
    )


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


async def applied_or_pending(setup_id: str, user_id: str | None) -> CustomerSetupResult:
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
        raise SetupGoneError()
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
    orgs = await owned_team_orgs_of(user_ids)
    chosen = await Organization.prisma().find_many(
        where={"id": {"in": [s.organizationId for s in setups if s.organizationId]}}
    )
    names = {org.id: org.name for org in chosen}
    return [
        _pending(
            setup,
            names,
            _state(
                setup,
                owners[setup.id],
                proven,
                refused,
                [org for org in orgs if org.owner_id == owners[setup.id]],
            ),
        )
        for setup in setups
    ]


def _pending(
    setup: OrgCustomerSetup, names: dict[str, str], state: SetupState
) -> PendingCustomerSetup:
    return PendingCustomerSetup(
        id=setup.id,
        email=setup.email,
        state=state,
        tier=known_tier(setup),
        seats=setup.seats,
        ends_at=setup.endsAt,
        note=setup.note,
        credits=setup.credits,
        credit_reference=setup.creditReference,
        organization_id=setup.organizationId,
        organization_name=(
            names.get(setup.organizationId)
            if setup.organizationId is not None
            else setup.organizationName
        ),
        about=setup.about,
        gave_access=setup.gaveAccess,
        created_at=setup.createdAt,
    )


def _state(
    setup: OrgCustomerSetup,
    user_id: str | None,
    proven: set[str],
    refused: set[str],
    orgs: list[OwnedOrg],
) -> SetupState:
    if has_ended(setup):
        return "ended"
    if known_tier(setup) is None:
        return "tier_unknown"
    if user_id in refused:
        return "account_unavailable"
    if setup.accessRevoked:
        return "access_revoked"
    if user_id is None:
        return "no_account"
    if setup.claimedByUserId is None and user_id not in proven:
        return "email_not_verified"
    kind = place_of(orgs, Destination.of(setup)).kind
    if kind == "on_theirs" or kind == "on_a_new_one":
        return "next_sign_in"
    if kind == "on_the_one_they_create":
        return "next_sign_in" if setup.claimedByUserId is None else "organization"
    return kind


async def waiting_setup(setup_id: str) -> OrgCustomerSetup:
    setup = await OrgCustomerSetup.prisma().find_unique(where={"id": setup_id})
    if setup is None:
        raise SetupGoneError()
    return setup


def refuse_a_past_end(terms: CustomerSetupTerms) -> None:
    if end_has_passed(terms.ends_at):
        raise LastDayPassedError()


def _audited(terms: ChangedCustomerSetup) -> dict[str, object]:
    """What was sold. Of the text an admin typed, which can name a person, only
    whether there was any: the entry outlives the account's erasure."""
    return {
        **terms.model_dump(
            mode="json", include={"tier", "seats", "ends_at", "credits"}
        ),
        "note_set": terms.note is not None,
        "about_set": terms.about is not None,
        "organization_named": terms.organization_name is not None,
        "organization_id": terms.organization_id,
        "confirmed_account_id": terms.confirmed_account_id,
    }
