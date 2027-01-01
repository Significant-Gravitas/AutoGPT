"""Giving a waiting customer's setup to another address: the buyer's was typed wrong, or
somebody else at the company takes the plan.

It is one write to the setup's row, so at every moment one address or the other has it,
never both and never neither."""

from prisma.errors import UniqueViolationError
from prisma.models import OrgCustomerSetup
from pydantic import BaseModel, Field, field_validator, model_validator

from backend.data.db import transaction
from backend.data.org_access import forget_org_access_best_effort
from backend.data.org_customer_setup import audit, known_tier
from backend.data.organization_access import forget_members_best_effort
from backend.data.setup_refusals import SetupConflictError, SetupGoneError
from backend.data.user import is_user_refused
from backend.util.text_limits import MAX_EMAIL_LENGTH, MAX_ID_LENGTH, MAX_NAME_LENGTH

from .customer_setup_account import account_signing_in_with, refuse_another_account
from .customer_setup_admin import (
    CustomerSetupResult,
    applied_or_pending,
    hold_account,
    hold_setup,
    refuse_a_past_end,
    take_back_access,
    typed_address,
    waiting_setup,
)
from .customer_setup_destination import (
    ChangedCustomerSetup,
    SetupChoice,
    owned_team_orgs,
    settle,
)


class MovedCustomerSetup(BaseModel):
    """The new address, and what the admin answers when asked. What was sold stays."""

    email: str = Field(min_length=3, max_length=MAX_EMAIL_LENGTH)
    organization_name: str | None = Field(
        default=None,
        max_length=MAX_NAME_LENGTH,
        description="As when setting one up. With neither this nor an id, the name "
        "the setup has.",
    )
    organization_id: str | None = Field(
        default=None,
        max_length=MAX_ID_LENGTH,
        description="An organization of the new address's account. One chosen before "
        "stays chosen only if it is that account's.",
    )
    create_another: bool = Field(
        default=False, description="As when setting one up: asked, and chosen."
    )
    confirmed_account_id: str | None = Field(
        default=None,
        max_length=MAX_ID_LENGTH,
        description="The account that uses the new address, when the admin was asked "
        "and confirmed that it is the customer's.",
    )

    _typed_address = field_validator("email")(typed_address)

    @model_validator(mode="after")
    def _one_place(self) -> "MovedCustomerSetup":
        if self.organization_id is not None and self.organization_name is not None:
            raise ValueError("Give an organization's id or a new one's name, not both")
        return self


async def move_setup(
    setup_id: str, admin_user_id: str, request: MovedCustomerSetup
) -> CustomerSetupResult:
    """Have the setup wait for *request.email* instead, and apply it at once as far as
    the account there allows, unless the admin has to confirm that account or choose
    an organization first. The access it gave the account before is taken back, as
    canceling it does.

    Raises:
        NotFoundError: it was applied or canceled.
        ConflictError: as for a new setup, or it is for that address already, or it
            changed meanwhile.
        ValueError: the last day has passed.
    """
    setup = await waiting_setup(setup_id)
    if setup.email == request.email:
        raise SetupConflictError(
            "This setup is for that address already.", "setup_has_that_address"
        )
    terms = _what_was_sold(setup, request)
    refuse_a_past_end(terms)
    account = await account_signing_in_with(request.email)
    # Always, also about the account that has the setup: at once or later, the plan
    # and the credits go to whoever has the new address.
    if account is not None and account.is_to_be_confirmed(request.confirmed_account_id):
        return CustomerSetupResult(choice=SetupChoice(account=account))
    user_id = account.id if account else None
    if await _keeps_its_organization(setup, request, user_id):
        chosen = {"organization_id": setup.organizationId, "organization_name": None}
        terms = terms.model_copy(update=chosen)
    before_id = setup.claimedByUserId
    # They changed their address, and the setup was theirs already: it stays so.
    is_the_same = user_id is not None and user_id == before_id
    place = await settle(user_id, terms, instead_of=setup if is_the_same else None)
    if isinstance(place, SetupChoice):
        return CustomerSetupResult(choice=place)
    # A closed or banned account gets nothing, its stop lifted included. Nor does one
    # that may be who the setup was stopped for, which an unclaimed one doesn't say:
    # staff give it again. An address without an account takes the setup without its
    # stop: staff chose it, whoever comes has to prove it, and staff can stop them again.
    refused = user_id is not None and await is_user_refused(user_id)
    may_be_who_was_stopped = before_id is None and user_id is not None
    switched: list[str] = []
    try:
        async with transaction() as tx:
            refused = await hold_account(tx, user_id, also=before_id) or refused
            await refuse_another_account(tx, request.email, account)
            before = await hold_setup(tx, setup_id)
            if before is None:
                raise SetupGoneError()
            # What was sold goes along as it was read, so any change of it counts, not
            # only another address or account as when staff save the terms anew.
            if before != setup:
                raise SetupConflictError(
                    "This setup changed while it was being moved: the customer signed "
                    "in, or somebody else saved it. Reload to see where it stands.",
                    "setup_changed",
                )
            if not is_the_same:
                switched = await take_back_access(tx, before, admin_user_id)
            await OrgCustomerSetup.prisma(tx).update(
                where={"id": setup_id},
                data={
                    "email": request.email,
                    "setByUserId": admin_user_id,
                    "organizationId": place.organization_id,
                    "organizationName": place.organization_name,
                    **(
                        {}
                        if is_the_same
                        else {
                            "claimedByUserId": None,
                            "gaveAccess": False,
                            "accessRevoked": before.accessRevoked
                            and (refused or may_be_who_was_stopped),
                        }
                    ),
                },
            )
            how = {
                # The account that had claimed it, and lost it: not one that merely
                # signs in with the address before.
                "from_user_id": before_id,
                "to_user_id": user_id,
                "organization_named": place.organization_name is not None,
                "organization_id": place.organization_id,
            }
            await audit(tx, admin_user_id, setup_id, "move", how)
    except UniqueViolationError as error:
        raise SetupConflictError(
            "A setup for that address is already waiting. Change or cancel that one.",
            "setup_already_waiting",
        ) from error
    if before_id is not None and not is_the_same:
        await forget_org_access_best_effort(before_id)
        await forget_members_best_effort(switched)
    return await applied_or_pending(setup_id, user_id)


async def _keeps_its_organization(
    setup: OrgCustomerSetup, request: MovedCustomerSetup, user_id: str | None
) -> bool:
    """Whether the organization chosen before is the account's at the new address too,
    as when it only changed its address, and *request* names no other place."""
    if setup.organizationId is None or user_id is None:
        return False
    if request.organization_id is not None or request.organization_name is not None:
        return False
    owned = await owned_team_orgs(user_id)
    return any(org.id == setup.organizationId for org in owned)


def _what_was_sold(
    setup: OrgCustomerSetup, request: MovedCustomerSetup
) -> ChangedCustomerSetup:
    tier = known_tier(setup)
    if tier is None:
        raise SetupConflictError(
            "This setup's plan isn't known to this version of AutoGPT. Try again in "
            "a few minutes.",
            "plan_not_known",
        )
    name = request.organization_name
    if name is None and request.organization_id is None:
        name = setup.organizationName
    return ChangedCustomerSetup(
        tier=tier,
        seats=setup.seats,
        ends_at=setup.endsAt,
        note=setup.note,
        credits=setup.credits,
        credit_reference=setup.creditReference,
        about=setup.about,
        organization_name=name,
        organization_id=request.organization_id,
        create_another=request.create_another,
        confirmed_account_id=request.confirmed_account_id,
    )
