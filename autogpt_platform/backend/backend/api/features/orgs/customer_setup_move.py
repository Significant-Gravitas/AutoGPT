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
from backend.data.proven_email import accounts_signing_in_with
from backend.util.exceptions import ConflictError, NotFoundError
from backend.util.text_limits import MAX_EMAIL_LENGTH, MAX_ID_LENGTH, MAX_NAME_LENGTH

from .customer_setup_account import account_signing_in_with, refuse_another_account
from .customer_setup_admin import (
    GONE,
    CustomerSetupResult,
    applied_or_pending,
    hold_account,
    hold_setup,
    refuse_a_past_end,
    take_back_access,
    typed_address,
    waiting_setup,
)
from .customer_setup_destination import ChangedCustomerSetup, SetupChoice, settle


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
        description="An organization of the new address's account. One chosen for the "
        "address before never goes along.",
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
        ConflictError: as for a new setup, or it is for that address already, or the
            customer signed in meanwhile.
        ValueError: the last day has passed.
    """
    setup = await waiting_setup(setup_id)
    if setup.email == request.email:
        raise ConflictError("This setup is for that address already.")
    terms = _what_was_sold(setup, request)
    refuse_a_past_end(terms)
    account = await account_signing_in_with(request.email)
    if account is not None and account.id != request.confirmed_account_id:
        return CustomerSetupResult(choice=SetupChoice(account=account))
    user_id = account.id if account else None
    before_id = setup.claimedByUserId
    # They changed their address, and the setup was theirs already: it stays so.
    is_the_same = user_id is not None and user_id == before_id
    place = await settle(user_id, terms, instead_of=setup if is_the_same else None)
    if isinstance(place, SetupChoice):
        return CustomerSetupResult(choice=place)
    from_id = before_id or (await accounts_signing_in_with([setup.email])).get(
        setup.email
    )
    switched: list[str] = []
    try:
        async with transaction() as tx:
            await hold_account(tx, user_id, also=before_id)
            await refuse_another_account(tx, request.email, account)
            before = await hold_setup(tx, setup_id)
            if before is None:
                raise NotFoundError(GONE)
            if before.claimedByUserId != before_id or before.email != setup.email:
                raise ConflictError(
                    "The customer signed in while this was being moved, or somebody "
                    "else moved it. Reload to see where it stands."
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
                            "accessRevoked": False,
                        }
                    ),
                },
            )
            accounts = {"from_user_id": from_id, "to_user_id": user_id}
            await audit(tx, admin_user_id, setup_id, "move", accounts)
    except UniqueViolationError as error:
        raise ConflictError(
            "A setup for that address is already waiting. Change or cancel that one."
        ) from error
    if before_id is not None and not is_the_same:
        await forget_org_access_best_effort(before_id)
        await forget_members_best_effort(switched)
    return await applied_or_pending(setup_id, user_id)


def _what_was_sold(
    setup: OrgCustomerSetup, request: MovedCustomerSetup
) -> ChangedCustomerSetup:
    tier = known_tier(setup)
    if tier is None:
        raise ConflictError(
            "This setup's plan isn't known to this version of AutoGPT. Try again in "
            "a few minutes."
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
