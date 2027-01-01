"""What an admin sees of an email address before anything is done for it: the account
that signs in with it, and where that account stands. Nothing is saved, and the address
is written nowhere."""

import asyncio
from datetime import datetime

from prisma.models import OrgAccessGrant, OrgCustomerSetup
from pydantic import BaseModel, Field, field_validator

from backend.data.account_deletion import is_account_closed
from backend.data.db import query_raw_with_schema
from backend.data.proven_email import accounts_with_proven_email
from backend.data.user import is_auth_user_banned
from backend.util.text_limits import MAX_EMAIL_LENGTH

from .customer_setup_account import ExistingAccount, account_signing_in_with
from .customer_setup_admin import typed_address


class AddressToCheck(BaseModel):
    """Sent in the body, as an address in the URL would reach the access logs."""

    email: str = Field(min_length=3, max_length=MAX_EMAIL_LENGTH, repr=False)

    _typed_address = field_validator("email")(typed_address)


class CheckedOrganization(BaseModel):
    """A live team organization the account is in."""

    id: str
    name: str
    is_owner: bool
    has_plan: bool = Field(description="A canceled or ended one counts too.")


class CheckedAccount(BaseModel):
    id: str = Field(
        description="What to send as `confirmed_account_id` once it is the buyer's."
    )
    name: str | None
    image: str | None = Field(
        default=None, description="The picture of the account they signed up with."
    )
    created_at: datetime
    sign_in_methods: list[str] = Field(description="`credential` is a password.")
    last_signed_in_at: datetime | None = Field(
        description="Null when no sign-in is on record; older ones aren't kept."
    )
    is_verified: bool = Field(description="It has proved that the address is its own.")
    is_banned: bool
    is_closed: bool = Field(description="Its owner asked to delete it.")
    has_access: bool = Field(description="Organizations are on for the account itself.")
    organizations: list[CheckedOrganization]


class CheckedAddress(BaseModel):
    account: CheckedAccount | None = Field(
        description="The account that signs in with it, whatever the capitals."
    )
    waiting_setup_id: str | None = Field(
        description="The customer's setup that waits for this address."
    )


async def check_address(email: str) -> CheckedAddress:
    """*email* in lowercase, as :func:`typed_address` leaves it.

    Raises:
        ConflictError: more than one account signs in with it, in different capitals.
    """
    account, waiting = await asyncio.gather(
        account_signing_in_with(email),
        OrgCustomerSetup.prisma().find_unique(where={"email": email}),
    )
    return CheckedAddress(
        account=await _checked(account) if account else None,
        waiting_setup_id=waiting.id if waiting else None,
    )


async def _checked(account: ExistingAccount) -> CheckedAccount:
    shown, proven, banned, closed, grant, organizations = await asyncio.gather(
        query_raw_with_schema(_NAME_AND_IMAGE, account.id),
        accounts_with_proven_email([account.id]),
        is_auth_user_banned(account.id),
        is_account_closed(account.id),
        OrgAccessGrant.prisma().find_unique(where={"userId": account.id}),
        query_raw_with_schema(_ORGANIZATIONS, account.id, model=CheckedOrganization),
    )
    return CheckedAccount(
        id=account.id,
        name=(shown[0]["name"] or None) if shown else None,
        image=(shown[0]["image"] or None) if shown else None,
        created_at=account.created_at,
        sign_in_methods=account.sign_in_methods,
        last_signed_in_at=account.last_signed_in_at,
        is_verified=account.id in proven,
        is_banned=banned,
        is_closed=closed,
        has_access=grant is not None,
        organizations=organizations,
    )


_NAME_AND_IMAGE = """
    SELECT account."name", sign_in."image"
    FROM {schema_prefix}"User" account
    LEFT JOIN {schema_prefix}"UserAuthIdentity" sign_in ON sign_in."id" = account."id"
    WHERE account."id" = $1
"""
_ORGANIZATIONS = """
    SELECT o."id", o."name", member."isOwner" AS is_owner,
        plan."planTier" IS NOT NULL AS has_plan
    FROM {schema_prefix}"OrgMember" member
    JOIN {schema_prefix}"Organization" o ON o."id" = member."orgId"
    LEFT JOIN {schema_prefix}"OrganizationSubscription" plan
        ON plan."organizationId" = o."id"
    WHERE member."userId" = $1
      AND member."status" = 'ACTIVE'
      AND NOT o."isPersonal"
      AND o."archivedAt" IS NULL
      AND o."deletedAt" IS NULL
    ORDER BY member."isOwner" DESC, lower(o."name"), o."id"
"""
