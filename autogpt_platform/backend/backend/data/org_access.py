"""Which accounts may use organizations.

An admin grants organizations to an account: it may use them and create team
organizations. Each team organization it creates is switched on
(``organization_access``), and passes the access on to its active members and
to the people it has invited, whoever owns it later, so a customer's whole team
can join without an admin enabling each person and a transfer of ownership
changes nobody's access.

The account switch also reaches the team organizations the account owns at
that moment: a grant switches them on, a revoke off. It reaches the account
itself and those organizations' members at once, and their invitees within
``ACCESS_CACHE_SECONDS``; it never removes memberships, invitations or data.
An invitation reaches the account it is sent to at once.
"""

import asyncio
import logging
from datetime import datetime
from typing import Literal

import prisma.types
from prisma import Prisma
from prisma.models import AuditLog, OrgAccessGrant, OrgCustomerSetup, User
from pydantic import BaseModel, Field, computed_field

from backend.data import organization_access
from backend.data.customer_setup_owner import (
    IS_SETUP_FOR_UNPROVED_ADDRESS,
    IS_SETUP_OF_ACCOUNT,
)
from backend.data.db import (
    execute_raw_with_schema,
    query_raw_with_schema,
    transaction,
)
from backend.data.db_accessors import org_access_db
from backend.data.org_plan import end_has_passed
from backend.util.cache import cached
from backend.util.exceptions import NotFoundError
from backend.util.json import SafeJson
from backend.util.sql import escape_like

logger = logging.getLogger(__name__)

# How long an account's answer is shared across processes before the database
# is asked again. A grant or revoke drops the account's own answer at once.
ACCESS_CACHE_SECONDS = 60
AUDIT_ENTITY = "OrgAccessGrant"


class OrgAccessGrantInfo(BaseModel):
    user_id: str
    email: str
    name: str | None
    granted_at: datetime
    granted_by_user_id: str
    granted_by_email: str | None
    note: str | None
    from_setup: bool = Field(
        default=False,
        description="A customer's setup gave it, and no admin has turned it on by "
        "hand since.",
    )


class OwnedOrganizationPlan(BaseModel):
    org_id: str
    org_name: str
    has_plan: bool = Field(description="A canceled or ended one counts too.")


class ListedOrgAccessGrant(OrgAccessGrantInfo):
    owned_organizations: list[OwnedOrganizationPlan] = Field(
        default=[],
        description="The team organizations the account owns now, by name.",
    )


class InheritedOrgAccess(BaseModel):
    """A team organization that gives an account access without a grant of its own."""

    org_id: str
    org_name: str
    via: Literal["membership", "invitation"]


class OwnedOrganizationAccess(BaseModel):
    """A team organization the account owns now, which its switch reaches."""

    org_id: str
    org_name: str
    enabled: bool


class OrgAccessStatus(BaseModel):
    user_id: str
    email: str
    grant: OrgAccessGrantInfo | None
    inherited_from: list[InheritedOrgAccess]
    owned_organizations: list[OwnedOrganizationAccess]
    setup_keeps_waiting: bool = Field(
        default=False,
        description=(
            "A customer's setup waits for this account's address, which it "
            "hasn't verified. Turning organizations off doesn't stop that one: "
            "an admin can cancel it."
        ),
    )

    @computed_field
    @property
    def has_access(self) -> bool:
        return self.grant is not None or bool(self.inherited_from)


KeptBecause = Literal[
    # They own another team organization. An archived one counts, a deleted one doesn't.
    "other_organization",
    # A customer's setup waits for them, whatever became of its address, or for the
    # address they sign in with. Not one that was stopped or whose last day has passed.
    "setup_waiting",
    # An admin turned it on by hand, also when a setup had given it before.
    "turned_on_by_admin",
]


class OrgAccessTakenBack(BaseModel):
    outcome: Literal["turned_off", "kept", "was_off"]
    kept_because: list[KeptBecause] = Field(
        description="Everything that still needs it. Empty unless it was kept."
    )
    status: OrgAccessStatus


class OrgAccessGrantPage(BaseModel):
    grants: list[ListedOrgAccessGrant]
    total: int
    page: int
    page_size: int


@cached(maxsize=4096, ttl_seconds=ACCESS_CACHE_SECONDS, shared_cache=True)
async def has_org_access(user_id: str) -> bool:
    """Whether *user_id* may use organizations: through its own grant, or a
    switched-on team organization it belongs to or is invited to.

    Works in any process; the shared cache is read before the DatabaseManager is.
    """
    return await org_access_db().query_org_access(user_id)


async def query_org_access(user_id: str) -> bool:
    """The uncached read behind :func:`has_org_access`."""
    rows = await query_raw_with_schema(_HAS_ACCESS_QUERY, user_id)
    return bool(rows and rows[0]["allowed"])


@cached(maxsize=4096, ttl_seconds=ACCESS_CACHE_SECONDS, shared_cache=True)
async def has_own_org_access(user_id: str) -> bool:
    """Whether *user_id* holds an admin's grant itself. Access a team
    organization passes on to its members and invitees doesn't count."""
    return await org_access_db().query_own_org_access(user_id)


async def query_own_org_access(user_id: str) -> bool:
    """The uncached read behind :func:`has_own_org_access`."""
    grant = await OrgAccessGrant.prisma().find_unique(where={"userId": user_id})
    return grant is not None


def forget_org_access(user_id: str) -> None:
    """Drop both cached answers for *user_id* after its grant changed."""
    has_org_access.cache_delete(user_id)
    has_own_org_access.cache_delete(user_id)


async def forget_org_access_best_effort(*user_ids: str) -> bool:
    """:func:`forget_org_access` for each of *user_ids*, off the event loop,
    after a change that may have moved their answers, such as an invitation
    they can now accept. False when the shared cache couldn't be reached: the
    answers then catch up within ``ACCESS_CACHE_SECONDS``."""
    try:
        await asyncio.to_thread(_forget_each, list(dict.fromkeys(user_ids)))
    except Exception as e:
        logger.warning(f"Org access cache not refreshed: {type(e).__name__}")
        return False
    return True


def _forget_each(user_ids: list[str]) -> None:
    """:func:`forget_org_access` for every account in one worker thread, so an
    organization's members cost one hop off the event loop, not one each."""
    for user_id in user_ids:
        forget_org_access(user_id)


async def has_org_access_now(user_id: str) -> bool:
    """:func:`has_org_access` read from the database, for a caller whose cached
    answer may be older than what it acts on: an invitee answering an
    invitation sent after their last request. A yes replaces the cached no,
    so the requests that follow agree with it."""
    if not await org_access_db().query_org_access(user_id):
        return False
    await forget_org_access_best_effort(user_id)
    return True


async def get_org_access_status(user_id: str) -> OrgAccessStatus:
    user = await User.prisma().find_unique(where={"id": user_id})
    if user is None:
        raise NotFoundError(f"User #{user_id} not found")
    grant = await OrgAccessGrant.prisma().find_unique(where={"userId": user_id})
    inherited = await query_raw_with_schema(_INHERITED_QUERY, user_id)
    owned = await organization_access.owned_organizations(user_id)
    grants = await _grant_infos([(grant, user)] if grant else [])
    return OrgAccessStatus(
        user_id=user.id,
        email=user.email,
        grant=grants[0] if grants else None,
        inherited_from=[InheritedOrgAccess(**row) for row in inherited],
        owned_organizations=[OwnedOrganizationAccess(**row) for row in owned],
        setup_keeps_waiting=bool(
            await query_raw_with_schema(_SETUP_FOR_UNPROVED_ADDRESS, user_id)
        ),
    )


async def list_org_access_grants(
    search: str | None, page: int, page_size: int, *, without_plan: bool = False
) -> OrgAccessGrantPage:
    """Grants, newest first, whose account's email or name holds *search*
    literally: an ``_`` or ``%`` in it matches only itself. *without_plan*, only
    those of accounts that own no organization with a plan, and that no
    customer's setup waits for, which brings them one.

    Raises:
        ValueError: if *search* holds a NUL character (the API answers 400).
    """
    term = escape_like((search or "").strip())
    where: prisma.types.OrgAccessGrantWhereInput = {}
    if term:
        where["User"] = {
            "is": {
                "OR": [
                    {"email": {"contains": term, "mode": "insensitive"}},
                    {"name": {"contains": term, "mode": "insensitive"}},
                ]
            }
        }
    if without_plan:
        planned = await query_raw_with_schema(_GRANTS_WITH_A_PLAN)
        where["userId"] = {"not_in": [row["user_id"] for row in planned]}
    total = await OrgAccessGrant.prisma().count(where=where)
    rows = await OrgAccessGrant.prisma().find_many(
        where=where,
        include={"User": True},
        order=[{"createdAt": "desc"}, {"userId": "asc"}],
        skip=(page - 1) * page_size,
        take=page_size,
    )
    grants = await _grant_infos([(row, row.User) for row in rows if row.User])
    owned = await _owned_with_plans([grant.user_id for grant in grants])
    return OrgAccessGrantPage(
        grants=[
            ListedOrgAccessGrant(
                **grant.model_dump(), owned_organizations=owned.get(grant.user_id, [])
            )
            for grant in grants
        ],
        total=total,
        page=page,
        page_size=page_size,
    )


async def _owned_with_plans(
    user_ids: list[str],
) -> dict[str, list[OwnedOrganizationPlan]]:
    owned: dict[str, list[OwnedOrganizationPlan]] = {}
    for row in await query_raw_with_schema(_OWNED_WITH_PLANS, user_ids):
        owned.setdefault(row.pop("owner_id"), []).append(OwnedOrganizationPlan(**row))
    return owned


async def grant_org_access(
    user_id: str, admin_user_id: str, note: str | None
) -> OrgAccessStatus:
    """Give *user_id* organizations and switch on the team organizations it
    owns now, including any an admin switched off one by one. An account that
    already has a grant keeps the original one and its note, and the
    organizations record that note too."""
    if await User.prisma().find_unique(where={"id": user_id}) is None:
        raise NotFoundError(f"User #{user_id} not found")
    clean_note = (note or "").strip() or None
    async with transaction() as tx:
        await organization_access.lock_account_orgs(tx, user_id)
        existing = await OrgAccessGrant.prisma(tx).find_unique(
            where={"userId": user_id}
        )
        if existing is None:
            await add_grant(tx, user_id, admin_user_id, clean_note)
        elif existing.fromSetup:
            await OrgAccessGrant.prisma(tx).update(
                where={"userId": user_id}, data={"fromSetup": False}
            )
            await _audit(tx, admin_user_id, user_id, "confirm", clean_note)
        # An admin's grant is the account's own: canceling a customer setup must
        # not take it back.
        await OrgCustomerSetup.prisma(tx).update_many(
            where={"claimedByUserId": user_id}, data={"gaveAccess": False}
        )
        kept_note = clean_note if existing is None else existing.note
        switched = await organization_access.set_owned_orgs(
            tx, user_id, admin_user_id, True, kept_note
        )
    # Off the event loop, and a failure doesn't undo the committed grant: the
    # cached answers then catch up within ACCESS_CACHE_SECONDS.
    await forget_org_access_best_effort(user_id)
    await organization_access.forget_members_best_effort(switched)
    logger.info(f"Admin {admin_user_id} enabled organizations for user {user_id}")
    return await get_org_access_status(user_id)


async def revoke_org_access(user_id: str, admin_user_id: str) -> OrgAccessStatus:
    """Take back *user_id*'s grant and switch off the team organizations it owns
    now. Organizations it only belongs to, or has handed to someone else, stay
    on; memberships and data stay as they are. A customer setup waiting for the
    account stops too, until an admin saves it again. One for an address the
    account hasn't proved is not its own, and the answer says that it waits."""
    if await User.prisma().find_unique(where={"id": user_id}) is None:
        raise NotFoundError(f"User #{user_id} not found")
    async with transaction() as tx:
        await organization_access.lock_account_orgs(tx, user_id)
        switched = await _switch_off(tx, user_id, admin_user_id)
    return await _status_once_off(user_id, admin_user_id, switched)


async def take_back_org_access(
    user_id: str, org_id: str, admin_user_id: str
) -> OrgAccessTakenBack:
    """:func:`revoke_org_access` for an account that had organizations for the sake of
    *org_id* alone. With anything else that needs them, nothing changes, *org_id*
    included. Decided under the account's lock, which starting an organization, saving
    a setup for the account and turning it on take too.

    Raises:
        NotFoundError: there is no such account, or *org_id* isn't theirs. One that
            was deleted meanwhile may have been anybody's.
    """
    if await User.prisma().find_unique(where={"id": user_id}) is None:
        raise NotFoundError(f"User #{user_id} not found")
    async with transaction() as tx:
        await organization_access.lock_account_orgs(tx, user_id)
        if not await organization_access.is_owned_or_deleted(tx, user_id, org_id):
            raise NotFoundError(f"User #{user_id} owns no organization #{org_id}")
        grant = await OrgAccessGrant.prisma(tx).find_unique(where={"userId": user_id})
        needed = await _still_needed(tx, grant, org_id) if grant else []
        switched = (
            await _switch_off(tx, user_id, admin_user_id)
            if grant and not needed
            else None
        )
    if switched is None:
        return OrgAccessTakenBack(
            outcome="kept" if needed else "was_off",
            kept_because=needed,
            status=await get_org_access_status(user_id),
        )
    return OrgAccessTakenBack(
        outcome="turned_off",
        kept_because=[],
        status=await _status_once_off(user_id, admin_user_id, switched),
    )


async def _still_needed(
    tx: Prisma, grant: OrgAccessGrant, org_id: str
) -> list[KeptBecause]:
    """What *grant* is for besides *org_id*."""
    needed: list[KeptBecause] = []
    if await organization_access.owns_another_org(tx, grant.userId, org_id):
        needed.append("other_organization")
    if await _waits_for_a_setup(tx, grant.userId):
        needed.append("setup_waiting")
    if not grant.fromSetup:
        needed.append("turned_on_by_admin")
    return needed


async def _waits_for_a_setup(tx: Prisma, user_id: str) -> bool:
    """Whether a setup of theirs may still be applied: one that was stopped, or whose
    last day has passed, gives nothing until staff save it again, which gives the
    access again too."""
    rows = await query_raw_with_schema(_WAITING_SETUPS, user_id, client=tx)
    setups = await OrgCustomerSetup.prisma(tx).find_many(
        where={"id": {"in": [row["id"] for row in rows]}, "accessRevoked": False}
    )
    return any(not end_has_passed(setup.endsAt) for setup in setups)


async def _switch_off(tx: Prisma, user_id: str, admin_user_id: str) -> list[str]:
    """Take the grant back, stop the setups that wait for the account and switch off
    the organizations it owns; the ids of those that were on. Under its lock."""
    await remove_grant(tx, user_id, admin_user_id)
    await execute_raw_with_schema(_STOP_CUSTOMER_SETUP, user_id, client=tx)
    return await organization_access.set_owned_orgs(
        tx, user_id, admin_user_id, False, None
    )


async def _status_once_off(
    user_id: str, admin_user_id: str, switched: list[str]
) -> OrgAccessStatus:
    await forget_org_access_best_effort(user_id)
    await organization_access.forget_members_best_effort(switched)
    logger.info(f"Admin {admin_user_id} disabled organizations for user {user_id}")
    return await get_org_access_status(user_id)


async def holds_grant(tx: Prisma, user_id: str) -> bool:
    """Whether *user_id* has a grant of its own, read in *tx*. After the
    account's lock (``lock_account_orgs``), it stays so until *tx* ends."""
    grant = await OrgAccessGrant.prisma(tx).find_unique(where={"userId": user_id})
    return grant is not None


async def add_grant(
    tx: Prisma,
    user_id: str,
    admin_user_id: str,
    note: str | None,
    *,
    from_setup: bool = False,
) -> bool:
    """Give *user_id* a grant of its own, leaving the organizations it owns as
    they are; False when it had one, which keeps its note and where it came from."""
    if await OrgAccessGrant.prisma(tx).find_unique(where={"userId": user_id}):
        return False
    await OrgAccessGrant.prisma(tx).create(
        data={
            "userId": user_id,
            "grantedByUserId": admin_user_id,
            "note": note,
            "fromSetup": from_setup,
        }
    )
    await _audit(tx, admin_user_id, user_id, "grant", note)
    return True


async def remove_grant(tx: Prisma, user_id: str, admin_user_id: str) -> None:
    """Take *user_id*'s own grant back, if it has one, leaving the
    organizations it owns as they are."""
    if await OrgAccessGrant.prisma(tx).delete_many(where={"userId": user_id}):
        await _audit(tx, admin_user_id, user_id, "revoke", None)


async def find_user_id_by_email(email: str) -> str | None:
    """The account that signs in with *email*, matched without regard to case
    and literally: an ``_`` or ``%`` in it matches only itself.

    Raises:
        ValueError: if more than one account matches (addresses that differ
            only in case); only the account's id can tell them apart.
    """
    users = await User.prisma().find_many(
        where={"email": {"equals": escape_like(email.strip()), "mode": "insensitive"}},
        take=2,
    )
    if len(users) > 1:
        raise ValueError(
            "More than one account uses that email. Turn organizations on "
            "for the account by its id instead."
        )
    return users[0].id if users else None


async def _grant_infos(
    pairs: list[tuple[OrgAccessGrant, User]],
) -> list[OrgAccessGrantInfo]:
    admin_ids = list({grant.grantedByUserId for grant, _ in pairs})
    admins = (
        await User.prisma().find_many(where={"id": {"in": admin_ids}})
        if admin_ids
        else []
    )
    admin_emails = {admin.id: admin.email for admin in admins}
    return [
        OrgAccessGrantInfo(
            user_id=user.id,
            email=user.email,
            name=user.name,
            granted_at=grant.createdAt,
            granted_by_user_id=grant.grantedByUserId,
            granted_by_email=admin_emails.get(grant.grantedByUserId),
            note=grant.note,
            from_setup=grant.fromSetup,
        )
        for grant, user in pairs
    ]


async def _audit(
    tx: Prisma, admin_user_id: str, user_id: str, action: str, note: str | None
) -> None:
    data: prisma.types.AuditLogCreateInput = {
        "actorUserId": admin_user_id,
        "entityType": AUDIT_ENTITY,
        "entityId": user_id,
        "action": f"org_access.{action}",
    }
    if note:
        data["afterJson"] = SafeJson({"note": note})
    await AuditLog.prisma(tx).create(data=data)


# A team organization passes access on while it is switched on
# (`OrganizationAccess`), whoever owns it. Personal, archived and deleted
# organizations never do.
_ENTITLED_ORG = """
    o."isPersonal" = false
    AND o."archivedAt" IS NULL
    AND o."deletedAt" IS NULL
    AND EXISTS (
        SELECT 1 FROM {schema_prefix}"OrganizationAccess" oa
        WHERE oa."organizationId" = o."id"
    )
"""

_MEMBER_ORGS = (
    """
    SELECT o."id" AS org_id, o."name" AS org_name, 'membership' AS via
    FROM {schema_prefix}"OrgMember" m
    JOIN {schema_prefix}"Organization" o ON o."id" = m."orgId"
    WHERE m."userId" = $1 AND m."status" = 'ACTIVE' AND"""
    + _ENTITLED_ORG
)

_INVITING_ORGS = (
    """
    SELECT o."id" AS org_id, o."name" AS org_name, 'invitation' AS via
    FROM {schema_prefix}"OrgInvitation" i
    JOIN {schema_prefix}"Organization" o ON o."id" = i."orgId"
    WHERE (
        i."targetUserId" = $1
        OR lower(i."email") = (
            SELECT lower(u."email") FROM {schema_prefix}"User" u WHERE u."id" = $1
        )
    )
      AND i."acceptedAt" IS NULL
      AND i."revokedAt" IS NULL
      AND i."expiresAt" > now()
      AND"""
    + _ENTITLED_ORG
)

_HAS_ACCESS_QUERY = (
    """
    SELECT (
        EXISTS (
            SELECT 1 FROM {schema_prefix}"OrgAccessGrant" g WHERE g."userId" = $1
        )
        OR EXISTS ("""
    + _MEMBER_ORGS
    + """)
        OR EXISTS ("""
    + _INVITING_ORGS
    + """)
    ) AS allowed
"""
)

# The organizations an account's switch reaches
# (``organization_access.owned_organizations``), and whether each has a plan.
_OWNED_PLANS = """
    SELECT owner."userId" AS owner_id, o."id" AS org_id, o."name" AS org_name,
        plan."planTier" IS NOT NULL AS has_plan
    FROM {schema_prefix}"OrgMember" owner
    JOIN {schema_prefix}"Organization" o ON o."id" = owner."orgId"
    LEFT JOIN {schema_prefix}"OrganizationSubscription" plan
        ON plan."organizationId" = o."id"
    WHERE owner."isOwner" = true
      AND owner."status" = 'ACTIVE'
      AND o."isPersonal" = false
      AND o."deletedAt" IS NULL
"""
_OWNED_WITH_PLANS = (
    _OWNED_PLANS
    + 'AND owner."userId" = ANY($1::text[]) ORDER BY lower(o."name"), o."id"'
)
# A setup counts for the account that claimed it, or that signs in with its address,
# proved or not: staff see it among the setups that wait.
_GRANTS_WITH_A_PLAN = f"""
    SELECT g."userId" AS user_id
    FROM {{schema_prefix}}"OrgAccessGrant" g
    WHERE g."userId" IN (
        SELECT owned.owner_id FROM ({_OWNED_PLANS}) owned WHERE owned.has_plan
    )
    OR EXISTS (
        SELECT 1
        FROM {{schema_prefix}}"OrgCustomerSetup" setup
        LEFT JOIN {{schema_prefix}}"UserAuthIdentity" sign_in
            ON lower(sign_in."email") = setup."email"
        WHERE COALESCE(setup."claimedByUserId", sign_in."id") = g."userId"
    )
"""

_SETUP_FOR_UNPROVED_ADDRESS = (
    'SELECT 1 FROM {schema_prefix}"OrgCustomerSetup" WHERE '
    + IS_SETUP_FOR_UNPROVED_ADDRESS
)
_WAITING_SETUPS = f"""
    SELECT "id" FROM {{schema_prefix}}"OrgCustomerSetup"
    WHERE {IS_SETUP_OF_ACCOUNT} OR {IS_SETUP_FOR_UNPROVED_ADDRESS}
"""
_STOP_CUSTOMER_SETUP = f"""
    UPDATE {{schema_prefix}}"OrgCustomerSetup"
    SET "accessRevoked" = true, "gaveAccess" = false, "updatedAt" = NOW()
    WHERE {IS_SETUP_OF_ACCOUNT}
"""

_INHERITED_QUERY = (
    """
    SELECT DISTINCT ON (org_id) org_id, org_name, via
    FROM ("""
    + _MEMBER_ORGS
    + " UNION ALL "
    + _INVITING_ORGS
    + """) inherited
    ORDER BY org_id, via DESC
"""
)
