"""Which team organizations pass organizations on to the people in them.

An admin's decision that a company may use organizations is stored on the
company's team organization (``OrganizationAccess``), not on a person. While
the row exists, the organization's active members and the people it has
invited may use organizations, whoever owns it, so a transfer of ownership
changes nobody's access. Personal, archived and deleted organizations pass
nothing on (``_ENTITLED_ORG`` in ``org_access``).

The row is written when an account holding an admin's grant creates a team
organization (:func:`enable_for_owner_grant`); it names the grant's admin and
the account, and is the record of that change.
The admin switches write and remove it, and each change they make writes an
``AuditLog`` row whose actor is the admin: the account switch reaches the team
organizations the account owns at that moment (:func:`set_owned_orgs`), the
organization switch one organization, whoever owns it
(:func:`set_organization_access`).

A switch forgets the cached answers of its organizations' active members at
once, best effort; invitees catch up within ``ACCESS_CACHE_SECONDS``.
"""

import logging
from datetime import datetime
from typing import Any

import prisma.types
from prisma import Prisma
from prisma.models import AuditLog, Organization, OrgMember, User
from pydantic import BaseModel, computed_field

from backend.data import org_access
from backend.data.db import query_raw_with_schema, transaction
from backend.util.exceptions import NotFoundError
from backend.util.json import SafeJson

logger = logging.getLogger(__name__)

AUDIT_ENTITY = "OrganizationAccess"


class OrganizationAccessInfo(BaseModel):
    granted_at: datetime
    granted_by_user_id: str
    granted_by_email: str | None
    # The account whose grant switched it on, if it came through one.
    via_user_id: str | None
    note: str | None


class OrganizationAccessStatus(BaseModel):
    org_id: str
    org_name: str
    access: OrganizationAccessInfo | None

    @computed_field
    @property
    def enabled(self) -> bool:
        """Its members and invitees may use organizations."""
        return self.access is not None


async def enable_for_owner_grant(tx: Prisma, org_id: str, owner_id: str) -> bool:
    """Switch a new team organization on when its creator holds a grant."""
    grant = await tx.orgaccessgrant.find_unique(where={"userId": owner_id})
    if grant is None:
        return False
    await _enable(tx, org_id, grant.grantedByUserId, owner_id, grant.note)
    return True


async def enable_for_owner(
    tx: Prisma, org_id: str, owner_id: str, admin_id: str, note: str | None
) -> None:
    """Switch on a team organization an admin set up for *owner_id*; one that
    is on already stays as it was."""
    row = await _enable(tx, org_id, admin_id, owner_id, note)
    if row is not None:
        await _audit(tx, admin_id, row, True)


async def set_owned_orgs(
    tx: Prisma,
    owner_id: str,
    admin_id: str,
    on: bool,
    note: str | None,
    *,
    keep_planned: bool = False,
) -> list[str]:
    """Switch on or off the live team organizations *owner_id* actively owns
    right now; the ids that changed. Each change writes an AuditLog row. With
    *keep_planned*, switching off takes only what came through the account's
    own grant, and leaves those with a plan on."""
    if on:
        rows = await query_raw_with_schema(
            _ENABLE_OWNED, owner_id, admin_id, note, client=tx
        )
    else:
        disable = _DISABLE_GRANTED_WITHOUT_PLAN if keep_planned else _DISABLE_OWNED
        rows = await query_raw_with_schema(disable, owner_id, client=tx)
    for row in rows:
        await _audit(tx, admin_id, row, on)
    return [row["organizationId"] for row in rows]


async def set_organization_access(
    org_id: str, admin_id: str, on: bool, note: str | None
) -> OrganizationAccessStatus:
    """The per-organization admin switch. Switching on keeps an organization
    that is already on as it was, note included."""
    await _team_org(org_id)
    clean_note = (note or "").strip() or None
    async with transaction() as tx:
        if on:
            row = await _enable(tx, org_id, admin_id, None, clean_note)
        else:
            row = await _disable(tx, org_id)
        if row is not None:
            await _audit(tx, admin_id, row, on)
    await forget_members_best_effort([org_id])
    switched = "on" if on else "off"
    logger.info(f"Admin {admin_id} turned organizations {switched} for org {org_id}")
    return await get_organization_access_status(org_id)


async def get_organization_access_status(org_id: str) -> OrganizationAccessStatus:
    org = await Organization.prisma().find_unique(
        where={"id": org_id}, include={"Access": True}
    )
    if org is None or org.deletedAt is not None:
        raise NotFoundError(f"Organization #{org_id} not found")
    row = org.Access
    if row is None:
        return OrganizationAccessStatus(org_id=org.id, org_name=org.name, access=None)
    admin = await User.prisma().find_unique(where={"id": row.grantedByUserId})
    return OrganizationAccessStatus(
        org_id=org.id,
        org_name=org.name,
        access=OrganizationAccessInfo(
            granted_at=row.createdAt,
            granted_by_user_id=row.grantedByUserId,
            granted_by_email=admin.email if admin else None,
            via_user_id=row.viaUserId,
            note=row.note,
        ),
    )


async def owned_organizations(user_id: str) -> list[dict[str, Any]]:
    """What *user_id*'s account switch reaches: the live team organizations it
    actively owns now, as ``org_id``, ``org_name`` and ``enabled`` rows."""
    return await query_raw_with_schema(_OWNED_STATUS, user_id)


async def is_or_was_owned(tx: Prisma, user_id: str, org_id: str) -> bool:
    """Whether team organization *org_id* is *user_id*'s, or was until it was
    deleted, which keeps its memberships."""
    org = await Organization.prisma(tx).find_unique(
        where={"id": org_id},
        include={"Members": {"where": {"userId": user_id, "isOwner": True}}},
    )
    if org is None or org.isPersonal:
        return False
    return any(
        org.deletedAt is not None or member.status == "ACTIVE"
        for member in org.Members or []
    )


async def owns_another_org(tx: Prisma, user_id: str, org_id: str) -> bool:
    """Whether *user_id*'s account switch reaches an organization besides *org_id*."""
    rows = await query_raw_with_schema(
        _OWNED_ORGS + ' AND o."id" <> $2 LIMIT 1', user_id, org_id, client=tx
    )
    return bool(rows)


async def lock_account_orgs(tx: Prisma, *user_ids: str) -> None:
    """The transaction's first call: holds the organizations of *user_ids*
    still until it ends, locking the accounts in id order. Creating or joining
    an organization takes the same lock first (``check_membership_count`` in
    ``orgs/db.py``), and so do the account switch and a transfer of ownership,
    so none of them can miss another's change. Under READ COMMITTED, the
    statements after it see what the change before it committed."""
    await tx.execute_raw("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
    for user_id in sorted(set(user_ids)):
        await tx.execute_raw(
            "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
            f"org-memberships:{user_id}",
        )


async def forget_members_best_effort(org_ids: list[str]) -> bool:
    """Forget the cached answers of the active members of *org_ids* after they
    were switched, so the change reaches them at once. False when the members
    couldn't be read or forgotten: the switch stands, and their answers catch
    up within ``ACCESS_CACHE_SECONDS``, as their invitees' always do."""
    if not org_ids:
        return True
    try:
        members = await OrgMember.prisma().find_many(
            where={"orgId": {"in": org_ids}, "status": "ACTIVE"}
        )
    except Exception as e:
        logger.warning(f"Members' org access cache not refreshed: {type(e).__name__}")
        return False
    return await org_access.forget_org_access_best_effort(
        *(member.userId for member in members)
    )


async def _team_org(org_id: str) -> Organization:
    org = await Organization.prisma().find_unique(where={"id": org_id})
    if org is None or org.deletedAt is not None:
        raise NotFoundError(f"Organization #{org_id} not found")
    if org.isPersonal:
        raise ValueError(
            "A personal organization passes nothing on. Turn organizations on "
            "for its owner's account instead."
        )
    return org


async def _enable(
    tx: Prisma, org_id: str, granted_by: str, via: str | None, note: str | None
) -> dict[str, Any] | None:
    """Switch one organization on; the new row, or None if it was on."""
    rows = await query_raw_with_schema(
        _ENABLE_ONE, org_id, granted_by, via, note, client=tx
    )
    return rows[0] if rows else None


async def _disable(tx: Prisma, org_id: str) -> dict[str, Any] | None:
    """Switch one organization off; the removed row, or None if it was off."""
    rows = await query_raw_with_schema(_DISABLE_ONE, org_id, client=tx)
    return rows[0] if rows else None


async def _audit(tx: Prisma, admin_id: str, row: dict[str, Any], on: bool) -> None:
    """Record one switch: the row it wrote, or the row it removed."""
    org_id = row["organizationId"]
    record = SafeJson(
        {
            "granted_at": row["createdAt"],
            "granted_by_user_id": row["grantedByUserId"],
            "via_user_id": row["viaUserId"],
            "note": row["note"],
        }
    )
    data: prisma.types.AuditLogCreateInput = {
        "organizationId": org_id,
        "actorUserId": admin_id,
        "entityType": AUDIT_ENTITY,
        "entityId": org_id,
        "action": "organization_access.grant" if on else "organization_access.revoke",
    }
    if on:
        data["afterJson"] = record
    else:
        data["beforeJson"] = record
    await AuditLog.prisma(tx).create(data=data)


# The live team organizations an account actively owns right now: what its
# account switch reaches. Archived ones count, so unarchiving one finds it as
# the switch left it.
_OWNED_ORGS = """
    SELECT o."id"
    FROM {schema_prefix}"Organization" o
    JOIN {schema_prefix}"OrgMember" owner ON owner."orgId" = o."id"
    WHERE owner."userId" = $1
      AND owner."isOwner" = true
      AND owner."status" = 'ACTIVE'
      AND o."isPersonal" = false
      AND o."deletedAt" IS NULL
"""

_RETURNING = """
    RETURNING "organizationId", "grantedByUserId", "viaUserId", "note", "createdAt"
"""

_ENABLE_OWNED = (
    """
    INSERT INTO {schema_prefix}"OrganizationAccess"
        ("organizationId", "grantedByUserId", "viaUserId", "note")
    SELECT owned."id", $2::text, $1::text, $3::text
    FROM ("""
    + _OWNED_ORGS
    + """) owned
    ON CONFLICT ("organizationId") DO NOTHING"""
    + _RETURNING
)

_DISABLE_OWNED = (
    """
    DELETE FROM {schema_prefix}"OrganizationAccess"
    WHERE "organizationId" IN ("""
    + _OWNED_ORGS
    + ")"
    + _RETURNING
)

_DISABLE_GRANTED_WITHOUT_PLAN = (
    """
    DELETE FROM {schema_prefix}"OrganizationAccess"
    WHERE "organizationId" IN ("""
    + _OWNED_ORGS
    + """)
      AND "viaUserId" = $1
      AND "organizationId" NOT IN (
        SELECT plan."organizationId"
        FROM {schema_prefix}"OrganizationSubscription" plan
        WHERE plan."planTier" IS NOT NULL
      )"""
    + _RETURNING
)

_ENABLE_ONE = (
    """
    INSERT INTO {schema_prefix}"OrganizationAccess"
        ("organizationId", "grantedByUserId", "viaUserId", "note")
    VALUES ($1::text, $2::text, $3::text, $4::text)
    ON CONFLICT ("organizationId") DO NOTHING"""
    + _RETURNING
)

_DISABLE_ONE = (
    """
    DELETE FROM {schema_prefix}"OrganizationAccess"
    WHERE "organizationId" = $1"""
    + _RETURNING
)

_OWNED_STATUS = (
    """
    SELECT o."id" AS org_id, o."name" AS org_name, EXISTS (
        SELECT 1 FROM {schema_prefix}"OrganizationAccess" oa
        WHERE oa."organizationId" = o."id"
    ) AS enabled
    FROM {schema_prefix}"Organization" o
    WHERE o."id" IN ("""
    + _OWNED_ORGS
    + """)
    ORDER BY o."name", o."id"
"""
)
