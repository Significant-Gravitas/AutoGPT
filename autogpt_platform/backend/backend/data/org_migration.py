"""
Data migration: Bootstrap personal organizations for existing users.

Creates one Organization per user, with owner membership, default workspace,
org profile, seat assignment, and org balance. Assigns all tenant-bound
resources to the user's default workspace. Idempotent — safe to run repeatedly.

Run automatically during server startup via rest_api.py lifespan.

This module also owns ``ensure_personal_org`` / ``create_personal_org``, the
single-user bootstrap used at sign-up (``data.user.get_or_create_user``) and by
org conversion (``api.features.orgs.db``) so new accounts get a personal org the
same moment the User row is created — not only when the backfill runs.
"""

import logging
import re
import time
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import TYPE_CHECKING, LiteralString
from uuid import uuid4

from prisma import Prisma
from prisma.enums import (
    CredentialOwnerType,
    OrgMemberStatus,
    SeatStatus,
    SeatType,
    TeamJoinPolicy,
)
from prisma.errors import UniqueViolationError
from prisma.models import Organization
from prisma.types import OrganizationCreateInput, OrganizationProfileCreateInput

from backend.data.db import prisma, transaction
from backend.data.team_names import PERSONAL_DEFAULT_TEAM_NAME
from backend.util.exceptions import UnreadableIntegrationsError
from backend.util.json import SafeJson

if TYPE_CHECKING:
    from backend.data.redis_client import AsyncRedisClient

logger = logging.getLogger(__name__)

_MIGRATION_LOCK_RENEW_SCRIPT: LiteralString = """
if redis.call("GET", KEYS[1]) == ARGV[1] then
    return redis.call("EXPIRE", KEYS[1], tonumber(ARGV[2]))
end
return 0
"""

_MIGRATION_LOCK_RELEASE_SCRIPT: LiteralString = """
if redis.call("GET", KEYS[1]) == ARGV[1] then
    return redis.call("DEL", KEYS[1])
end
return 0
"""

_RenewLock = Callable[[], Awaitable[None]]

# Renew the distributed bootstrap lock every N users inside the long per-user
# loops (org creation, credential copy). Matches the batched-tenancy cadence:
# frequent enough that the 300s lock never lapses mid-loop, rare enough not to
# spam Redis. If the lock has been lost the renewal raises and the loop aborts.
_LOCK_RENEW_EVERY = 50

# Caps the derived base at CreateOrgRequest.slug's limit; a collision suffix and
# conversion's "-personal-1" can take the final slug to 120 characters.
_MAX_SLUG_LENGTH = 100

# Numbered suffixes keep a common slug readable.
_NUMBERED_SLUG_ATTEMPTS = 20

# A handful of per-account failures in a row (bad data, not the database) is
# tolerated; this many consecutive ones reads as the database itself being
# down, where retrying every remaining user is a doomed, logged call each —
# raise and let the next start retry the whole backfill instead.
_CONSECUTIVE_CREATE_FAILURE_LIMIT = 3


def _sanitize_slug(raw: str) -> str:
    """Convert a string to a URL-safe slug: lowercase, alphanumeric + hyphens."""
    slug = re.sub(r"[^a-z0-9-]", "-", raw.lower().strip())
    slug = re.sub(r"-+", "-", slug).strip("-")
    slug = slug[:_MAX_SLUG_LENGTH].rstrip("-")
    return slug or "user"


async def _resolve_unique_slug(desired: str, client: Prisma | None = None) -> str:
    """Return *desired* if no Organization or alias uses it yet, else a suffixed
    one. Inside a transaction, give it the transaction's *client*."""
    db = client or prisma
    candidates = [
        desired,
        *(f"{desired}-{i}" for i in range(1, _NUMBERED_SLUG_ATTEMPTS + 1)),
        # For the 22nd account on a common base, such as the email name "info".
        f"{desired}-{uuid4().hex[:8]}",
    ]
    for candidate in candidates:
        org = await db.organization.find_unique(where={"slug": candidate})
        alias = await db.organizationalias.find_unique(where={"aliasSlug": candidate})
        if org is None and alias is None:
            return candidate

    raise RuntimeError(
        f"Could not resolve a unique slug for '{desired}' "
        f"after {len(candidates)} attempts"
    )


# ---------------------------------------------------------------------------
# Single-user personal-org bootstrap (sign-up + conversion)
# ---------------------------------------------------------------------------


async def create_personal_org(
    user_id: str,
    slug_base: str,
    display_name: str,
    replaces_org_id: str | None = None,
    check_first: Callable[[Prisma], Awaitable[None]] | None = None,
    on_converted: Callable[[Prisma], Awaitable[object]] | None = None,
) -> Organization:
    """Create a personal Organization for *user_id* with all baseline records.

    Creates, in a single transaction: the Organization (``isPersonal``), an
    owner ``OrgMember`` (owner + admin, ACTIVE), a default ``Team`` with an
    owner ``TeamMember``, an ``OrganizationProfile``, a FREE seat assignment,
    and a zero ``OrgBalance`` row. Shared by the sign-up bootstrap and by org
    conversion so every path produces the exact same record shape the backfill
    (``create_orgs_for_existing_users``) creates.

    Wrapping everything in one transaction is what makes the sign-up race safe:
    two concurrent first-requests for the same user collide on the
    ``Organization_one_personal_per_user`` index (and usually on
    ``Organization.slug`` too, unless the slug came from a random suffix).
    Because Postgres blocks the loser's insert until the winner
    commits, by the time the loser sees ``UniqueViolationError`` the winner's
    org *and* member (same tx) are already visible.

    *check_first* runs as the transaction's first statement, so a refusal
    leaves nothing written.

    *replaces_org_id* is the user's personal org being converted: it becomes a
    team org with a zero balance in this same transaction. *on_converted* then
    runs in it too, for the writes that go with the conversion.

    Raises:
        UniqueViolationError: if the resolved slug was taken concurrently. The
            caller decides whether that means "already bootstrapped" or "retry".
        ValueError: if *replaces_org_id* is no longer a personal org.
    """
    slug = await _resolve_unique_slug(slug_base)

    async with transaction() as tx:
        if check_first is not None:
            await check_first(tx)
        if replaces_org_id is not None:
            # First: the old org holds the user's one-personal-org index slot.
            flipped = await tx.organization.update_many(
                where={"id": replaces_org_id, "isPersonal": True, "deletedAt": None},
                data={"isPersonal": False},
            )
            if flipped != 1:
                raise ValueError("Organization is already a team org")
            # The team org starts at zero; the owner keeps their own wallet.
            await tx.orgbalance.update_many(
                where={"orgId": replaces_org_id}, data={"balance": 0}
            )
            if on_converted is not None:
                await on_converted(tx)

        org = await tx.organization.create(
            data={
                "name": display_name,
                "slug": slug,
                "isPersonal": True,
                "bootstrapUserId": user_id,
            }
        )

        await tx.orgmember.create(
            data={
                "orgId": org.id,
                "userId": user_id,
                "isOwner": True,
                "isAdmin": True,
                "status": OrgMemberStatus.ACTIVE,
            }
        )

        workspace = await tx.team.create(
            data={
                "name": PERSONAL_DEFAULT_TEAM_NAME,
                "orgId": org.id,
                "isDefault": True,
                "joinPolicy": TeamJoinPolicy.OPEN,
                "createdByUserId": user_id,
            }
        )

        await tx.teammember.create(
            data={
                "teamId": workspace.id,
                "userId": user_id,
                "isAdmin": True,
                "status": OrgMemberStatus.ACTIVE,
            }
        )

        await tx.organizationprofile.create(
            data={
                "organizationId": org.id,
                "username": slug,
                "displayName": display_name,
            }
        )

        await tx.organizationseatassignment.create(
            data={
                "organizationId": org.id,
                "userId": user_id,
                "seatType": SeatType.FREE,
                "status": SeatStatus.ACTIVE,
                "assignedByUserId": user_id,
            }
        )

        # Zero-balance row so credit operations don't need an upsert.
        await tx.orgbalance.create(data={"orgId": org.id, "balance": 0})

    return org


async def _derive_personal_org_identity(user_id: str) -> tuple[str, str]:
    """Return ``(slug_base, display_name)`` for *user_id*'s personal org.

    Mirrors the backfill's precedence so app- and migration-created orgs look
    consistent: slug from Profile.username → User.name → email local-part →
    ``user-{id[:8]}``; display name from Profile.name → User.name → local-part.
    """
    user = await prisma.user.find_unique(where={"id": user_id})
    profile = await prisma.profile.find_unique(where={"userId": user_id})

    email = (user.email if user else "") or ""
    user_name = user.name if user else None
    profile_username = profile.username if profile else None
    profile_name = profile.name if profile else None
    local_part = email.split("@")[0] if email else ""

    if profile_username:
        slug_base = _sanitize_slug(profile_username)
    elif user_name:
        slug_base = _sanitize_slug(user_name)
    elif local_part:
        slug_base = _sanitize_slug(local_part)
    else:
        slug_base = f"user-{user_id[:8]}"

    display_name = profile_name or user_name or local_part or "user"
    return slug_base, display_name


async def _soft_delete_blocking_orphan(user_id: str) -> bool:
    """Clear a legacy ORPHAN blocking *user_id*'s one-personal-per-user slot.

    An orphan is a live personal org carrying this user's ``bootstrapUserId``
    with no owner membership (pre-transaction partial create): it occupies the
    partial unique index while staying invisible to every membership-based
    re-check, so creation retries can never succeed until it is cleared. The
    org is unusable by definition — no member can resolve it — so soft-deleting
    it loses nothing. Returns True if one was cleared.
    """
    orphan = await prisma.organization.find_first(
        where={
            "isPersonal": True,
            "deletedAt": None,
            "bootstrapUserId": user_id,
            "Members": {"none": {"isOwner": True}},
        }
    )
    if orphan is None:
        return False
    logger.warning(
        f"Soft-deleting orphan personal org {orphan.id} (no owner membership) "
        f"blocking user {user_id}"
    )
    await prisma.organization.update(
        where={"id": orphan.id},
        data={"deletedAt": datetime.now(timezone.utc)},
    )
    return True


async def _find_owned_personal_org(user_id: str):
    """Return *user_id*'s owned, non-deleted personal-org membership, or None.

    Ordered oldest-first so every path that resolves "the" personal org agrees
    on the same canonical one when a user briefly has more than one — matching
    ``get_request_context`` (auth) and ``_find_personal_org_member`` (orgs.db).
    """
    return await prisma.orgmember.find_first(
        where={
            "userId": user_id,
            "isOwner": True,
            "Org": {"is": {"isPersonal": True, "deletedAt": None}},
        },
        order={"createdAt": "asc"},
    )


async def personal_org_tenancy(user_id: str) -> tuple[str, str | None]:
    """*user_id*'s personal org and its default team, bootstrapping the org first
    if the user has none. The default team is the one the database sends a
    personal org's rows to (`personal_default_team_id`): its oldest live team
    marked default.

    Raises:
        RuntimeError: the personal org could not be created.
    """
    member = await _find_owned_personal_org(user_id)
    if member is None:
        await ensure_personal_org(user_id)
        member = await _find_owned_personal_org(user_id)
    if member is None:
        raise RuntimeError(f"User {user_id} has no personal organization")
    team = await prisma.team.find_first(
        where={"orgId": member.orgId, "isDefault": True, "archivedAt": None},
        order=[{"createdAt": "asc"}, {"id": "asc"}],
    )
    return member.orgId, team.id if team else None


async def has_personal_org(user_id: str) -> bool:
    """Whether *user_id* owns its personal org yet.

    A new account gets it from its first request (``ensure_personal_org``), and
    nothing org-scoped can be stored before then.
    """
    return await _find_owned_personal_org(user_id) is not None


async def ensure_personal_org(user_id: str) -> bool:
    """Ensure *user_id* owns a personal Organization; create one if missing.

    Idempotent and race-safe. If the user already owns a personal org this is a
    no-op. Otherwise it bootstraps one via ``create_personal_org``.

    Returns ``True`` only when this call created the org, so exactly one of any
    number of concurrent callers sees ``True`` for a given user.

    On ``UniqueViolationError`` there are two possibilities, distinguished by a
    re-check (same pattern as ``data.profile.ensure_profile``): a concurrent
    first-request already bootstrapped this user (done), or the resolved slug
    collided with a *different* user's org (loop and retry — ``_resolve_unique_slug``
    now sees the taken slug and picks a fresh suffix).

    Unlike the best-effort marketplace Profile, this must NOT be swallowed: a
    user with no org cannot use any org-scoped endpoint, so a persistent failure
    propagates and fails the request loudly rather than bricking the account.
    """
    if await _find_owned_personal_org(user_id) is not None:
        return False

    slug_base, display_name = await _derive_personal_org_identity(user_id)

    for _ in range(3):
        try:
            await create_personal_org(user_id, slug_base, display_name)
            return True
        except UniqueViolationError:
            existing = await _find_owned_personal_org(user_id)
            if existing is not None:
                # A concurrent request bootstrapped this user first.
                logger.debug("Personal org for user %s created concurrently", user_id)
                return False
            # A legacy orphan holding this user's index slot blocks every
            # retry — clear it so the next attempt can succeed. Otherwise
            # the slug collided with a *different* user; retry either way.
            await _soft_delete_blocking_orphan(user_id)

    raise RuntimeError(
        f"Failed to bootstrap a personal organization for user {user_id} after "
        "retries — the account has no usable organization context."
    )


async def create_orgs_for_existing_users(
    renew_lock: _RenewLock | None = None,
) -> int:
    """Create a personal Organization for every user that lacks one.

    Idempotent and safe under concurrent multi-pod startup. The ``NOT EXISTS``
    query is only a snapshot taken before the loop begins; by the time a given
    user is reached another pod (or an interrupted earlier run) may already
    have bootstrapped them. So each user is re-checked immediately before
    creation, and a ``UniqueViolationError`` — including one raised by the
    ``Organization_one_personal_per_user`` partial index when another writer
    wins the race — is treated as a clean skip rather than crashing startup.
    This is what turns the double-run that produced duplicate personal orgs
    into a no-op on the second pod.

    When *renew_lock* is provided it is called every ``_LOCK_RENEW_EVERY``
    users so the distributed bootstrap lock never lapses across a long loop.
    If the lock has been lost ``renew_lock`` raises, aborting the loop
    immediately so the next pod's fresh run is the sole writer.

    A single account's creation failure is logged and skipped so it does not
    cost every account after it; ``_CONSECUTIVE_CREATE_FAILURE_LIMIT`` of them
    in a row is read as the database itself being unavailable and re-raised,
    so the loop does not grind a doomed call through every remaining user.

    Returns the number of orgs created.
    """
    # Find users who are NOT yet an owner of any personal org
    users_without_org = await prisma.query_raw(
        """
        SELECT u."id", u."email", u."name", u."stripeCustomerId", u."topUpConfig",
               p."username" AS profile_username, p."name" AS profile_name,
               p."description" AS profile_description,
               p."avatarUrl" AS profile_avatar_url,
               p."links" AS profile_links
        FROM "User" u
        LEFT JOIN "Profile" p ON p."userId" = u."id"
        WHERE NOT EXISTS (
            SELECT 1 FROM "OrgMember" om
            JOIN "Organization" o ON o."id" = om."orgId"
            WHERE om."userId" = u."id" AND om."isOwner" = true AND o."isPersonal" = true AND o."deletedAt" IS NULL
        )
        """,
    )

    if not users_without_org:
        logger.info("Org migration: all users already have personal orgs")
        return 0

    logger.info(
        f"Org migration: creating personal orgs for {len(users_without_org)} users"
    )

    created = 0
    consecutive_failures = 0
    for processed, row in enumerate(users_without_org, start=1):
        user_id: str = row["id"]

        # Renew BEFORE the re-check so skip-heavy re-runs (most users already
        # bootstrapped — exactly the second-wave scenario) still keep the lock
        # alive; counting only creates would let a long skip streak expire it.
        if renew_lock is not None and processed % _LOCK_RENEW_EVERY == 0:
            await renew_lock()

        # Re-check against the live table — the snapshot above can be stale by
        # the time we reach this user, so skip anyone bootstrapped since.
        if await _find_owned_personal_org(user_id) is not None:
            consecutive_failures = 0
            continue

        # One account's failure must not hold back everyone after it; the
        # account gets its org on its next request, or on the next start.
        try:
            if await _get_or_create_backfill_org(row):
                created += 1
            consecutive_failures = 0
        except Exception:
            logger.error(
                f"Org migration: could not bootstrap a personal org for user "
                f"{user_id}; skipping",
                exc_info=True,
            )
            consecutive_failures += 1
            if consecutive_failures >= _CONSECUTIVE_CREATE_FAILURE_LIMIT:
                raise

    logger.info(f"Org migration: created {created} personal orgs")
    return created


async def _get_or_create_backfill_org(row: dict) -> bool:
    """Bootstrap one backfill row's personal org; True if this call created it.

    Mirrors ``ensure_personal_org``'s race handling: on ``UniqueViolationError``
    re-check whether the user now owns a personal org — a concurrent writer won
    (skip, return False) — versus a slug clash with a *different* user (retry
    with a fresh suffix). Raises if creation keeps failing, so the caller can
    report the stuck user.
    """
    user_id: str = row["id"]
    for _ in range(3):
        try:
            await _create_backfill_org(row)
            return True
        except UniqueViolationError:
            if await _find_owned_personal_org(user_id) is not None:
                logger.debug(
                    "Org migration: user %s bootstrapped concurrently, skipping",
                    user_id,
                )
                return False
            # A legacy orphan holding this user's index slot blocks every
            # retry — clear it so the next attempt can succeed. Otherwise
            # the slug collided with a *different* user; retry either way.
            await _soft_delete_blocking_orphan(user_id)
    raise RuntimeError(
        f"Org migration: failed to bootstrap a personal organization for user "
        f"{user_id} after retries"
    )


async def _create_backfill_org(row: dict) -> None:
    """Create the Organization + baseline records for one backfill row.

    Unlike ``create_personal_org`` this also carries the billing
    (``stripeCustomerId``/``topUpConfig``) and store-profile enrichment the
    backfill sources from its ``query_raw`` JOIN. Raises ``UniqueViolationError``
    if the resolved slug or the one-personal-per-user index is already taken.
    """
    user_id: str = row["id"]
    email: str = row["email"]
    profile_username: str | None = row.get("profile_username")
    profile_name: str | None = row.get("profile_name")
    user_name: str | None = row.get("name")

    # Determine slug: Profile.username → sanitized User.name → email local part → user-{id[:8]}
    if profile_username:
        desired_slug = _sanitize_slug(profile_username)
    elif user_name:
        desired_slug = _sanitize_slug(user_name)
    else:
        local_part = email.split("@")[0] if email else ""
        desired_slug = (
            _sanitize_slug(local_part) if local_part else f"user-{user_id[:8]}"
        )

    slug = await _resolve_unique_slug(desired_slug)

    display_name = profile_name or user_name or email.split("@")[0]

    # Create Organization — only include optional JSON fields when non-None
    org_data: OrganizationCreateInput = {
        "name": display_name,
        "slug": slug,
        "isPersonal": True,
        "bootstrapUserId": user_id,
    }
    if row.get("stripeCustomerId"):
        org_data["stripeCustomerId"] = row["stripeCustomerId"]
    if row.get("topUpConfig"):
        # query_raw returns Json columns as parsed Python objects; prisma
        # create() requires them re-wrapped as Json, not raw dict/list.
        org_data["topUpConfig"] = SafeJson(row["topUpConfig"])

    # All-or-nothing like create_personal_org: a partial create (org row
    # without its owner membership) would be invisible to every re-check —
    # they look for the OrgMember — while the one-personal-per-user index
    # blocks re-creation, permanently wedging the user.
    async with transaction() as tx:
        org = await tx.organization.create(data=org_data)

        # Create OrgMember (owner)
        await tx.orgmember.create(
            data={
                "Org": {"connect": {"id": org.id}},
                "User": {"connect": {"id": user_id}},
                "isOwner": True,
                "isAdmin": True,
                "status": OrgMemberStatus.ACTIVE,
            }
        )

        # Create default Team
        workspace = await tx.team.create(
            data={
                "name": PERSONAL_DEFAULT_TEAM_NAME,
                "Org": {"connect": {"id": org.id}},
                "isDefault": True,
                "joinPolicy": TeamJoinPolicy.OPEN,
                "createdByUserId": user_id,
            }
        )

        # Create TeamMember
        await tx.teammember.create(
            data={
                "Team": {"connect": {"id": workspace.id}},
                "User": {"connect": {"id": user_id}},
                "isAdmin": True,
                "status": OrgMemberStatus.ACTIVE,
            }
        )

        # Create OrganizationProfile (from user's Profile if exists)
        profile_data: OrganizationProfileCreateInput = {
            "Organization": {"connect": {"id": org.id}},
            "username": slug,
            "displayName": display_name,
        }
        if row.get("profile_avatar_url"):
            profile_data["avatarUrl"] = row["profile_avatar_url"]
        if row.get("profile_description"):
            profile_data["bio"] = row["profile_description"]
        if row.get("profile_links"):
            # Profile.links is a Json column; query_raw hands it back as a
            # parsed Python object, so re-wrap for prisma create(). Without
            # this, any user with a populated store profile crashes the
            # whole startup migration.
            profile_data["socialLinks"] = SafeJson(row["profile_links"])

        await tx.organizationprofile.create(data=profile_data)

        # Create seat assignment (FREE seat for personal org)
        await tx.organizationseatassignment.create(
            data={
                "organizationId": org.id,
                "userId": user_id,
                "seatType": SeatType.FREE,
                "status": SeatStatus.ACTIVE,
                "assignedByUserId": user_id,
            }
        )

    # Log if slug diverged from desired (collision resolution)
    if slug != desired_slug:
        logger.info(
            f"Org migration: slug collision for user {user_id} — "
            f"desired '{desired_slug}', assigned '{slug}'"
        )


async def migrate_org_balances() -> int:
    """Copy UserBalance rows into OrgBalance for personal orgs that lack one.

    Returns the number of balances migrated.
    """
    result = await prisma.execute_raw(
        """
        INSERT INTO "OrgBalance" ("orgId", "balance", "updatedAt")
        SELECT o."id", ub."balance", ub."updatedAt"
        FROM "UserBalance" ub
        JOIN "OrgMember" om ON om."userId" = ub."userId" AND om."isOwner" = true
        JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" = true AND o."deletedAt" IS NULL
        WHERE NOT EXISTS (
            SELECT 1 FROM "OrgBalance" ob WHERE ob."orgId" = o."id"
        )
        ON CONFLICT ("orgId") DO NOTHING
        """
    )
    logger.info(f"Org migration: migrated {result} org balances")
    return result


async def migrate_credit_transactions() -> int:
    """Copy CreditTransaction rows into OrgCreditTransaction for personal orgs.

    Only copies transactions that haven't been migrated yet (by checking for
    matching transactionKey + orgId).

    Returns the number of transactions migrated.
    """
    result = await prisma.execute_raw(
        """
        INSERT INTO "OrgCreditTransaction"
            ("transactionKey", "createdAt", "orgId", "initiatedByUserId",
             "amount", "type", "runningBalance", "isActive", "metadata")
        SELECT
            ct."transactionKey", ct."createdAt", o."id", ct."userId",
            ct."amount", ct."type", ct."runningBalance", ct."isActive", ct."metadata"
        FROM "CreditTransaction" ct
        JOIN "OrgMember" om ON om."userId" = ct."userId" AND om."isOwner" = true
        JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" = true AND o."deletedAt" IS NULL
        WHERE NOT EXISTS (
            SELECT 1 FROM "OrgCreditTransaction" oct
            WHERE oct."transactionKey" = ct."transactionKey" AND oct."orgId" = o."id"
        )
        ON CONFLICT ("transactionKey", "orgId") DO NOTHING
        """
    )
    logger.info(f"Org migration: migrated {result} credit transactions")
    return result


async def _assign_team_tenancy(
    table_sql: "LiteralString", renew_lock: _RenewLock | None = None
) -> int:
    """Assign organizationId + teamId on a single table's unassigned rows."""
    updated = await prisma.execute_raw(table_sql)
    if renew_lock is not None:
        await renew_lock()
    return updated


async def _assign_org_tenancy(
    table_sql: "LiteralString", renew_lock: _RenewLock | None = None
) -> int:
    """Assign organizationId on a single table's unassigned rows."""
    updated = await prisma.execute_raw(table_sql)
    if renew_lock is not None:
        await renew_lock()
    return updated


async def _assign_team_tenancy_batched(
    table_name: str,
    batch_sql: "LiteralString",
    renew_lock: _RenewLock | None = None,
) -> int:
    """Run a LIMIT-batched tenancy UPDATE until no assignable rows remain.

    Large tables (executions, chat sessions) cannot be updated in one
    statement: a full-table UPDATE exceeds the platform's statement timeout
    (Supabase kills it at 2 minutes — this is what failed the dev deploy).
    ``batch_sql`` must limit itself via a subquery that only selects rows
    its own JOIN will match, so every selected row updates and the loop is
    guaranteed to terminate — rows whose user has no personal org are never
    selected and can't spin it. Each pass is idempotent
    (``organizationId IS NULL`` filter), so an interrupted run resumes
    cleanly on the next startup.
    """
    total = 0
    while True:
        updated = await prisma.execute_raw(batch_sql)
        if renew_lock is not None:
            await renew_lock()
        if updated == 0:
            return total
        total += updated
        logger.info(
            f"Org migration: assigned {total} {table_name} rows so far (batched)"
        )


async def assign_resources_to_teams(
    renew_lock: _RenewLock | None = None,
) -> dict[str, int]:
    """Set organizationId and teamId on all tenant-bound rows that lack them.

    Uses the user's personal org and its default workspace.

    Returns a dict of table_name -> rows_updated.
    """
    results: dict[str, int] = {}

    # --- Tables needing both organizationId + teamId ---

    results["AgentGraph"] = await _assign_team_tenancy(
        """
        UPDATE "AgentGraph" t
        SET "organizationId" = o."id", "teamId" = w."id"
        FROM "OrgMember" om
        JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" = true AND o."deletedAt" IS NULL
        JOIN "Team" w ON w."orgId" = o."id" AND w."isDefault" = true
        WHERE t."userId" = om."userId" AND om."isOwner" = true AND t."organizationId" IS NULL
        """,
        renew_lock=renew_lock,
    )

    results["AgentGraphExecution"] = await _assign_team_tenancy_batched(
        "AgentGraphExecution",
        """
        UPDATE "AgentGraphExecution" t
        SET "organizationId" = o."id", "teamId" = w."id"
        FROM "OrgMember" om
        JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" = true AND o."deletedAt" IS NULL
        JOIN "Team" w ON w."orgId" = o."id" AND w."isDefault" = true
        WHERE t."userId" = om."userId" AND om."isOwner" = true
          AND t."id" IN (
              SELECT t2."id"
              FROM "AgentGraphExecution" t2
              JOIN "OrgMember" om2
                ON om2."userId" = t2."userId" AND om2."isOwner" = true
              JOIN "Organization" o2
                ON o2."id" = om2."orgId" AND o2."isPersonal" = true AND o2."deletedAt" IS NULL
              JOIN "Team" w2
                ON w2."orgId" = o2."id" AND w2."isDefault" = true
              WHERE t2."organizationId" IS NULL
              LIMIT 10000
          )
        """,
        renew_lock=renew_lock,
    )

    results["ChatSession"] = await _assign_team_tenancy_batched(
        "ChatSession",
        """
        UPDATE "ChatSession" t
        SET "organizationId" = o."id", "teamId" = w."id"
        FROM "OrgMember" om
        JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" = true AND o."deletedAt" IS NULL
        JOIN "Team" w ON w."orgId" = o."id" AND w."isDefault" = true
        WHERE t."userId" = om."userId" AND om."isOwner" = true
          AND t."id" IN (
              SELECT t2."id"
              FROM "ChatSession" t2
              JOIN "OrgMember" om2
                ON om2."userId" = t2."userId" AND om2."isOwner" = true
              JOIN "Organization" o2
                ON o2."id" = om2."orgId" AND o2."isPersonal" = true AND o2."deletedAt" IS NULL
              JOIN "Team" w2
                ON w2."orgId" = o2."id" AND w2."isDefault" = true
              WHERE t2."organizationId" IS NULL
              LIMIT 10000
          )
        """,
        renew_lock=renew_lock,
    )

    results["AgentPreset"] = await _assign_team_tenancy(
        """
        UPDATE "AgentPreset" t
        SET "organizationId" = o."id", "teamId" = w."id"
        FROM "OrgMember" om
        JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" = true AND o."deletedAt" IS NULL
        JOIN "Team" w ON w."orgId" = o."id" AND w."isDefault" = true
        WHERE t."userId" = om."userId" AND om."isOwner" = true AND t."organizationId" IS NULL
        """,
        renew_lock=renew_lock,
    )

    results["Expert"] = await _assign_team_tenancy(
        """
        UPDATE "Expert" t
        SET "organizationId" = o."id", "teamId" = w."id"
        FROM "OrgMember" om
        JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" = true AND o."deletedAt" IS NULL
        JOIN "Team" w ON w."orgId" = o."id" AND w."isDefault" = true
        WHERE t."ownerUserId" = om."userId" AND om."isOwner" = true
          AND t."isTemplate" = false AND t."organizationId" IS NULL
        """,
        renew_lock=renew_lock,
    )

    results["LibraryAgent"] = await _assign_team_tenancy(
        """
        UPDATE "LibraryAgent" t
        SET "organizationId" = o."id", "teamId" = w."id"
        FROM "OrgMember" om
        JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" = true AND o."deletedAt" IS NULL
        JOIN "Team" w ON w."orgId" = o."id" AND w."isDefault" = true
        WHERE t."userId" = om."userId" AND om."isOwner" = true AND t."organizationId" IS NULL
        """,
        renew_lock=renew_lock,
    )

    results["LibraryFolder"] = await _assign_team_tenancy(
        """
        UPDATE "LibraryFolder" t
        SET "organizationId" = o."id", "teamId" = w."id"
        FROM "OrgMember" om
        JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" = true AND o."deletedAt" IS NULL
        JOIN "Team" w ON w."orgId" = o."id" AND w."isDefault" = true
        WHERE t."userId" = om."userId" AND om."isOwner" = true AND t."organizationId" IS NULL
        """,
        renew_lock=renew_lock,
    )

    results["IntegrationWebhook"] = await _assign_team_tenancy(
        """
        UPDATE "IntegrationWebhook" t
        SET "organizationId" = o."id", "teamId" = w."id"
        FROM "OrgMember" om
        JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" = true AND o."deletedAt" IS NULL
        JOIN "Team" w ON w."orgId" = o."id" AND w."isDefault" = true
        WHERE t."userId" = om."userId" AND om."isOwner" = true AND t."organizationId" IS NULL
        """,
        renew_lock=renew_lock,
    )

    # A key acts in its restriction, so it is restricted to the team it moves to.
    results["APIKey"] = await _assign_team_tenancy(
        """
        UPDATE "APIKey" t
        SET "organizationId" = o."id", "teamId" = w."id", "teamIdRestriction" = w."id"
        FROM "OrgMember" om
        JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" = true AND o."deletedAt" IS NULL
        JOIN "Team" w ON w."orgId" = o."id" AND w."isDefault" = true
        WHERE t."userId" = om."userId" AND om."isOwner" = true AND t."organizationId" IS NULL
        """,
        renew_lock=renew_lock,
    )

    results["UserNotificationBatch"] = await _assign_team_tenancy(
        """
        UPDATE "UserNotificationBatch" t
        SET "organizationId" = o."id", "teamId" = w."id"
        FROM "OrgMember" om
        JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" = true AND o."deletedAt" IS NULL
        JOIN "Team" w ON w."orgId" = o."id" AND w."isDefault" = true
        WHERE t."userId" = om."userId" AND om."isOwner" = true AND t."organizationId" IS NULL
        """,
        renew_lock=renew_lock,
    )

    # --- Tables needing only organizationId ---

    results["BuilderSearchHistory"] = await _assign_org_tenancy(
        """
        UPDATE "BuilderSearchHistory" t
        SET "organizationId" = o."id"
        FROM "OrgMember" om
        JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" = true AND o."deletedAt" IS NULL
        WHERE t."userId" = om."userId" AND om."isOwner" = true AND t."organizationId" IS NULL
        """,
        renew_lock=renew_lock,
    )

    results["PendingHumanReview"] = await _assign_org_tenancy(
        """
        UPDATE "PendingHumanReview" t
        SET "organizationId" = o."id"
        FROM "OrgMember" om
        JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" = true AND o."deletedAt" IS NULL
        WHERE t."userId" = om."userId" AND om."isOwner" = true AND t."organizationId" IS NULL
        """,
        renew_lock=renew_lock,
    )

    for table_name, count in results.items():
        if count > 0:
            logger.info(f"Org migration: assigned {count} {table_name} rows")

    return results


async def migrate_store_listings() -> int:
    """Set owningOrgId on StoreListings that lack it.

    Runs after ``assign_resources_to_teams``: the database refuses a listing
    whose workflow is not already in the listing's organization. A listing
    whose workflow sits in another organization keeps no organization and is
    counted, so one such row cannot stop the rest of the bootstrap.

    Returns the number of listings migrated.
    """
    result = await prisma.execute_raw(
        """
        UPDATE "StoreListing" sl
        SET "owningOrgId" = o."id"
        FROM "OrgMember" om
        JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" = true AND o."deletedAt" IS NULL
        WHERE sl."owningUserId" = om."userId"
          AND om."isOwner" = true
          AND sl."owningOrgId" IS NULL
          AND EXISTS (
              SELECT 1 FROM "AgentGraph" graph
              WHERE graph."id" = sl."agentGraphId"
                AND graph."organizationId" = o."id"
          )
        """
    )
    if result > 0:
        logger.info(f"Org migration: assigned {result} store listings to orgs")
    await _warn_about_listings_left_without_an_org()
    return result


async def _warn_about_listings_left_without_an_org() -> None:
    """Name why listings are still without an org, with a few of their ids,
    so whoever reads the start-up log can find and fix them."""
    rows = await prisma.query_raw(
        """
        SELECT count(*)::int AS "total",
               count(*) FILTER (WHERE personal."id" IS NULL)::int AS "noPersonalOrg",
               (array_agg(sl."id" ORDER BY sl."id"))[1:5] AS "sample"
        FROM "StoreListing" sl
        LEFT JOIN LATERAL (
            SELECT o."id"
            FROM "OrgMember" om
            JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" = true AND o."deletedAt" IS NULL
            WHERE om."userId" = sl."owningUserId" AND om."isOwner" = true
            LIMIT 1
        ) personal ON true
        WHERE sl."owningOrgId" IS NULL
        """
    )
    if not rows or not rows[0]["total"]:
        return
    total, no_personal_org = rows[0]["total"], rows[0]["noPersonalOrg"]
    logger.warning(
        f"Org migration: {total} store listings still have no org: "
        f"{no_personal_org} whose owner has no personal org, "
        f"{total - no_personal_org} whose workflow is not in the owner's personal org. "
        f"First ids: {', '.join(rows[0]['sample'] or [])}"
    )


async def assign_store_listing_versions(
    renew_lock: _RenewLock | None = None,
) -> int:
    """Give each listing version its workflow's org and team.

    Runs after ``migrate_store_listings``: a version takes an org only when
    its listing is already in its workflow's org.
    """
    updated = await _assign_org_tenancy(
        """
        UPDATE "StoreListingVersion" slv
        SET "organizationId" = o."id", "teamId" = graph."teamId"
        FROM "AgentGraph" graph
        JOIN "Organization" o ON o."id" = graph."organizationId" AND o."deletedAt" IS NULL,
             "StoreListing" listing
        WHERE graph."id" = slv."agentGraphId"
          AND graph."version" = slv."agentGraphVersion"
          AND listing."id" = slv."storeListingId"
          AND listing."owningOrgId" = graph."organizationId"
          AND graph."organizationId" IS NOT NULL
          AND graph."teamId" IS NOT NULL
          AND (slv."organizationId" IS NULL OR slv."teamId" IS NULL)
        """,
        renew_lock=renew_lock,
    )
    if updated > 0:
        logger.info(f"Org migration: assigned {updated} StoreListingVersion rows")
    return updated


async def create_store_listing_aliases() -> int:
    """Create OrganizationAlias entries for published store listings.

    This ensures that marketplace URLs using the org slug continue to work.
    Only creates aliases for listings whose org slug matches the user's Profile
    username (which it should for personal orgs created from Profile.username).

    Returns the number of aliases created.
    """
    # DISTINCT ON dedupes within the statement (a user with several approved
    # listings yields the same alias N times — NOT EXISTS only checks the
    # table, not this statement's own rows), and ON CONFLICT covers the race
    # when several services run the backfill concurrently at startup. Either
    # duplicate previously raised a unique violation that crashed the whole
    # lifespan on any boot after listings existed.
    result = await prisma.execute_raw(
        """
        INSERT INTO "OrganizationAlias"
            ("id", "organizationId", "aliasSlug", "aliasType", "createdByUserId", "isRemovable")
        SELECT
            gen_random_uuid(),
            sub."orgId",
            sub."username",
            'MIGRATION',
            sub."bootstrapUserId",
            false
        FROM (
            SELECT DISTINCT ON (p."username")
                o."id" AS "orgId",
                p."username" AS "username",
                o."bootstrapUserId" AS "bootstrapUserId"
            FROM "StoreListing" sl
            JOIN "Organization" o ON o."id" = sl."owningOrgId"
            JOIN "Profile" p ON p."userId" = sl."owningUserId"
            WHERE sl."owningOrgId" IS NOT NULL
              AND sl."hasApprovedVersion" = true
              AND o."slug" != p."username"
        ) sub
        WHERE NOT EXISTS (
            SELECT 1 FROM "OrganizationAlias" oa
            WHERE oa."aliasSlug" = sub."username"
        )
        ON CONFLICT ("aliasSlug") DO NOTHING
        """
    )
    if result > 0:
        logger.info(f"Org migration: created {result} store listing aliases")
    return result


async def migrate_credentials_to_table(
    renew_lock: _RenewLock | None = None,
) -> int:
    """Copy each user's UserIntegrations blob credentials into
    IntegrationCredential rows (ownerType=USER, personal org).

    Big-bang per launch decision: the table becomes the org-aware source
    of truth; the encrypted blob is left untouched as the rollback
    artifact until prod-verified. Row ids reuse the credential's existing
    UUID so graph ``credentials_id`` references stay valid. Idempotent —
    ids already present in the table are skipped, so re-runs (every
    startup) only pick up blob credentials not yet copied.

    When *renew_lock* is provided it is called every ``_LOCK_RENEW_EVERY``
    users so the distributed bootstrap lock never lapses across this loop.
    If the lock has been lost ``renew_lock`` raises and the loop aborts.

    Returns the number of credential rows created.
    """
    from backend.data.user import read_integrations_record
    from backend.util.encryption import JSONCryptor

    cryptor = JSONCryptor()
    created = 0

    users = await prisma.user.find_many(where={"integrations": {"not": ""}})
    for processed, user in enumerate(users, start=1):
        # Renew up front so an early `continue` (undecryptable blob, no
        # credentials, deferred user) can't skip the renewal.
        if renew_lock is not None and processed % _LOCK_RENEW_EVERY == 0:
            await renew_lock()
        try:
            integrations = read_integrations_record(user.id, user.integrations)
        except UnreadableIntegrationsError:
            logger.error(
                f"Credential migration: cannot decrypt blob for user {user.id}; "
                "skipping (blob left untouched)"
            )
            continue

        if not integrations.credentials:
            continue

        org_row = await prisma.organization.find_first(
            where={
                "isPersonal": True,
                "deletedAt": None,
                "Members": {"some": {"userId": user.id, "isOwner": True}},
            },
            # Oldest-first LIVE org so credentials attach to the same canonical
            # personal org every other path resolves (see
            # _find_owned_personal_org). deletedAt matters: after the dedupe
            # migration soft-deletes duplicate losers, the oldest org for a
            # user may be a dead one no request path ever resolves.
            order={"createdAt": "asc"},
        )
        if org_row is None:
            # Personal org not bootstrapped yet — the next startup sweep
            # (after create_orgs_for_existing_users) will pick this up.
            logger.warning(
                f"Credential migration: no personal org for user {user.id}; deferring"
            )
            continue

        existing_rows = await prisma.integrationcredential.find_many(
            where={"id": {"in": [c.id for c in integrations.credentials]}}
        )
        existing_ids = {row.id for row in existing_rows}

        for cred in integrations.credentials:
            if cred.id in existing_ids:
                continue
            await prisma.integrationcredential.create(
                data={
                    "id": cred.id,
                    "organizationId": org_row.id,
                    "ownerType": CredentialOwnerType.USER,
                    "ownerId": user.id,
                    "provider": cred.provider,
                    "credentialType": cred.type,
                    "displayName": cred.title or cred.provider,
                    "encryptedPayload": cryptor.encrypt(cred.model_dump()),
                    "createdByUserId": user.id,
                }
            )
            created += 1

    if created:
        logger.info(f"Credential migration: copied {created} blob credentials to table")
    return created


async def _renew_migration_lock(
    redis: "AsyncRedisClient",
    lock_key: str,
    lock_token: str,
    lock_timeout: int,
) -> None:
    renewed = await redis.execute_command(
        "EVAL",
        _MIGRATION_LOCK_RENEW_SCRIPT,
        1,
        lock_key,
        lock_token,
        str(lock_timeout),
    )
    if renewed != 1:
        raise RuntimeError("Org migration lost the distributed bootstrap lock")


async def _release_migration_lock(
    redis: "AsyncRedisClient",
    lock_key: str,
    lock_token: str,
) -> bool:
    released = await redis.execute_command(
        "EVAL",
        _MIGRATION_LOCK_RELEASE_SCRIPT,
        1,
        lock_key,
        lock_token,
    )
    return released == 1


async def run_migration() -> None:
    """Orchestrate the full org bootstrap migration. Idempotent.

    Uses a Redis-based distributed lock so that only one pod runs the
    migration concurrently in multi-pod deployments.
    """
    from backend.data.redis_client import get_redis_async

    redis = await get_redis_async()
    lock_key = "org-migration-bootstrap-lock"
    lock_token = str(uuid4())
    lock_timeout = 300  # 5 min max

    # SET NX EX — acquire only if no other pod holds it
    acquired = await redis.set(lock_key, lock_token, nx=True, ex=lock_timeout)
    if not acquired:
        logger.info("Org migration: another pod holds the lock, skipping")
        return

    async def renew_lock() -> None:
        await _renew_migration_lock(redis, lock_key, lock_token, lock_timeout)

    try:
        start = time.monotonic()
        logger.info("Org migration: starting personal org bootstrap")

        orgs_created = await create_orgs_for_existing_users(renew_lock=renew_lock)
        await renew_lock()
        await migrate_org_balances()
        await renew_lock()
        await migrate_credit_transactions()
        await renew_lock()
        # Workflows, then listings, then listing versions: the database
        # refuses a listing whose workflow is not yet in its org.
        resource_counts = await assign_resources_to_teams(renew_lock=renew_lock)
        await renew_lock()
        await migrate_store_listings()
        await renew_lock()
        resource_counts["StoreListingVersion"] = await assign_store_listing_versions(
            renew_lock=renew_lock
        )
        await renew_lock()
        await create_store_listing_aliases()
        await renew_lock()
        await migrate_credentials_to_table(renew_lock=renew_lock)
        await renew_lock()

        total_resources = sum(resource_counts.values())
        elapsed = time.monotonic() - start

        logger.info(
            f"Org migration: complete in {elapsed:.2f}s — "
            f"{orgs_created} orgs created, {total_resources} resources assigned"
        )
    finally:
        try:
            await _release_migration_lock(redis, lock_key, lock_token)
        except Exception:
            pass
