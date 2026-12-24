"""A team organization's plan, as the entitlement check reads it.

Sales invoices a customer outside the product, then an AutoGPT admin sets the
organization's plan (``org_plan_admin.py``). The plan is the organization's
``OrganizationSubscription`` row: ``planTier``, ``status``, and the typed
``seats``, ``endsAt`` and ``note`` columns. It counts only while ``status`` is
``active`` and ``endsAt``, plus the installation's grace days
(``ORG_PLAN_GRACE_DAYS``, 0 by default), has not passed. Past that the plan
has ended and the organization is read-only until an admin extends or
replaces it (``org_plan_status.py``). ``seats`` caps the organization's
active members plus its pending invitations (``org_seats.py``).

Every process reads the same snapshot: the shared cache first, then the
database or the DatabaseManager. An admin's write starts the snapshot over at
once (:func:`forget_org_plan`); otherwise a change reaches every process within
``PLAN_CACHE_SECONDS``.
"""

import asyncio
import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Literal

from prisma import Prisma
from prisma.models import Organization, OrganizationSubscription, OrgMember, User
from pydantic import BaseModel

from backend.copilot.rate_limit import SubscriptionTier
from backend.data.db import prisma
from backend.data.db_accessors import org_plan_db
from backend.data.db_endpoints import db_endpoint
from backend.data.redis_helpers import as_str
from backend.util.cache import cached, coalesce_uncached_read
from backend.util.cache_redis import REDIS_OP_TIMEOUT_S, get_async_redis, get_redis
from backend.util.settings import Settings

logger = logging.getLogger(__name__)

# The one reader of the grace setting, so a test patches one place.
settings = Settings()

PLAN_CACHE_SECONDS = 60
# The shape of the snapshot, part of its cache key: bump it whenever
# OrgPlanSnapshot's fields change, so no read finds one of the old shape.
_SNAPSHOT_SHAPE = 2
# A generation outlives any snapshot cached under it.
_GENERATION_SECONDS = 24 * 60 * 60
ACTIVE_STATUS = "active"
PlanStatus = Literal["active", "canceled"]
# Where an ended plan's refusal sends a reader (``query_renewal_role``).
RenewalRole = Literal["renewer", "member", "outsider"]
# The tiers a plan can give; NO_TIER and TRIAL are personal states only.
PLAN_TIERS = (
    SubscriptionTier.BASIC,
    SubscriptionTier.PRO,
    SubscriptionTier.MAX,
    SubscriptionTier.BUSINESS,
    SubscriptionTier.ENTERPRISE,
)


def plan_grace_days() -> int:
    """Days a plan keeps full access after its end date (``ORG_PLAN_GRACE_DAYS``)."""
    return settings.config.org_plan_grace_days


def full_access_until(ends_at: datetime | None) -> datetime | None:
    """When a plan with this end date stops counting: the date plus the grace
    days. None without an end date."""
    return None if ends_at is None else ends_at + timedelta(days=plan_grace_days())


def end_has_passed(ends_at: datetime | None, now: datetime | None = None) -> bool:
    """Whether a plan with this end date has stopped counting. The one rule for
    it, also for a plan sold but not started (``org_customer_setup``)."""
    until = full_access_until(ends_at)
    return until is not None and until <= (now or datetime.now(timezone.utc))


class OrgPlan(BaseModel):
    tier: SubscriptionTier
    seats: int
    status: str
    ends_at: datetime | None
    note: str | None
    updated_at: datetime

    def full_access_until(self) -> datetime | None:
        """:func:`full_access_until` this plan's end date."""
        return full_access_until(self.ends_at)

    def counts(self, now: datetime | None = None) -> bool:
        """Whether the plan entitles the organization's members right now."""
        return self._in_force() and not end_has_passed(self.ends_at, now)

    def has_ended(self, now: datetime | None = None) -> bool:
        """Whether an active plan ran past its end date and grace days, which
        makes its organization read-only until the plan is extended or
        replaced. A canceled plan or one without a tier never ended: it was
        stopped, or never started."""
        return self._in_force() and end_has_passed(self.ends_at, now)

    def _in_force(self) -> bool:
        return self.status == ACTIVE_STATUS and self.tier in PLAN_TIERS


class OrgPlanSnapshot(BaseModel):
    """What the entitlement check needs to know about one organization."""

    org_id: str
    exists: bool
    is_personal: bool = False
    # Neither archived nor deleted.
    is_live: bool = False
    # Deleted, which takes it away from its members; an archived one stays
    # open to read.
    is_deleted: bool = False
    plan: OrgPlan | None = None
    # Features set for this organization apart from its tier, by entitlement
    # key (``backend.util.entitlements``): true or false beats the tier.
    feature_overrides: dict[str, bool] = {}

    def counting_plan(self, now: datetime | None = None) -> OrgPlan | None:
        return self.plan if self.plan is not None and self.plan.counts(now) else None

    def team_plan(self) -> OrgPlan | None:
        """The plan, when this is a live team organization's: the only kind
        whose end makes anything read-only or warns anyone."""
        if not self.exists or self.is_personal or not self.is_live:
            return None
        return self.plan

    def ended_plan(self, now: datetime | None = None) -> OrgPlan | None:
        """The plan that makes this organization read-only: a live team
        organization's plan, past its end date and grace days
        (:meth:`OrgPlan.has_ended`). The one plan-ended predicate: the
        banner (``org_plan_status``) and every gate (``entitlement``) ask
        it, each only with payments on, so they can't disagree."""
        plan = self.team_plan()
        return plan if plan is not None and plan.has_ended(now) else None

    def seat_limit(self, now: datetime | None = None) -> int:
        """Members plus pending invitations allowed: the plan's seats, or the
        owner alone while no plan counts."""
        plan = self.counting_plan(now)
        return max(1, plan.seats) if plan is not None else 1


async def get_org_plan_snapshot(org_id: str) -> OrgPlanSnapshot:
    """The organization's kind and plan, shared across processes.

    Cached under the organization's generation, which :func:`forget_org_plan`
    replaces after a change. A read that began before the change stores what it
    read under the old generation, where no later read looks, so it can't
    outlast the change. Without a readable generation the plan is read from the
    database: once for the callers that find it unreadable together, as a cached
    function's misses are read without theirs.
    """
    try:
        generation = await _plan_generation(org_id)
    except Exception as exc:
        logger.warning(f"Could not read the plan generation of org {org_id}: {exc!r}")
        return await coalesce_uncached_read(
            get_org_plan_snapshot,
            org_id,
            lambda: org_plan_db().query_org_plan_snapshot(org_id),
        )
    return await _snapshot_of_generation(org_id, generation, _SNAPSHOT_SHAPE)


def forget_org_plan(org_id: str) -> None:
    """Start the shared snapshot over after the plan or the organization
    changed: a new generation, under which no read made before it writes."""
    try:
        get_redis().set(
            _generation_key(org_id), uuid.uuid4().hex, ex=_GENERATION_SECONDS
        )
    except Exception:
        logger.warning(
            f"Could not start a new plan generation for org {org_id}", exc_info=True
        )


@cached(maxsize=4096, ttl_seconds=PLAN_CACHE_SECONDS, shared_cache=True)
async def _snapshot_of_generation(
    org_id: str, generation: str, shape: int
) -> OrgPlanSnapshot:
    """The snapshot as read during *generation* of the organization's plan, in
    this version's *shape*."""
    return await org_plan_db().query_org_plan_snapshot(org_id)


async def _plan_generation(org_id: str) -> str:
    """The organization's current generation, made when it has none: the read
    that finds none first sets it, and every read takes the one stored."""
    async with asyncio.timeout(REDIS_OP_TIMEOUT_S):
        redis = await get_async_redis()
        key = _generation_key(org_id)
        stored = as_str(await redis.get(key))
        if stored is None:
            await redis.set(key, uuid.uuid4().hex, nx=True, ex=_GENERATION_SECONDS)
            stored = as_str(await redis.get(key))
    if stored is None:
        raise LookupError(f"The plan generation of org {org_id} is gone")
    return stored


def _generation_key(org_id: str) -> str:
    # Keep this key as it is: servers of the version before and after a deploy
    # share it, so a change made through either drops both's snapshots.
    return f"org-plan-generation:v2:{org_id}"


@db_endpoint
async def query_org_plan_snapshot(org_id: str) -> OrgPlanSnapshot:
    """The uncached read behind :func:`get_org_plan_snapshot`."""
    return await read_org_plan_snapshot(prisma, org_id)


async def read_org_plan_snapshot(client: Prisma, org_id: str) -> OrgPlanSnapshot:
    """The organization's plan read through *client*, e.g. a transaction's."""
    org = await Organization.prisma(client).find_unique(
        where={"id": org_id}, include={"Subscription": True}
    )
    if org is None:
        return OrgPlanSnapshot(org_id=org_id, exists=False)
    return OrgPlanSnapshot(
        org_id=org_id,
        exists=True,
        is_personal=org.isPersonal,
        is_live=org.archivedAt is None and org.deletedAt is None,
        is_deleted=org.deletedAt is not None,
        plan=plan_from_row(org.Subscription),
        feature_overrides=feature_overrides_from_row(org.Subscription),
    )


@db_endpoint
async def query_active_membership(org_id: str, user_id: str) -> bool:
    """Whether *user_id* is an active member of *org_id*, read live."""
    member = await OrgMember.prisma().find_unique(
        where={"orgId_userId": {"orgId": org_id, "userId": user_id}}
    )
    return member is not None and member.status == "ACTIVE"


@db_endpoint
async def query_renewal_role(org_id: str, user_id: str) -> RenewalRole:
    """Where an ended plan's refusal sends *user_id*, by their membership of
    *org_id*, read live: a ``renewer`` is an active owner, admin or billing
    manager, whom the banner offers Renew; a ``member`` is any other active
    member; anyone else is an ``outsider``."""
    member = await OrgMember.prisma().find_unique(
        where={"orgId_userId": {"orgId": org_id, "userId": user_id}}
    )
    if member is None or member.status != "ACTIVE":
        return "outsider"
    if member.isOwner or member.isAdmin or member.isBillingManager:
        return "renewer"
    return "member"


async def query_owner_name(org_id: str) -> str | None:
    """Whom the banner asks *org_id*'s members to talk to about renewing its
    plan: its active owner's name, or their email when they have none. Read
    live."""
    owner = await _active_owner(org_id)
    if owner is None:
        return None
    return owner.name or owner.email


@db_endpoint
async def query_owner_display_name(org_id: str) -> str | None:
    """The display name of *org_id*'s active owner, which a refusal shows an
    active member, or None when they have none: a refusal never shows an
    email. Read live."""
    owner = await _active_owner(org_id)
    if owner is None:
        return None
    return (owner.name or "").strip() or None


@db_endpoint
async def query_org_name(org_id: str) -> str | None:
    """*org_id*'s name, which a refusal for work there shows someone with
    another organization open, or None when it has none. Read live."""
    org = await Organization.prisma().find_unique(where={"id": org_id})
    if org is None:
        return None
    return org.name.strip() or None


async def _active_owner(org_id: str) -> User | None:
    """The account of *org_id*'s longest-standing active owner."""
    owner = await OrgMember.prisma().find_first(
        where={"orgId": org_id, "isOwner": True, "status": "ACTIVE"},
        include={"User": True},
        order={"joinedAt": "asc"},
    )
    return owner.User if owner is not None else None


@db_endpoint
async def query_member_org_ids(user_id: str) -> list[str]:
    """Every organization *user_id* has a membership row in, whatever its
    status, read live, the one they joined most recently first. The
    entitlement check decides which of them counts."""
    members = await OrgMember.prisma().find_many(
        where={"userId": user_id}, order=[{"joinedAt": "desc"}, {"id": "desc"}]
    )
    return [member.orgId for member in members]


def plan_from_row(row: OrganizationSubscription | None) -> OrgPlan | None:
    """The plan a subscription row describes, or None when it names no tier."""
    if row is None or not row.planTier:
        return None
    try:
        tier = SubscriptionTier(row.planTier)
    except ValueError:
        logger.warning(
            f"Org {row.organizationId} has an unknown plan tier {row.planTier!r}"
        )
        return None
    return OrgPlan(
        tier=tier,
        seats=row.seats,
        status=row.status,
        ends_at=row.endsAt,
        note=row.note,
        updated_at=row.updatedAt,
    )


def feature_overrides_from_row(row: OrganizationSubscription | None) -> dict[str, bool]:
    """The explicit true and false values in the row's ``entitlements``.
    Anything else in that field says nothing, so the tier decides."""
    if row is None or not isinstance(row.entitlements, dict):
        return {}
    return {
        key: value for key, value in row.entitlements.items() if isinstance(value, bool)
    }
