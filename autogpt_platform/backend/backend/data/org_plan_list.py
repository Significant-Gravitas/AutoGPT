"""Every team organization that has a plan, as AutoGPT's staff list its customers."""

from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from prisma.errors import DataError
from pydantic import BaseModel, Field

from backend.copilot.rate_limit import SubscriptionTier
from backend.data.db import query_raw_with_schema
from backend.data.org_plan import (
    ACTIVE_STATUS,
    PLAN_TIERS,
    full_access_until,
    plan_grace_days,
)
from backend.data.org_plan_summary import OWNER_OF_ORG
from backend.util.models import MAX_PAGE
from backend.util.sql import escape_like

# How long before its last day a plan is listed as ending. The organization itself is
# warned later (``org_plan_status.ENDING_WARNING_DAYS``).
LISTED_AS_ENDING_DAYS = 30

# By its dates and status alone, whether or not payments are on here. ``active``,
# ``ending`` and ``grace`` count, as ``OrgPlan.counts`` has it.
ListedPlanState = Literal["active", "ending", "grace", "ended", "canceled"]


class OrgPlanSearch(BaseModel):
    """Sent in the body, as an address in the URL would reach the access logs."""

    # Out of its repr, and a name the error reports filter (``util/metrics.py``).
    name_or_email: str = Field(
        default="",
        max_length=320,
        repr=False,
        description="Part of the organization's name or of its owner's email.",
    )
    states: list[ListedPlanState] = Field(
        default=[], max_length=5, description="Only plans in these; empty for all."
    )
    latest_first: bool = Field(
        default=False,
        description="Latest last day first, instead of the soonest. Plans without one "
        "come last either way.",
    )
    page: int = Field(default=1, ge=1, le=MAX_PAGE)
    page_size: int = Field(default=25, ge=1, le=100)


class ListedOrgPlan(BaseModel):
    org_id: str
    name: str
    owner_user_id: str | None
    owner_email: str | None
    tier: SubscriptionTier
    seats: int
    seats_in_use: int = Field(description="Members plus pending invitations.")
    ends_at: datetime | None
    full_access_until: datetime | None = Field(
        default=None, description="The last day plus the grace days."
    )
    state: ListedPlanState
    access_enabled: bool = Field(
        description="Its members and invitees may use organizations."
    )


class OrgPlanStateCounts(BaseModel):
    active: int = 0
    ending: int = 0
    grace: int = 0
    ended: int = 0
    canceled: int = 0


class OrgPlanPage(BaseModel):
    plans: list[ListedOrgPlan]
    counts: OrgPlanStateCounts = Field(
        description="Of all that match the search, whatever states were asked for."
    )
    total: int = Field(description="How many match the search and the states.")
    page: int
    page_size: int


async def list_org_plans(asked: OrgPlanSearch) -> OrgPlanPage:
    """The live team organizations with a plan, by its last day. Without archived
    ones, where a plan counts for nothing.

    Raises:
        ValueError: the search holds a NUL character (the API answers 400).
        OrgPlansUnreadableError: the database couldn't answer.
    """
    if "\x00" in asked.name_or_email:
        raise ValueError("A name or an email can't hold a NUL character")
    try:
        return await _listed(asked)
    except _QueryFailedError as error:
        failure = str(error)
    except Exception as error:
        failure = f"reading the answer failed ({type(error).__name__})"
    # Raised here, without the frames above, whose variables hold what was searched for.
    raise OrgPlansUnreadableError(f"The list of plans couldn't be read: {failure}")


class OrgPlansUnreadableError(Exception):
    pass


class _QueryFailedError(Exception):
    """Which query failed and how, never in the error's own words: what was searched
    for can be in them."""

    def __init__(self, query: str, error: Exception) -> None:
        told = [type(error).__name__]
        if isinstance(error, DataError):
            meta = error.meta if isinstance(error.meta, dict) else {}
            told += [str(code) for code in (error.code, meta.get("code")) if code]
        super().__init__(f"the query of the {query} failed ({', '.join(told)})")


async def _listed(asked: OrgPlanSearch) -> OrgPlanPage:
    now = datetime.now(UTC)
    found = [
        f"%{escape_like(asked.name_or_email.strip())}%",
        [tier.value for tier in PLAN_TIERS],
        ACTIVE_STATUS,
        now.isoformat(),
        (now + timedelta(days=LISTED_AS_ENDING_DAYS)).isoformat(),
        (now - timedelta(days=plan_grace_days())).isoformat(),
    ]
    counted = await _query("counts", _COUNTS, *found)
    in_state = {row["state"]: row["plans"] for row in counted}
    states = asked.states or list(OrgPlanStateCounts.model_fields)
    rows = await _query(
        "page",
        _LATEST_FIRST if asked.latest_first else _SOONEST_FIRST,
        *found,
        states,
        asked.page_size,
        (asked.page - 1) * asked.page_size,
    )
    plans = [ListedOrgPlan(**row) for row in rows]
    return OrgPlanPage(
        plans=[
            plan.model_copy(
                update={"full_access_until": full_access_until(plan.ends_at)}
            )
            for plan in plans
        ],
        counts=OrgPlanStateCounts(**in_state),
        total=sum(in_state.get(state, 0) for state in set(states)),
        page=asked.page,
        page_size=asked.page_size,
    )


async def _query(name: str, query: str, *args: object) -> list[dict[str, Any]]:
    try:
        return await query_raw_with_schema(query, *args)
    except Exception as error:
        raise _QueryFailedError(name, error) from error


# The dates compare as `OrgPlan.counts` and `has_ended` do: a plan stops at its end
# date plus the grace days, that moment included.
_PLANS = """
WITH plans AS (
    SELECT o."id" AS org_id, o."name" AS name, s."planTier" AS tier, s."seats" AS seats,
           s."endsAt" AS ends_at, owner."id" AS owner_user_id,
           owner."email" AS owner_email,
           CASE
               WHEN s."status" <> $3 THEN 'canceled'
               WHEN s."endsAt" <= ($6::timestamptz AT TIME ZONE 'UTC') THEN 'ended'
               WHEN s."endsAt" <= ($4::timestamptz AT TIME ZONE 'UTC') THEN 'grace'
               WHEN s."endsAt" <= ($5::timestamptz AT TIME ZONE 'UTC') THEN 'ending'
               ELSE 'active'
           END AS state
    FROM {schema_prefix}"OrganizationSubscription" s
    JOIN {schema_prefix}"Organization" o ON o."id" = s."organizationId"
    LEFT JOIN LATERAL ({owner}) owner ON TRUE
    WHERE NOT o."isPersonal" AND o."deletedAt" IS NULL AND o."archivedAt" IS NULL
      AND s."planTier" = ANY($2::text[])
      AND (o."name" ILIKE $1 OR owner."email" ILIKE $1)
)
""".replace(
    "{owner}", OWNER_OF_ORG.replace("{org}", 'o."id"')
)
_COUNTS = _PLANS + "SELECT state, COUNT(*)::int AS plans FROM plans GROUP BY state"
# Seats and the switch are read for the page's rows alone.
_PAGE = (
    _PLANS
    + """, page AS (
    SELECT * FROM plans WHERE state = ANY($7::text[])
    ORDER BY {order} LIMIT $8::int OFFSET $9::int
)
SELECT page.*,
       (SELECT COUNT(*) FROM {schema_prefix}"OrgMember" m
        WHERE m."orgId" = page.org_id AND m."status" = 'ACTIVE')::int
       + (SELECT COUNT(*) FROM {schema_prefix}"OrgInvitation" i
          WHERE i."orgId" = page.org_id AND i."acceptedAt" IS NULL
            AND i."revokedAt" IS NULL
            AND i."expiresAt" > ($4::timestamptz AT TIME ZONE 'UTC'))::int
           AS seats_in_use,
       EXISTS (SELECT 1 FROM {schema_prefix}"OrganizationAccess" a
               WHERE a."organizationId" = page.org_id) AS access_enabled
FROM page
ORDER BY {order}
"""
)
_SOONEST_FIRST = _PAGE.replace("{order}", "ends_at ASC NULLS LAST, lower(name), org_id")
_LATEST_FIRST = _PAGE.replace("{order}", "ends_at DESC NULLS LAST, lower(name), org_id")
