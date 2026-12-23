from enum import Enum
from types import MappingProxyType
from typing import Mapping

from prisma.enums import SubscriptionTier
from pydantic import BaseModel, ConfigDict

from backend.data.entitlement import org_whose_plan_decides, works_in_org
from backend.data.org_plan import OrgPlanSnapshot
from backend.util.clients import get_database_manager_async_client
from backend.util.settings import BehaveAs, Settings


class Entitlement(str, Enum):
    CODEX_SUBSCRIPTION_TRANSPORT = "codex_subscription_transport"
    # The Advanced model tier. Gated on hosted so it is a reason to upgrade
    # rather than a reason not to; granted outright on self-host, where
    # there is no plan to sell and the operator pays for their own tokens.
    ADVANCED_MODEL_TIER = "advanced_model_tier"


class EntitlementPolicy(BaseModel):
    model_config = ConfigDict(frozen=True)

    minimum_tier: SubscriptionTier
    allow_local: bool = False
    # In a team organization, its plan decides instead of the person's own.
    org_plan_decides: bool = False


ENTITLEMENT_POLICIES: Mapping[Entitlement, EntitlementPolicy] = MappingProxyType(
    {
        Entitlement.CODEX_SUBSCRIPTION_TRANSPORT: EntitlementPolicy(
            minimum_tier=SubscriptionTier.MAX,
            allow_local=True,
        ),
        Entitlement.ADVANCED_MODEL_TIER: EntitlementPolicy(
            minimum_tier=SubscriptionTier.MAX,
            allow_local=True,
            org_plan_decides=True,
        ),
    }
)

_TIER_ORDER = (
    SubscriptionTier.NO_TIER,
    SubscriptionTier.TRIAL,
    SubscriptionTier.BASIC,
    SubscriptionTier.PRO,
    SubscriptionTier.MAX,
    SubscriptionTier.BUSINESS,
    SubscriptionTier.ENTERPRISE,
)
_TIER_RANK = {tier: rank for rank, tier in enumerate(_TIER_ORDER)}

settings = Settings()


class EntitlementVerdict(BaseModel):
    """An answer, and whose plan gave it, from one reading of that plan."""

    granted: bool
    # A team organization's plan decided, not the person's own.
    by_org_plan: bool = False
    # Refused whatever that plan gives: they may not work there any more.
    no_access: bool = False


class EntitlementRequiredError(Exception):
    def __init__(self, entitlement: Entitlement, minimum_tier: SubscriptionTier):
        self.entitlement = entitlement
        self.minimum_tier = minimum_tier
        super().__init__(
            f"{entitlement.value} requires a {minimum_tier.value} plan or higher"
        )


async def _get_user_subscription_tier(user_id: str) -> SubscriptionTier:
    """Resolve a tier through DatabaseManager without caching this result.

    A missing user has no entitlement. Other database and transport failures
    propagate so callers can retry instead of treating an outage as a denial.
    """
    try:
        tier = await get_database_manager_async_client().get_user_subscription_tier(
            user_id
        )
    except ValueError:
        return SubscriptionTier.NO_TIER
    return SubscriptionTier(tier)


async def has_entitlement(
    user_id: str, entitlement: Entitlement, org_id: str | None = None
) -> bool:
    """:func:`entitlement_verdict`, for a caller that needs no more than yes or
    no."""
    return (await entitlement_verdict(user_id, entitlement, org_id)).granted


async def entitlement_verdict(
    user_id: str, entitlement: Entitlement, org_id: str | None = None
) -> EntitlementVerdict:
    """Check one centralized entitlement policy for work in *org_id*.

    The user's own tier decides, except for a policy with ``org_plan_decides``
    in a team organization, where only that organization's plan does
    (:func:`org_whose_plan_decides`). Lookup errors propagate.
    """
    policy = ENTITLEMENT_POLICIES[entitlement]
    if policy.allow_local and settings.config.behave_as == BehaveAs.LOCAL:
        return EntitlementVerdict(granted=True)

    if policy.org_plan_decides:
        team = await org_whose_plan_decides(org_id)
        if team is not None:
            if not await works_in_org(user_id, team.org_id):
                return EntitlementVerdict(
                    granted=False, by_org_plan=True, no_access=True
                )
            return EntitlementVerdict(
                granted=_team_plan_grants(team, entitlement, policy), by_org_plan=True
            )

    tier = await _get_user_subscription_tier(user_id)
    return EntitlementVerdict(granted=_meets_minimum(tier, policy))


def _team_plan_grants(
    team: OrgPlanSnapshot, entitlement: Entitlement, policy: EntitlementPolicy
) -> bool:
    """Whether *team*'s plan gives its members the entitlement: only while the
    plan counts. An override set for the organization beats the plan's tier."""
    plan = team.counting_plan()
    if plan is None:
        return False
    override = team.feature_overrides.get(entitlement.value)
    if override is not None:
        return override
    return _meets_minimum(SubscriptionTier(plan.tier.value), policy)


def _meets_minimum(tier: SubscriptionTier, policy: EntitlementPolicy) -> bool:
    return _TIER_RANK[tier] >= _TIER_RANK[policy.minimum_tier]


async def require_entitlement(
    user_id: str, entitlement: Entitlement, org_id: str | None = None
) -> None:
    """Raise when the centralized entitlement policy is not satisfied for work
    in *org_id*."""
    policy = ENTITLEMENT_POLICIES[entitlement]
    if not await has_entitlement(user_id, entitlement, org_id):
        raise EntitlementRequiredError(entitlement, policy.minimum_tier)
