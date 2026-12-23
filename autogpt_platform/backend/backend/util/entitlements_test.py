from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from prisma.enums import SubscriptionTier

from backend.data.org_plan import OrgPlanSnapshot
from backend.util import entitlements
from backend.util.entitlements import Entitlement, EntitlementRequiredError
from backend.util.settings import BehaveAs


def _database_client(*tiers: SubscriptionTier | Exception):
    client = MagicMock()
    client.get_user_subscription_tier = AsyncMock(side_effect=tiers)
    return client


@pytest.mark.asyncio
async def test_local_entitlement_bypasses_database_manager():
    with (
        patch.object(entitlements.settings.config, "behave_as", BehaveAs.LOCAL),
        patch.object(entitlements, "get_database_manager_async_client") as get_db,
    ):
        assert await entitlements.has_entitlement(
            "user-1",
            Entitlement.CODEX_SUBSCRIPTION_TRANSPORT,
        )
        await entitlements.require_entitlement(
            "user-1",
            Entitlement.CODEX_SUBSCRIPTION_TRANSPORT,
        )

    get_db.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("tier", "allowed"),
    [
        (SubscriptionTier.NO_TIER, False),
        (SubscriptionTier.TRIAL, False),
        (SubscriptionTier.BASIC, False),
        (SubscriptionTier.PRO, False),
        (SubscriptionTier.MAX, True),
        (SubscriptionTier.BUSINESS, True),
        (SubscriptionTier.ENTERPRISE, True),
    ],
)
async def test_cloud_entitlement_uses_minimum_tier_order(
    tier: SubscriptionTier,
    allowed: bool,
):
    client = _database_client(tier)
    with (
        patch.object(entitlements.settings.config, "behave_as", BehaveAs.CLOUD),
        patch.object(
            entitlements,
            "get_database_manager_async_client",
            return_value=client,
        ),
    ):
        result = await entitlements.has_entitlement(
            "user-1",
            Entitlement.CODEX_SUBSCRIPTION_TRANSPORT,
        )

    assert result is allowed
    client.get_user_subscription_tier.assert_awaited_once_with("user-1")


@pytest.mark.asyncio
async def test_repeated_checks_repeat_database_manager_lookup():
    client = _database_client(SubscriptionTier.MAX, SubscriptionTier.PRO)
    with (
        patch.object(entitlements.settings.config, "behave_as", BehaveAs.CLOUD),
        patch.object(
            entitlements,
            "get_database_manager_async_client",
            return_value=client,
        ),
    ):
        first = await entitlements.has_entitlement(
            "user-1",
            Entitlement.CODEX_SUBSCRIPTION_TRANSPORT,
        )
        second = await entitlements.has_entitlement(
            "user-1",
            Entitlement.CODEX_SUBSCRIPTION_TRANSPORT,
        )

    assert first is True
    assert second is False
    assert client.get_user_subscription_tier.await_count == 2


@pytest.mark.asyncio
async def test_require_entitlement_raises_below_minimum_tier():
    client = _database_client(SubscriptionTier.PRO)
    with (
        patch.object(entitlements.settings.config, "behave_as", BehaveAs.CLOUD),
        patch.object(
            entitlements,
            "get_database_manager_async_client",
            return_value=client,
        ),
    ):
        with pytest.raises(EntitlementRequiredError) as exc_info:
            await entitlements.require_entitlement(
                "user-1",
                Entitlement.CODEX_SUBSCRIPTION_TRANSPORT,
            )

    assert exc_info.value.entitlement == Entitlement.CODEX_SUBSCRIPTION_TRANSPORT
    assert exc_info.value.minimum_tier == SubscriptionTier.MAX


@pytest.mark.asyncio
async def test_database_manager_error_propagates():
    client = _database_client(RuntimeError("database unavailable"))
    with (
        patch.object(entitlements.settings.config, "behave_as", BehaveAs.CLOUD),
        patch.object(
            entitlements,
            "get_database_manager_async_client",
            return_value=client,
        ),
    ):
        with pytest.raises(RuntimeError, match="database unavailable"):
            await entitlements.has_entitlement(
                "user-1",
                Entitlement.CODEX_SUBSCRIPTION_TRANSPORT,
            )


@pytest.mark.asyncio
async def test_missing_user_is_treated_as_no_tier():
    client = _database_client(ValueError("User not found"))
    with (
        patch.object(entitlements.settings.config, "behave_as", BehaveAs.CLOUD),
        patch.object(
            entitlements,
            "get_database_manager_async_client",
            return_value=client,
        ),
    ):
        allowed = await entitlements.has_entitlement(
            "missing-user",
            Entitlement.CODEX_SUBSCRIPTION_TRANSPORT,
        )

    assert allowed is False


def test_codex_policy_is_centralized_as_max_plus_with_local_access():
    policy = entitlements.ENTITLEMENT_POLICIES[Entitlement.CODEX_SUBSCRIPTION_TRANSPORT]

    assert policy.minimum_tier == SubscriptionTier.MAX
    assert policy.allow_local is True


def test_tier_order_covers_all_persisted_tiers():
    assert set(entitlements._TIER_ORDER) == set(SubscriptionTier)


@pytest.mark.asyncio
async def test_an_unreadable_team_plan_is_an_error_not_an_answer():
    """Never the member's own tier: the caller decides what unknown means."""
    client = _database_client(SubscriptionTier.MAX)
    with (
        patch.object(entitlements.settings.config, "behave_as", BehaveAs.CLOUD),
        patch.object(
            entitlements, "get_database_manager_async_client", return_value=client
        ),
        patch.object(
            entitlements,
            "org_whose_plan_decides",
            new=AsyncMock(side_effect=RuntimeError("down")),
        ),
    ):
        with pytest.raises(RuntimeError, match="down"):
            await entitlements.has_entitlement(
                "user-1", Entitlement.ADVANCED_MODEL_TIER, "org-1"
            )

    client.get_user_subscription_tier.assert_not_awaited()


@pytest.mark.asyncio
async def test_codex_follows_the_person_in_a_team_organization():
    client = _database_client(SubscriptionTier.MAX)
    team = AsyncMock(side_effect=AssertionError("the team's plan was read"))
    with (
        patch.object(entitlements.settings.config, "behave_as", BehaveAs.CLOUD),
        patch.object(
            entitlements, "get_database_manager_async_client", return_value=client
        ),
        patch.object(entitlements, "org_whose_plan_decides", new=team),
    ):
        assert await entitlements.has_entitlement(
            "user-1", Entitlement.CODEX_SUBSCRIPTION_TRANSPORT, "org-1"
        )


@pytest.mark.asyncio
async def test_require_entitlement_asks_about_the_organization_it_is_given():
    has = AsyncMock(return_value=False)
    with patch.object(entitlements, "has_entitlement", new=has):
        with pytest.raises(EntitlementRequiredError):
            await entitlements.require_entitlement(
                "user-1", Entitlement.ADVANCED_MODEL_TIER, "org-1"
            )

    has.assert_awaited_once_with("user-1", Entitlement.ADVANCED_MODEL_TIER, "org-1")


@pytest.mark.asyncio
@pytest.mark.parametrize("member", [True, False])
async def test_a_verdict_names_the_plan_it_was_read_from(member: bool):
    """The team gets a plan right after: the answer is still the person's own
    plan's, and says so."""
    team = OrgPlanSnapshot(org_id="org-1", exists=True, is_live=True)
    reads = AsyncMock(side_effect=[None, team])
    client = _database_client(SubscriptionTier.PRO)
    with (
        patch.object(entitlements.settings.config, "behave_as", BehaveAs.CLOUD),
        patch.object(
            entitlements, "get_database_manager_async_client", return_value=client
        ),
        patch.object(entitlements, "org_whose_plan_decides", new=reads),
    ):
        own = await entitlements.entitlement_verdict(
            "user-1", Entitlement.ADVANCED_MODEL_TIER, "org-1"
        )
        assert reads.await_count == 1
        with patch.object(
            entitlements, "works_in_org", new=AsyncMock(return_value=member)
        ):
            teams = await entitlements.entitlement_verdict(
                "user-1", Entitlement.ADVANCED_MODEL_TIER, "org-1"
            )

    assert (own.granted, own.by_org_plan) == (False, False)
    assert (teams.granted, teams.by_org_plan) == (False, True)
    assert teams.no_access is not member
