import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import fastapi
import fastapi.testclient
import pytest
import pytest_mock
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from pytest_snapshot.plugin import Snapshot

from backend.api.utils.exceptions import add_exception_handlers
from backend.copilot.rate_limit import (
    CoPilotUsageStatus,
    PlanChangedDuringRead,
    SubscriptionTier,
    UsageWindow,
)

from .rate_limit_admin_routes import router as rate_limit_admin_router

app = fastapi.FastAPI()
app.include_router(rate_limit_admin_router)

client = fastapi.testclient.TestClient(app)

_MOCK_MODULE = "backend.api.features.admin.rate_limit_admin_routes"

_TARGET_EMAIL = "target@example.com"

_MOCK_TIER_MULTIPLIERS = {
    "NO_TIER": 0.0,
    "BASIC": 1.0,
    "PRO": 5.0,
    "BUSINESS": 20.0,
    "ENTERPRISE": 60.0,
}


@pytest.fixture(autouse=True)
def setup_app_admin_auth(mock_jwt_admin):
    """Setup admin auth overrides for all tests in this module"""
    app.dependency_overrides[get_jwt_payload] = mock_jwt_admin["get_jwt_payload"]
    yield
    app.dependency_overrides.clear()


def _mock_usage_status(
    daily_used: int = 500_000, weekly_used: int = 3_000_000
) -> CoPilotUsageStatus:
    from datetime import UTC, datetime, timedelta

    now = datetime.now(UTC)
    return CoPilotUsageStatus(
        daily=UsageWindow(
            used=daily_used, limit=2_500_000, resets_at=now + timedelta(hours=6)
        ),
        weekly=UsageWindow(
            used=weekly_used, limit=12_500_000, resets_at=now + timedelta(days=3)
        ),
    )


def _patch_rate_limit_deps(
    mocker: pytest_mock.MockerFixture,
    target_user_id: str,
    daily_used: int = 500_000,
    weekly_used: int = 3_000_000,
):
    """Patch the common rate-limit + user-lookup dependencies."""
    mocker.patch(
        f"{_MOCK_MODULE}.get_global_rate_limits",
        new_callable=AsyncMock,
        return_value=(2_500_000, 12_500_000, SubscriptionTier.BASIC),
    )
    mocker.patch(
        f"{_MOCK_MODULE}.get_usage_status",
        new_callable=AsyncMock,
        return_value=_mock_usage_status(daily_used=daily_used, weekly_used=weekly_used),
    )
    mocker.patch(
        f"{_MOCK_MODULE}.get_user_email_by_id",
        new_callable=AsyncMock,
        return_value=_TARGET_EMAIL,
    )
    mocker.patch(
        f"{_MOCK_MODULE}.get_tier_multipliers",
        new_callable=AsyncMock,
        return_value=dict(_MOCK_TIER_MULTIPLIERS),
    )


def test_get_rate_limit(
    mocker: pytest_mock.MockerFixture,
    configured_snapshot: Snapshot,
    target_user_id: str,
) -> None:
    """Test getting rate limit and usage for a user."""
    _patch_rate_limit_deps(mocker, target_user_id)

    response = client.get("/admin/rate_limit", params={"user_id": target_user_id})

    assert response.status_code == 200
    data = response.json()
    assert data["user_id"] == target_user_id
    assert data["user_email"] == _TARGET_EMAIL
    assert data["daily_cost_limit_microdollars"] == 2_500_000
    assert data["weekly_cost_limit_microdollars"] == 12_500_000
    assert data["daily_cost_used_microdollars"] == 500_000
    assert data["weekly_cost_used_microdollars"] == 3_000_000
    assert data["tier"] == "BASIC"
    # Full per-tier map incl. admin-managed tiers (ENTERPRISE) is passed through.
    assert data["tier_multipliers"] == _MOCK_TIER_MULTIPLIERS

    configured_snapshot.assert_match(
        json.dumps(data, indent=2, sort_keys=True) + "\n",
        "get_rate_limit",
    )


def test_get_rate_limit_by_email(
    mocker: pytest_mock.MockerFixture,
    target_user_id: str,
) -> None:
    """Test looking up rate limits via email instead of user_id."""
    _patch_rate_limit_deps(mocker, target_user_id)

    mock_user = SimpleNamespace(id=target_user_id, email=_TARGET_EMAIL)
    mocker.patch(
        f"{_MOCK_MODULE}.get_user_by_email",
        new_callable=AsyncMock,
        return_value=mock_user,
    )

    response = client.get("/admin/rate_limit", params={"email": _TARGET_EMAIL})

    assert response.status_code == 200
    data = response.json()
    assert data["user_id"] == target_user_id
    assert data["user_email"] == _TARGET_EMAIL
    assert data["daily_cost_limit_microdollars"] == 2_500_000


def test_get_rate_limit_by_email_not_found(
    mocker: pytest_mock.MockerFixture,
) -> None:
    """Test that looking up a non-existent email returns 404."""
    mocker.patch(
        f"{_MOCK_MODULE}.get_user_by_email",
        new_callable=AsyncMock,
        return_value=None,
    )

    response = client.get("/admin/rate_limit", params={"email": "nobody@example.com"})

    assert response.status_code == 404


def test_get_rate_limit_no_params() -> None:
    """Test that omitting both user_id and email returns 400."""
    response = client.get("/admin/rate_limit")
    assert response.status_code == 400


def test_reset_user_usage_daily_only(
    mocker: pytest_mock.MockerFixture,
    configured_snapshot: Snapshot,
    target_user_id: str,
) -> None:
    """Test resetting only daily usage (default behaviour)."""
    mock_reset = mocker.patch(
        f"{_MOCK_MODULE}.reset_user_usage",
        new_callable=AsyncMock,
    )
    _patch_rate_limit_deps(mocker, target_user_id, daily_used=0, weekly_used=3_000_000)

    response = client.post(
        "/admin/rate_limit/reset",
        json={"user_id": target_user_id},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["daily_cost_used_microdollars"] == 0
    # Weekly is untouched
    assert data["weekly_cost_used_microdollars"] == 3_000_000
    assert data["tier"] == "BASIC"
    assert data["tier_multipliers"] == _MOCK_TIER_MULTIPLIERS

    mock_reset.assert_awaited_once_with(target_user_id, reset_weekly=False, org_id=None)

    configured_snapshot.assert_match(
        json.dumps(data, indent=2, sort_keys=True) + "\n",
        "reset_user_usage_daily_only",
    )


def test_reset_user_usage_daily_and_weekly(
    mocker: pytest_mock.MockerFixture,
    configured_snapshot: Snapshot,
    target_user_id: str,
) -> None:
    """Test resetting both daily and weekly usage."""
    mock_reset = mocker.patch(
        f"{_MOCK_MODULE}.reset_user_usage",
        new_callable=AsyncMock,
    )
    _patch_rate_limit_deps(mocker, target_user_id, daily_used=0, weekly_used=0)

    response = client.post(
        "/admin/rate_limit/reset",
        json={"user_id": target_user_id, "reset_weekly": True},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["daily_cost_used_microdollars"] == 0
    assert data["weekly_cost_used_microdollars"] == 0
    assert data["tier"] == "BASIC"

    mock_reset.assert_awaited_once_with(target_user_id, reset_weekly=True, org_id=None)

    configured_snapshot.assert_match(
        json.dumps(data, indent=2, sort_keys=True) + "\n",
        "reset_user_usage_daily_and_weekly",
    )


def test_reset_and_read_a_members_usage_in_a_team_org(
    mocker: pytest_mock.MockerFixture,
    target_user_id: str,
) -> None:
    """A member of a team organization has usage counters of their own there:
    with ``org_id`` the admin resets and reads those, not the personal ones."""
    mock_reset = mocker.patch(
        f"{_MOCK_MODULE}.reset_user_usage",
        new_callable=AsyncMock,
    )
    _patch_rate_limit_deps(mocker, target_user_id, daily_used=0, weekly_used=0)
    limits = mocker.patch(
        f"{_MOCK_MODULE}.get_global_rate_limits",
        new_callable=AsyncMock,
        return_value=(2_500_000, 12_500_000, SubscriptionTier.BUSINESS),
    )
    usage = mocker.patch(
        f"{_MOCK_MODULE}.get_usage_status",
        new_callable=AsyncMock,
        return_value=_mock_usage_status(daily_used=0, weekly_used=0),
    )
    # A member there: the end-to-end test reads the membership for real.
    mocker.patch(
        f"{_MOCK_MODULE}.works_in_org", new_callable=AsyncMock, return_value=True
    )

    response = client.post(
        "/admin/rate_limit/reset",
        json={"user_id": target_user_id, "reset_weekly": True, "org_id": "team-org"},
    )
    assert response.status_code == 200
    mock_reset.assert_awaited_once_with(
        target_user_id, reset_weekly=True, org_id="team-org"
    )

    response = client.get(
        "/admin/rate_limit", params={"user_id": target_user_id, "org_id": "team-org"}
    )
    assert response.status_code == 200
    # Before and after the reset, and to show them.
    assert [call.args[3] for call in limits.await_args_list] == ["team-org"] * 3
    assert [call.kwargs["org_id"] for call in usage.await_args_list] == ["team-org"] * 3


@pytest.mark.parametrize("reset_weekly, weekly_left", [(False, 3_000_000), (True, 0)])
@pytest.mark.parametrize(
    "failure",
    [PlanChangedDuringRead(), ConnectionError("database is down")],
    ids=["plan keeps changing", "cannot be read"],
)
def test_a_reset_that_cannot_be_read_back_is_still_a_success(
    mocker: pytest_mock.MockerFixture,
    target_user_id: str,
    failure: Exception,
    reset_weekly: bool,
    weekly_left: int,
) -> None:
    _patch_rate_limit_deps(mocker, target_user_id)
    usage = mocker.patch(
        f"{_MOCK_MODULE}.get_usage_status",
        new_callable=AsyncMock,
        return_value=_mock_usage_status(),
    )

    async def reset(*_args, **_kwargs) -> None:
        usage.side_effect = failure

    mock_reset = mocker.patch(f"{_MOCK_MODULE}.reset_user_usage", side_effect=reset)

    response = client.post(
        "/admin/rate_limit/reset",
        json={"user_id": target_user_id, "reset_weekly": reset_weekly},
    )

    assert response.status_code == 200, response.text
    data = response.json()
    assert data["daily_cost_used_microdollars"] == 0
    assert data["weekly_cost_used_microdollars"] == weekly_left
    mock_reset.assert_called_once()


def test_a_plan_that_changes_as_usage_is_reset_is_read_again(
    mocker: pytest_mock.MockerFixture, target_user_id: str
) -> None:
    _patch_rate_limit_deps(mocker, target_user_id)
    mock_reset = mocker.patch(
        f"{_MOCK_MODULE}.reset_user_usage", new_callable=AsyncMock
    )
    before, after = _mock_usage_status(), _mock_usage_status(0, 2_000_000)
    mocker.patch(
        f"{_MOCK_MODULE}.get_usage_status",
        new_callable=AsyncMock,
        side_effect=[before, PlanChangedDuringRead(), after],
    )

    response = client.post("/admin/rate_limit/reset", json={"user_id": target_user_id})

    assert response.status_code == 200, response.text
    assert response.json()["weekly_cost_used_microdollars"] == 2_000_000
    mock_reset.assert_awaited_once()


def test_reset_user_usage_redis_failure(
    mocker: pytest_mock.MockerFixture,
    target_user_id: str,
) -> None:
    """Test that Redis failure on reset returns 500."""
    _patch_rate_limit_deps(mocker, target_user_id)
    mocker.patch(
        f"{_MOCK_MODULE}.reset_user_usage",
        new_callable=AsyncMock,
        side_effect=Exception("Redis connection refused"),
    )

    response = client.post(
        "/admin/rate_limit/reset",
        json={"user_id": target_user_id},
    )

    assert response.status_code == 500


def test_get_rate_limit_email_lookup_failure(
    mocker: pytest_mock.MockerFixture,
    target_user_id: str,
) -> None:
    """Test that failing to resolve a user email degrades gracefully."""
    mocker.patch(
        f"{_MOCK_MODULE}.get_global_rate_limits",
        new_callable=AsyncMock,
        return_value=(2_500_000, 12_500_000, SubscriptionTier.BASIC),
    )
    mocker.patch(
        f"{_MOCK_MODULE}.get_usage_status",
        new_callable=AsyncMock,
        return_value=_mock_usage_status(),
    )
    mocker.patch(
        f"{_MOCK_MODULE}.get_user_email_by_id",
        new_callable=AsyncMock,
        side_effect=Exception("DB connection lost"),
    )
    mocker.patch(
        f"{_MOCK_MODULE}.get_tier_multipliers",
        new_callable=AsyncMock,
        return_value=dict(_MOCK_TIER_MULTIPLIERS),
    )

    response = client.get("/admin/rate_limit", params={"user_id": target_user_id})

    assert response.status_code == 200
    data = response.json()
    assert data["user_id"] == target_user_id
    assert data["user_email"] is None


def test_admin_endpoints_require_admin_role(mock_jwt_user) -> None:
    """Test that rate limit admin endpoints require admin role."""
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]

    response = client.get("/admin/rate_limit", params={"user_id": "test"})
    assert response.status_code == 403

    response = client.post(
        "/admin/rate_limit/reset",
        json={"user_id": "test"},
    )
    assert response.status_code == 403


# ---------------------------------------------------------------------------
# Tier management endpoints
# ---------------------------------------------------------------------------


def test_get_user_tier(
    mocker: pytest_mock.MockerFixture,
    target_user_id: str,
) -> None:
    """Test getting a user's rate-limit tier."""
    mocker.patch(
        f"{_MOCK_MODULE}.get_user_email_by_id",
        new_callable=AsyncMock,
        return_value=_TARGET_EMAIL,
    )
    mocker.patch(
        f"{_MOCK_MODULE}.get_user_tier",
        new_callable=AsyncMock,
        return_value=SubscriptionTier.PRO,
    )

    response = client.get("/admin/rate_limit/tier", params={"user_id": target_user_id})

    assert response.status_code == 200
    data = response.json()
    assert data["user_id"] == target_user_id
    assert data["tier"] == "PRO"


def test_get_user_tier_user_not_found(
    mocker: pytest_mock.MockerFixture,
    target_user_id: str,
) -> None:
    """Test that getting tier for a non-existent user returns 404."""
    mocker.patch(
        f"{_MOCK_MODULE}.get_user_email_by_id",
        new_callable=AsyncMock,
        return_value=None,
    )

    response = client.get("/admin/rate_limit/tier", params={"user_id": target_user_id})

    assert response.status_code == 404


def test_set_user_tier(
    mocker: pytest_mock.MockerFixture,
    target_user_id: str,
) -> None:
    """Test setting a user's rate-limit tier (upgrade)."""
    mocker.patch(
        f"{_MOCK_MODULE}.get_user_email_by_id",
        new_callable=AsyncMock,
        return_value=_TARGET_EMAIL,
    )
    mocker.patch(
        f"{_MOCK_MODULE}.get_user_tier",
        new_callable=AsyncMock,
        return_value=SubscriptionTier.BASIC,
    )
    mock_set = mocker.patch(
        f"{_MOCK_MODULE}.set_user_tier",
        new_callable=AsyncMock,
    )

    response = client.post(
        "/admin/rate_limit/tier",
        json={"user_id": target_user_id, "tier": "ENTERPRISE"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["user_id"] == target_user_id
    assert data["tier"] == "ENTERPRISE"
    mock_set.assert_awaited_once_with(target_user_id, SubscriptionTier.ENTERPRISE)


def test_set_user_tier_returns_sweep_revert_warning(
    mocker: pytest_mock.MockerFixture,
    target_user_id: str,
) -> None:
    """A grant the Stripe sweep will undo is still written, and the response
    carries the warning so the admin UI can show it."""
    mocker.patch(
        f"{_MOCK_MODULE}.get_user_email_by_id",
        new_callable=AsyncMock,
        return_value=_TARGET_EMAIL,
    )
    mocker.patch(
        f"{_MOCK_MODULE}.get_user_tier",
        new_callable=AsyncMock,
        return_value=SubscriptionTier.NO_TIER,
    )
    mock_set = mocker.patch(
        f"{_MOCK_MODULE}.set_user_tier",
        new_callable=AsyncMock,
    )
    mock_warning = mocker.patch(
        f"{_MOCK_MODULE}.get_stripe_sweep_revert_warning",
        new_callable=AsyncMock,
        return_value="The Stripe reconciliation sweep will revert this grant.",
    )

    response = client.post(
        "/admin/rate_limit/tier",
        json={"user_id": target_user_id, "tier": "PRO"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["tier"] == "PRO"
    assert data["warning"] == "The Stripe reconciliation sweep will revert this grant."
    mock_set.assert_awaited_once_with(target_user_id, SubscriptionTier.PRO)
    mock_warning.assert_awaited_once_with(target_user_id, SubscriptionTier.PRO)


def test_set_user_tier_warning_lookup_failure_does_not_fail_request(
    mocker: pytest_mock.MockerFixture,
    target_user_id: str,
) -> None:
    """The tier is already written when the check runs, so a Stripe or DB
    error there degrades to no warning rather than a 500."""
    mocker.patch(
        f"{_MOCK_MODULE}.get_user_email_by_id",
        new_callable=AsyncMock,
        return_value=_TARGET_EMAIL,
    )
    mocker.patch(
        f"{_MOCK_MODULE}.get_user_tier",
        new_callable=AsyncMock,
        return_value=SubscriptionTier.NO_TIER,
    )
    mocker.patch(f"{_MOCK_MODULE}.set_user_tier", new_callable=AsyncMock)
    mocker.patch(
        f"{_MOCK_MODULE}.get_stripe_sweep_revert_warning",
        new_callable=AsyncMock,
        side_effect=RuntimeError("stripe down"),
    )

    response = client.post(
        "/admin/rate_limit/tier",
        json={"user_id": target_user_id, "tier": "PRO"},
    )

    assert response.status_code == 200
    assert response.json()["warning"] is None


def test_set_user_tier_downgrade(
    mocker: pytest_mock.MockerFixture,
    target_user_id: str,
) -> None:
    """Test downgrading a user's tier from PRO to BASIC."""
    mocker.patch(
        f"{_MOCK_MODULE}.get_user_email_by_id",
        new_callable=AsyncMock,
        return_value=_TARGET_EMAIL,
    )
    mocker.patch(
        f"{_MOCK_MODULE}.get_user_tier",
        new_callable=AsyncMock,
        return_value=SubscriptionTier.PRO,
    )
    mock_set = mocker.patch(
        f"{_MOCK_MODULE}.set_user_tier",
        new_callable=AsyncMock,
    )

    response = client.post(
        "/admin/rate_limit/tier",
        json={"user_id": target_user_id, "tier": "BASIC"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["user_id"] == target_user_id
    assert data["tier"] == "BASIC"
    mock_set.assert_awaited_once_with(target_user_id, SubscriptionTier.BASIC)


def test_set_user_tier_invalid_tier(
    target_user_id: str,
) -> None:
    """Test that setting an invalid tier returns 422."""
    response = client.post(
        "/admin/rate_limit/tier",
        json={"user_id": target_user_id, "tier": "invalid"},
    )

    assert response.status_code == 422


def test_set_user_tier_invalid_tier_uppercase(
    target_user_id: str,
) -> None:
    """Test that setting an unrecognised uppercase tier (e.g. 'INVALID') returns 422.

    Regression: ensures Pydantic enum validation rejects values that are not
    members of SubscriptionTier, even when they look like valid enum names.
    """
    response = client.post(
        "/admin/rate_limit/tier",
        json={"user_id": target_user_id, "tier": "INVALID"},
    )

    assert response.status_code == 422
    body = response.json()
    assert "detail" in body


def test_set_user_tier_email_lookup_failure_returns_404(
    mocker: pytest_mock.MockerFixture,
    target_user_id: str,
) -> None:
    """Test that email lookup failure returns 404 (user unverifiable)."""
    mocker.patch(
        f"{_MOCK_MODULE}.get_user_email_by_id",
        new_callable=AsyncMock,
        side_effect=Exception("DB connection failed"),
    )

    response = client.post(
        "/admin/rate_limit/tier",
        json={"user_id": target_user_id, "tier": "PRO"},
    )

    assert response.status_code == 404


def test_set_user_tier_user_not_found(
    mocker: pytest_mock.MockerFixture,
    target_user_id: str,
) -> None:
    """Test that setting tier for a non-existent user returns 404."""
    mocker.patch(
        f"{_MOCK_MODULE}.get_user_email_by_id",
        new_callable=AsyncMock,
        return_value=None,
    )

    response = client.post(
        "/admin/rate_limit/tier",
        json={"user_id": target_user_id, "tier": "PRO"},
    )

    assert response.status_code == 404


def test_set_user_tier_db_failure(
    mocker: pytest_mock.MockerFixture,
    target_user_id: str,
) -> None:
    """Test that DB failure on set tier returns 500."""
    mocker.patch(
        f"{_MOCK_MODULE}.get_user_email_by_id",
        new_callable=AsyncMock,
        return_value=_TARGET_EMAIL,
    )
    mocker.patch(
        f"{_MOCK_MODULE}.get_user_tier",
        new_callable=AsyncMock,
        return_value=SubscriptionTier.BASIC,
    )
    mocker.patch(
        f"{_MOCK_MODULE}.set_user_tier",
        new_callable=AsyncMock,
        side_effect=Exception("DB connection refused"),
    )

    response = client.post(
        "/admin/rate_limit/tier",
        json={"user_id": target_user_id, "tier": "PRO"},
    )

    assert response.status_code == 500


def test_tier_endpoints_require_admin_role(mock_jwt_user) -> None:
    """Test that tier admin endpoints require admin role."""
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]

    response = client.get("/admin/rate_limit/tier", params={"user_id": "test"})
    assert response.status_code == 403

    response = client.post(
        "/admin/rate_limit/tier",
        json={"user_id": "test", "tier": "PRO"},
    )
    assert response.status_code == 403


# ─── search_users endpoint ──────────────────────────────────────────


def test_search_users_returns_matching_users(
    mocker: pytest_mock.MockerFixture,
    admin_user_id: str,
) -> None:
    """Partial search should return all matching users from the User table."""
    mocker.patch(
        _MOCK_MODULE + ".search_users",
        new_callable=AsyncMock,
        return_value=[
            ("user-1", "zamil.majdy@gmail.com"),
            ("user-2", "zamil.majdy@agpt.co"),
        ],
    )

    response = client.get("/admin/rate_limit/search_users", params={"query": "zamil"})

    assert response.status_code == 200
    results = response.json()
    assert len(results) == 2
    assert results[0]["user_email"] == "zamil.majdy@gmail.com"
    assert results[1]["user_email"] == "zamil.majdy@agpt.co"


def test_search_users_empty_results(
    mocker: pytest_mock.MockerFixture,
    admin_user_id: str,
) -> None:
    """Search with no matches returns empty list."""
    mocker.patch(
        _MOCK_MODULE + ".search_users",
        new_callable=AsyncMock,
        return_value=[],
    )

    response = client.get(
        "/admin/rate_limit/search_users", params={"query": "nonexistent"}
    )

    assert response.status_code == 200
    assert response.json() == []


def test_search_users_short_query_rejected(
    admin_user_id: str,
) -> None:
    """Query shorter than 3 characters should return 400."""
    response = client.get("/admin/rate_limit/search_users", params={"query": "ab"})
    assert response.status_code == 400


def test_search_users_negative_limit_clamped(
    mocker: pytest_mock.MockerFixture,
    admin_user_id: str,
) -> None:
    """Negative limit should be clamped to 1, not passed through."""
    mock_search = mocker.patch(
        _MOCK_MODULE + ".search_users",
        new_callable=AsyncMock,
        return_value=[],
    )

    response = client.get(
        "/admin/rate_limit/search_users", params={"query": "test", "limit": -1}
    )

    assert response.status_code == 200
    mock_search.assert_awaited_once_with("test", limit=1)


def test_search_users_requires_admin_role(mock_jwt_user) -> None:
    """Test that the search_users endpoint requires admin role."""
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]

    response = client.get("/admin/rate_limit/search_users", params={"query": "test"})
    assert response.status_code == 403


def test_search_users_nul_query_is_400_without_db_error(
    mocker: pytest_mock.MockerFixture,
    admin_user_id: str,
) -> None:
    """A NUL in the query is rejected before the DB, with the production
    ValueError mapping (400), and no Postgres/engine text in the body."""
    find_many = AsyncMock(return_value=[])
    mocker.patch("backend.data.user.prisma").user.find_many = find_many
    prod_app = fastapi.FastAPI()
    prod_app.include_router(rate_limit_admin_router)
    add_exception_handlers(prod_app)
    prod_app.dependency_overrides = app.dependency_overrides
    prod_client = fastapi.testclient.TestClient(prod_app, raise_server_exceptions=False)

    response = prod_client.get(
        "/admin/rate_limit/search_users", params={"query": "dan\x00a"}
    )

    assert response.status_code == 400
    assert "NUL" in response.json()["detail"]
    assert "22021" not in response.text
    assert "ConnectorError" not in response.text
    find_many.assert_not_called()


def test_search_users_escapes_like_wildcards(
    mocker: pytest_mock.MockerFixture,
    admin_user_id: str,
) -> None:
    """`_` and `%` reach Prisma's `contains` escaped, so they match literally."""
    find_many = AsyncMock(return_value=[])
    mocker.patch("backend.data.user.prisma").user.find_many = find_many

    response = client.get(
        "/admin/rate_limit/search_users", params={"query": " first_last%"}
    )

    assert response.status_code == 200
    assert find_many.await_args is not None
    where = find_many.await_args.kwargs["where"]
    assert where["OR"] == [
        {"email": {"contains": r"first\_last\%", "mode": "insensitive"}},
        {"name": {"contains": r"first\_last\%", "mode": "insensitive"}},
    ]
