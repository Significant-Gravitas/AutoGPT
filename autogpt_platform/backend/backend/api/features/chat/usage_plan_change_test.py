"""GET /usage while the plan changes between its reads of the limits and of the
usage. Only what the database, Redis and the flag service hold is stubbed."""

from unittest.mock import AsyncMock, MagicMock

import fastapi
import fastapi.testclient
import pytest
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from autogpt_libs.auth.models import RequestContext

from backend.api.features.chat import routes as chat_routes
from backend.copilot import rate_limit, usage_activation
from backend.copilot.rate_limit import SubscriptionTier
from backend.data import entitlement_limits
from backend.data.pro_activation import UsageActivationState

PRO, MAX = SubscriptionTier.PRO, SubscriptionTier.MAX


@pytest.fixture
def client(mock_jwt_user, test_user_id):
    app = fastapi.FastAPI()
    app.include_router(chat_routes.router)
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    app.dependency_overrides[get_request_context] = lambda: RequestContext(
        user_id=test_user_id,
        org_id="personal-org",
        team_id=None,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )
    return fastapi.testclient.TestClient(app, raise_server_exceptions=False)


def _plan_reads(
    monkeypatch: pytest.MonkeyPatch, *tiers: SubscriptionTier | Exception
) -> AsyncMock:
    """The plan as each read of it finds it; the last one stands."""
    left = list(tiers)

    async def read(user_id: str) -> UsageActivationState:
        tier = left.pop(0) if len(left) > 1 else left[0]
        if isinstance(tier, Exception):
            raise tier
        return UsageActivationState(
            user_id=user_id, tier=tier, ready=True, generation=None
        )

    reads = AsyncMock(side_effect=read)
    monkeypatch.setattr(
        usage_activation,
        "pro_activation_db",
        lambda: MagicMock(get_usage_activation_state=reads),
    )
    monkeypatch.setattr(
        entitlement_limits, "team_org_id_for", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        rate_limit, "_fetch_cost_limits_flag", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        rate_limit, "_fetch_tier_multipliers_flag", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(
        rate_limit,
        "get_redis_async",
        AsyncMock(return_value=MagicMock(get=AsyncMock(return_value=None))),
    )
    return reads


def test_a_plan_that_changes_between_the_reads_is_read_again(client, monkeypatch):
    reads = _plan_reads(monkeypatch, PRO, MAX)

    response = client.get("/usage")

    assert response.status_code == 200, response.text
    assert response.json()["tier"] == "MAX"
    # Limits, then usage, twice.
    assert reads.await_count == 4


def test_a_plan_that_keeps_changing_asks_to_try_again_shortly(client, monkeypatch):
    _plan_reads(monkeypatch, *[PRO, MAX] * 10)

    response = client.get("/usage")

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "3"


def test_a_plan_that_cannot_be_read_stays_an_error(client, monkeypatch):
    reads = _plan_reads(monkeypatch, PRO, ConnectionError("database is down"))

    response = client.get("/usage")

    assert response.status_code == 500
    assert reads.await_count == 2
