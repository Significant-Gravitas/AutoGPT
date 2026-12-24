"""The usage routes while the plan changes between their reads. Only what the database, Redis and the flag service hold is stubbed."""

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
NO_PLAN = SubscriptionTier.NO_TIER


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


def _reading(*tiers: SubscriptionTier | Exception):
    """The plan as each read of it finds it; the last one stands."""
    left = list(tiers)

    async def read(user_id: str) -> UsageActivationState:
        tier = left.pop(0) if len(left) > 1 else left[0]
        if isinstance(tier, Exception):
            raise tier
        return UsageActivationState(
            user_id=user_id, tier=tier, ready=True, generation=None
        )

    return read


def _plan_reads(
    monkeypatch: pytest.MonkeyPatch, *tiers: SubscriptionTier | Exception
) -> AsyncMock:
    reads = AsyncMock(side_effect=_reading(*tiers))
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


def test_a_plan_bought_between_the_reads_is_not_reported_as_none(client, monkeypatch):
    # With payments on, no plan allows nothing, which needs no counters.
    monkeypatch.setattr(rate_limit, "is_platform_payment_enabled", lambda: True)
    monkeypatch.setattr(
        rate_limit, "_maybe_reconcile_stripe_tier", AsyncMock(return_value=False)
    )
    _plan_reads(monkeypatch, NO_PLAN, PRO)

    response = client.get("/usage")

    assert response.status_code == 200, response.text
    assert (response.json()["tier"], response.json()["state"]) == ("PRO", "ok")


def test_a_plan_that_keeps_changing_asks_to_try_again_shortly(client, monkeypatch):
    reads = _plan_reads(monkeypatch, *[PRO, MAX] * 10)

    response = client.get("/usage")

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "3"
    # Limits, then usage, three times.
    assert reads.await_count == 6


def test_a_plan_that_cannot_be_read_stays_an_error(client, monkeypatch):
    reads = _plan_reads(monkeypatch, PRO, ConnectionError("database is down"))

    response = client.get("/usage")

    assert response.status_code == 500
    assert reads.await_count == 2


class _Counters:
    """The spend counters and the reset lock, in place of Redis."""

    def __init__(self, **spent: int) -> None:
        self.spent = spent

    async def get(self, key: str) -> int:
        return next((n for name, n in self.spent.items() if f":{name}:" in key), 0)

    async def set(self, *_args, **_kwargs) -> bool:
        return True

    async def delete(self, key: str) -> None:
        self.spent = {n: v for n, v in self.spent.items() if f":{n}:" not in key}

    async def eval(self, _script: str, _keys: int, key: str, delta: int) -> None:
        for name in self.spent:
            if f":{name}:" in key:
                self.spent[name] = max(0, self.spent[name] - delta)

    def pipeline(self, transaction: bool) -> MagicMock:
        return MagicMock(execute=AsyncMock())


@pytest.fixture
def credit_model(monkeypatch):
    """A PRO account out of its daily usage, with credits to reset it."""
    monkeypatch.setattr(chat_routes.config, "rate_limit_reset_cost", 100)
    monkeypatch.setattr(chat_routes.config, "daily_cost_limit_microdollars", 1_000)
    monkeypatch.setattr(chat_routes.config, "weekly_cost_limit_microdollars", 10_000)
    monkeypatch.setattr(chat_routes.settings.config, "enable_credit", True)
    monkeypatch.setattr(chat_routes, "org_plan_decides", AsyncMock(return_value=False))
    credit_model = MagicMock(
        spend_credits=AsyncMock(return_value=900), grant_credits=AsyncMock()
    )
    monkeypatch.setattr(
        chat_routes, "get_user_credit_model", AsyncMock(return_value=credit_model)
    )
    return credit_model


def _spend_a_day(monkeypatch) -> None:
    # PRO allows 1.25 times the base: 1,250 a day and 12,500 a week.
    counters = _Counters(daily=1_250, weekly=2_500)
    monkeypatch.setattr(rate_limit, "get_redis_async", AsyncMock(return_value=counters))


def test_a_plan_that_changes_as_the_reset_is_paid_for_answers_success(
    client, monkeypatch, credit_model
):
    plan = _plan_reads(monkeypatch, PRO)
    _spend_a_day(monkeypatch)

    async def charge(**_kwargs) -> int:
        plan.side_effect = _reading(MAX)
        return 900

    credit_model.spend_credits.side_effect = charge

    response = client.post("/usage/reset")

    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["success"], body["credits_charged"]) == (True, 100)
    assert (body["usage"]["tier"], body["usage"]["daily"]["percent_used"]) == ("MAX", 0)
    credit_model.spend_credits.assert_awaited_once()
    credit_model.grant_credits.assert_not_awaited()


@pytest.mark.parametrize(
    "plan_after_the_reset",
    [[MAX, PRO] * 10, [ConnectionError("database is down")]],
    ids=["keeps changing", "cannot be read"],
)
def test_a_paid_reset_answers_success_when_usage_cannot_be_read_again(
    client, monkeypatch, credit_model, plan_after_the_reset
):
    plan = _plan_reads(monkeypatch, PRO)
    _spend_a_day(monkeypatch)

    async def count_the_reset(_user_id: str) -> None:
        plan.side_effect = _reading(*plan_after_the_reset)

    monkeypatch.setattr(chat_routes, "increment_daily_reset_count", count_the_reset)

    response = client.post("/usage/reset")

    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["success"], body["remaining_balance"]) == (True, 900)
    # The plan it was paid under, as the reset left it.
    assert body["usage"]["tier"] == "PRO"
    assert body["usage"]["daily"]["percent_used"] == 0
    assert body["usage"]["weekly"]["percent_used"] == 10
    credit_model.spend_credits.assert_awaited_once()
    credit_model.grant_credits.assert_not_awaited()
