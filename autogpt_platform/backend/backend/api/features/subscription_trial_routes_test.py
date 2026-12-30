from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import jwt
import pytest
from autogpt_libs.auth import config as auth_config
from autogpt_libs.auth import jwt_utils
from autogpt_libs.auth.service import FRONTEND_SERVICE_SUBJECT, SERVICE_TOKEN_AUDIENCE
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from jwt.algorithms import ECAlgorithm
from prisma.enums import SubscriptionTier

from backend.api.features import subscription_trial_routes as routes
from backend.api.features.billing.client_country import CLIENT_COUNTRY_SCOPE
from backend.data.subscription_trial import TrialState
from backend.data.subscription_trial_config import AcceptedTrialOffer
from backend.data.subscription_trial_invoice import TrialPaymentDue


@pytest.fixture(autouse=True)
def billing_return_origin(monkeypatch):
    settings = routes.Settings()
    settings.config.frontend_base_url = "https://platform.example.com"
    monkeypatch.setattr(routes, "Settings", lambda: settings)


@pytest.fixture(autouse=True)
def track_checkout_started(monkeypatch) -> AsyncMock:
    """Keep analytics off the network and let tests assert the event."""
    track = AsyncMock()
    monkeypatch.setattr(routes, "track_checkout_started", track)
    return track


@pytest.fixture
def trial() -> TrialState:
    now = datetime.now(UTC)
    return TrialState(
        id="trial-1",
        user_id="user-1",
        customer_id="cus_1",
        offer=AcceptedTrialOffer(
            version="api-v1",
            new_users_from=now - timedelta(days=1),
            duration_days=7,
            tier="PRO",
            billing_cycle="monthly",
            daily_cost_limit=250_000,
            weekly_cost_limit=1_000_000,
            total_cost_limit=1_000_000,
            onboarding_credit_amount=300,
            price_id="price_pro",
            unit_amount=2000,
            currency="usd",
        ),
        checkout_session_id="cs_1",
        subscription_id=None,
        checkout_attempt=0,
        success_url="https://example.com/ok",
        cancel_url="https://example.com/no",
        checkout_metadata={},
        status="checkout_pending",
        card_verified_at=None,
        started_at=None,
        ends_at=None,
        consumed_at=None,
        converted_at=None,
        cancel_at_period_end=False,
        cost_microdollars=0,
    )


@pytest.mark.asyncio
async def test_disabled_flag_hides_pending_enrollment(trial):
    with (
        patch.object(routes, "get_subscription_trial", AsyncMock(return_value=trial)),
        patch.object(routes, "get_trial_offer", AsyncMock(return_value=None)),
        patch.object(
            routes, "has_received_onboarding_credit", AsyncMock(return_value=False)
        ),
    ):
        status = await routes.get_trial_status(trial.user_id)
    assert not status.eligible
    assert status.status == "checkout_pending"


@pytest.mark.asyncio
@pytest.mark.parametrize("trial_status", ["checkout_pending", "trialing", "active"])
async def test_status_never_exposes_internal_spend_or_stripe_identifiers(
    trial, trial_status
):
    now = datetime.now(UTC)
    trial = trial.model_copy(
        update={
            "status": trial_status,
            "card_verified_at": now,
            "ends_at": now + timedelta(days=7),
            "consumed_at": None if trial_status == "checkout_pending" else now,
            "converted_at": now if trial_status == "active" else None,
        }
    )
    with (
        patch.object(routes, "get_subscription_trial", AsyncMock(return_value=trial)),
        patch.object(routes, "get_trial_offer", AsyncMock(return_value=trial.offer)),
        patch.object(
            routes, "has_received_onboarding_credit", AsyncMock(return_value=True)
        ),
        patch.object(
            routes,
            "get_user_by_id",
            AsyncMock(return_value=MagicMock(subscription_tier=SubscriptionTier.PRO)),
        ),
    ):
        status = await routes.get_trial_status(trial.user_id)
    public = status.model_dump_json()
    for private in (
        "customer_id",
        "price_id",
        "daily_cost_limit",
        "total_cost_limit",
        "user_id",
    ):
        assert private not in public
    assert status.onboarding_credits_previously_received
    assert not status.eligible
    assert status.active is (trial_status == "trialing")
    assert status.converted is (trial_status == "active")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "daily,weekly,total,expected",
    [
        (100_000_000, 20_000_000, 20_000_000, "lifetime"),
        (250_000, 1_000_000, 1_000_000, "rolling"),
        (5_000_000, 1_000_000, 2_000_000, "rolling"),
        (2_000_000, 2_000_000, 2_000_000, "lifetime"),
    ],
)
async def test_status_exposes_accepted_usage_policy(
    trial, daily, weekly, total, expected
):
    trial = trial.model_copy(
        update={
            "status": "active",
            "offer": trial.offer.model_copy(
                update={
                    "daily_cost_limit": daily,
                    "weekly_cost_limit": weekly,
                    "total_cost_limit": total,
                }
            ),
        }
    )
    with (
        patch.object(routes, "get_subscription_trial", AsyncMock(return_value=trial)),
        patch.object(
            routes, "has_received_onboarding_credit", AsyncMock(return_value=False)
        ),
    ):
        status = await routes.get_trial_status(trial.user_id)
    assert status.model_dump().get("usage_policy") == expected


@pytest.mark.asyncio
async def test_status_exposes_safe_rejection_reason(trial):
    trial = trial.model_copy(
        update={"status": "canceled", "rejection_reason": "intro_offer_already_used"}
    )
    with (
        patch.object(routes, "get_subscription_trial", AsyncMock(return_value=trial)),
        patch.object(
            routes, "has_received_onboarding_credit", AsyncMock(return_value=False)
        ),
    ):
        status = await routes.get_trial_status(trial.user_id)
    assert status.model_dump().get("rejection_reason") == "intro_offer_already_used"


@pytest.mark.asyncio
@pytest.mark.parametrize("consumed", [False, True])
async def test_a_prepaid_card_refused_before_the_start_leaves_the_trial_on_offer(
    trial, consumed
):
    """Swapped in during the trial instead, it ends a trial that was used."""
    trial = trial.model_copy(
        update={
            "status": "canceled",
            "rejection_reason": "prepaid_card",
            "consumed_at": datetime.now(UTC) if consumed else None,
        }
    )
    with (
        patch.object(routes, "get_subscription_trial", AsyncMock(return_value=trial)),
        patch.object(routes, "get_trial_offer", AsyncMock(return_value=trial.offer)),
        patch.object(
            routes, "has_received_onboarding_credit", AsyncMock(return_value=False)
        ),
        patch.object(
            routes,
            "get_user_by_id",
            AsyncMock(
                return_value=MagicMock(subscription_tier=SubscriptionTier.NO_TIER)
            ),
        ),
    ):
        status = await routes.get_trial_status(trial.user_id)
    assert status.eligible is not consumed
    # The page still says why the last card was refused.
    assert status.rejection_reason == "prepaid_card"
    assert status.offer is not None and status.offer.token == trial.offer.token


@pytest.mark.asyncio
async def test_past_due_status_carries_the_open_invoice(trial):
    trial = trial.model_copy(update={"status": "past_due", "subscription_id": "sub_1"})
    due = TrialPaymentDue(
        amount_due=5000,
        currency="usd",
        payment_url="https://invoice.stripe.com/i/acct_1/test_inv_1",
    )
    with (
        patch.object(routes, "get_subscription_trial", AsyncMock(return_value=trial)),
        patch.object(
            routes, "has_received_onboarding_credit", AsyncMock(return_value=False)
        ),
        patch.object(
            routes, "get_trial_payment_due", AsyncMock(return_value=due)
        ) as lookup,
    ):
        status = await routes.get_trial_status(trial.user_id)
    assert status.payment_due == due
    lookup.assert_awaited_once_with(trial)


@pytest.mark.asyncio
async def test_status_without_a_failed_charge_has_no_payment_due(trial):
    with (
        patch.object(routes, "get_subscription_trial", AsyncMock(return_value=trial)),
        patch.object(routes, "get_trial_offer", AsyncMock(return_value=None)),
        patch.object(
            routes, "has_received_onboarding_credit", AsyncMock(return_value=False)
        ),
    ):
        status = await routes.get_trial_status(trial.user_id)
    assert status.payment_due is None


@pytest.mark.asyncio
async def test_checkout_uses_authenticated_identity_and_server_return_urls(trial):
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.get_user_id] = lambda: trial.user_id
    app.dependency_overrides[routes.enforce_subscription_status_rate_limit] = (
        lambda: None
    )
    with patch.object(
        routes,
        "create_trial_checkout",
        AsyncMock(return_value="https://checkout.stripe.com/test"),
    ) as checkout:
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="https://example.com"
        ) as client:
            response = await client.post(
                "/credits/trial",
                json={"offer_token": trial.offer.token, "return_to": "onboarding"},
                headers={"X-Datafast-Visitor-Id": "visitor-1"},
            )
    assert response.status_code == 200
    params = checkout.await_args.kwargs
    assert params["user_id"] == trial.user_id
    assert (
        params["success_url"] == "https://platform.example.com/onboarding?trial=success"
    )
    assert (
        params["cancel_url"]
        == "https://platform.example.com/onboarding?trial=cancelled"
    )
    assert params["metadata"]["datafast_visitor_id"] == "visitor-1"


@pytest.mark.asyncio
async def test_checkout_sends_checkout_started_for_the_reserved_plan(
    trial, track_checkout_started
):
    with (
        patch.object(
            routes,
            "create_trial_checkout",
            AsyncMock(return_value="https://checkout.stripe.com/test"),
        ),
        patch.object(routes, "get_subscription_trial", AsyncMock(return_value=trial)),
    ):
        await routes.start_trial_checkout(
            routes.TrialCheckoutRequest(
                offer_token=trial.offer.token, return_to="onboarding"
            ),
            trial.user_id,
        )

    track_checkout_started.assert_awaited_once_with(
        user_id=trial.user_id,
        checkout_kind="trial",
        surface="onboarding",
        subscription_tier="PRO",
        billing_cycle="monthly",
    )


@pytest.mark.asyncio
async def test_checkout_started_survives_an_unreadable_trial(
    trial, track_checkout_started
):
    with (
        patch.object(
            routes,
            "create_trial_checkout",
            AsyncMock(return_value="https://checkout.stripe.com/test"),
        ),
        patch.object(
            routes,
            "get_subscription_trial",
            AsyncMock(side_effect=RuntimeError("db down")),
        ),
    ):
        response = await routes.start_trial_checkout(
            routes.TrialCheckoutRequest(offer_token=trial.offer.token),
            trial.user_id,
        )

    assert response.url == "https://checkout.stripe.com/test"
    assert track_checkout_started.await_args.kwargs["subscription_tier"] is None
    assert track_checkout_started.await_args.kwargs["surface"] == "billing"


@pytest.mark.asyncio
async def test_unavailable_offer_is_conflict_not_success(trial):
    with patch.object(
        routes,
        "create_trial_checkout",
        AsyncMock(side_effect=routes.TrialUnavailable("Offer changed")),
    ):
        with pytest.raises(routes.HTTPException) as error:
            await routes.start_trial_checkout(
                routes.TrialCheckoutRequest(offer_token=trial.offer.token),
                trial.user_id,
            )
    assert error.value.status_code == 409


@pytest.mark.asyncio
async def test_full_trial_hides_a_pending_enrollments_offer(trial):
    """No seat, no card screen: the cap is enforced before anyone pays."""
    with (
        patch.object(routes, "get_subscription_trial", AsyncMock(return_value=trial)),
        patch.object(routes, "get_trial_offer", AsyncMock(return_value=trial.offer)),
        patch.object(
            routes, "has_received_onboarding_credit", AsyncMock(return_value=False)
        ),
        patch.object(
            routes, "trial_seat_available", AsyncMock(return_value=False)
        ) as seat,
    ):
        status = await routes.get_trial_status(trial.user_id)
    assert not status.eligible
    assert seat.await_args.kwargs["trial_id"] == trial.id


@pytest.mark.asyncio
@pytest.mark.parametrize("tier", list(SubscriptionTier))
async def test_pending_enrollment_only_offers_a_trial_without_an_existing_plan(
    trial, tier
):
    with (
        patch.object(routes, "get_subscription_trial", AsyncMock(return_value=trial)),
        patch.object(routes, "get_trial_offer", AsyncMock(return_value=trial.offer)),
        patch.object(
            routes, "has_received_onboarding_credit", AsyncMock(return_value=False)
        ),
        patch.object(routes, "trial_seat_available", AsyncMock(return_value=True)),
        patch.object(
            routes,
            "get_user_by_id",
            AsyncMock(return_value=MagicMock(subscription_tier=tier)),
        ),
    ):
        status = await routes.get_trial_status(trial.user_id)
    assert status.eligible is (tier == SubscriptionTier.NO_TIER)
    assert status.status == "checkout_pending"


@pytest.mark.asyncio
async def test_full_trial_offers_nothing_to_a_new_visitor(trial):
    """A first-time visitor sees no offer at all rather than a doomed one."""
    with (
        patch.object(routes, "get_subscription_trial", AsyncMock(return_value=None)),
        patch.object(routes, "get_trial_offer", AsyncMock(return_value=trial.offer)),
        patch.object(routes, "trial_seat_available", AsyncMock(return_value=False)),
        patch.object(routes, "get_user_by_id", AsyncMock()) as user,
    ):
        status = await routes.get_trial_status("user-1")
    assert not status.eligible
    assert status.offer is None
    # answered from the cap alone -- no user lookup, no Stripe round-trip
    user.assert_not_awaited()


def _app(trial):
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.get_user_id] = lambda: trial.user_id
    app.dependency_overrides[routes.enforce_subscription_status_rate_limit] = (
        lambda: None
    )
    return app


def _es256_key():
    return ec.generate_private_key(ec.SECP256R1())


@pytest.fixture
def frontend_key(monkeypatch):
    """The frontend's JWKS signing key, as the backend would fetch it."""
    key = _es256_key()
    jwk = ECAlgorithm.to_jwk(key.public_key(), as_dict=True)
    jwk.update({"kid": "frontend-1", "alg": "ES256", "use": "sig"})
    monkeypatch.setenv("JWT_JWKS_URL", "https://platform.example.com/api/auth/jwks")
    monkeypatch.setattr(auth_config, "_settings", auth_config.Settings())
    monkeypatch.setattr(jwt_utils, "_jwks_client", None)
    monkeypatch.setattr(jwt_utils, "_jwks_client_url", None)
    monkeypatch.setattr(jwt.PyJWKClient, "fetch_data", lambda self: {"keys": [jwk]})
    return key


def _country_token(key, country, **overrides) -> str:
    now = int(datetime.now(UTC).timestamp())
    claims = {
        "sub": FRONTEND_SERVICE_SUBJECT,
        "aud": SERVICE_TOKEN_AUDIENCE,
        "scope": CLIENT_COUNTRY_SCOPE,
        "country": country,
        "iat": now,
        "exp": now + 60,
        **overrides,
    }
    return jwt.encode(claims, key, algorithm="ES256", headers={"kid": "frontend-1"})


async def _status_country(trial, headers) -> str | None:
    with (
        patch.object(routes, "get_subscription_trial", AsyncMock(return_value=None)),
        patch.object(routes, "get_trial_offer", AsyncMock(return_value=None)) as offer,
    ):
        async with AsyncClient(
            transport=ASGITransport(app=_app(trial)), base_url="https://example.com"
        ) as client:
            response = await client.get("/credits/trial", headers=headers)
    assert response.status_code == 200
    assert response.json()["eligible"] is False
    assert response.json()["offer"] is None
    return offer.await_args.kwargs["country"]


@pytest.mark.asyncio
async def test_status_asks_the_flag_with_the_country_the_proxy_signed(
    trial, frontend_key
):
    token = _country_token(frontend_key, "IN")
    assert await _status_country(trial, {"X-Client-Country-Token": token}) == "IN"


@pytest.mark.asyncio
async def test_a_country_claimed_directly_to_the_backend_is_ignored(
    trial, frontend_key
):
    """A caller holding its own bearer token can reach the backend without the
    proxy; whatever country it types in a plain header is no country at all."""
    headers = {"X-Client-Country": "US", "X-Client-Country-Token": "US"}
    assert await _status_country(trial, headers) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "forge",
    [
        # signed with a key the caller made up
        lambda key: _country_token(_es256_key(), "US"),
        # a real frontend token, but for another purpose
        lambda key: _country_token(key, "US", scope="auth-email:send"),
        # a user's own token presented as the proxy's
        lambda key: _country_token(key, "US", sub="user-1", aud="authenticated"),
        lambda key: _country_token(key, "US", exp=1),
        lambda key: jwt.encode(
            {
                "sub": FRONTEND_SERVICE_SUBJECT,
                "aud": SERVICE_TOKEN_AUDIENCE,
                "scope": CLIENT_COUNTRY_SCOPE,
                "country": "US",
            },
            "a-shared-secret-anyone-could-guess-0123456789",
            algorithm="HS256",
        ),
        lambda key: _country_token(key, ["US"]),
    ],
    ids=["foreign-key", "other-scope", "user-token", "expired", "hs256", "non-string"],
)
async def test_a_country_token_the_frontend_did_not_issue_is_ignored(
    trial, frontend_key, forge
):
    headers = {"X-Client-Country-Token": forge(frontend_key)}
    assert await _status_country(trial, headers) is None


@pytest.mark.asyncio
async def test_pending_enrollment_is_hidden_once_the_flag_excludes_it(trial):
    """Reserving while eligible does not keep the offer visible after exclusion."""
    with (
        patch.object(routes, "get_subscription_trial", AsyncMock(return_value=trial)),
        patch.object(routes, "get_trial_offer", AsyncMock(return_value=None)),
        patch.object(
            routes, "has_received_onboarding_credit", AsyncMock(return_value=False)
        ),
    ):
        status = await routes.get_trial_status(trial.user_id, "IN")
    assert not status.eligible


@pytest.mark.asyncio
async def test_checkout_carries_only_the_signed_country(trial, frontend_key):
    with patch.object(
        routes,
        "create_trial_checkout",
        AsyncMock(return_value="https://checkout.stripe.com/test"),
    ) as checkout:
        async with AsyncClient(
            transport=ASGITransport(app=_app(trial)), base_url="https://example.com"
        ) as client:
            for headers in (
                {"X-Client-Country-Token": _country_token(frontend_key, "DE")},
                {"X-Client-Country": "US"},
                {},
            ):
                response = await client.post(
                    "/credits/trial",
                    json={"offer_token": trial.offer.token},
                    headers=headers,
                )
                assert response.status_code == 200
    countries = [call.kwargs["country"] for call in checkout.await_args_list]
    assert countries == ["DE", None, None]


def test_country_header_is_not_advertised_as_api_surface():
    """Browsers must not learn to set it; only the proxy does."""
    app = FastAPI()
    app.include_router(routes.router)
    assert "X-Client-Country" not in str(app.openapi())
