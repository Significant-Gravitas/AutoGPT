"""Tests for the credit ledger routes."""

import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from unittest.mock import ANY, AsyncMock, MagicMock, Mock

import fastapi
import fastapi.testclient
import pytest
import pytest_mock
import stripe
from autogpt_libs.auth import get_request_context, get_user_id, requires_user
from autogpt_libs.auth.models import RequestContext
from fastapi.routing import APIRoute
from pytest_snapshot.plugin import Snapshot

from backend.api.features.billing.credits.routes import (
    TEAM_ORG_CHECKOUT_REFUSED,
    TEAM_ORG_REFUND_REFUSED,
    TEAM_ORG_TOP_UP_REFUSED,
    get_credit_history,
    router,
)
from backend.api.rest_api import app as real_app
from backend.api.utils.exceptions import add_exception_handlers
from backend.data.credit import (
    MAX_TOP_UP_AMOUNT,
    AutoTopUpConfig,
    UserCredit,
    UserCreditBase,
)
from backend.data.model import TransactionHistory
from backend.data.org_credit import OrgCreditModel
from backend.data.spend_view import SpendView

app = fastapi.FastAPI()
app.include_router(router)
client = fastapi.testclient.TestClient(app)


@pytest.fixture(autouse=True)
def setup_app_auth(mock_jwt_user, test_user_id):
    from autogpt_libs.auth.dependencies import get_request_context
    from autogpt_libs.auth.jwt_utils import get_jwt_payload
    from autogpt_libs.auth.models import RequestContext

    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]

    # The real get_request_context queries Prisma to resolve the personal org,
    # which closes the test event loop between sync TestClient calls.
    async def _fake_request_context() -> RequestContext:
        return RequestContext(
            user_id=test_user_id,
            org_id="test-org",
            team_id=None,
            is_org_owner=True,
            is_org_admin=True,
            is_org_billing_manager=False,
            is_team_admin=True,
            is_team_billing_manager=False,
            seat_status="ACTIVE",
        )

    app.dependency_overrides[get_request_context] = _fake_request_context
    yield
    app.dependency_overrides.clear()


@asynccontextmanager
async def _live_access_held(*_args, **_kwargs):
    yield True


@asynccontextmanager
async def _spend_view_held(user_id: str, organization_id: str, **_kwargs):
    yield SpendView(user_id=user_id, organization_id=organization_id, kind="own")


@pytest.fixture(autouse=True)
def _live_access(monkeypatch):
    """The role check on the faked context still runs; only its live re-check
    against the database is held open, since these TestClient requests have no
    database (as in v1_credits_authz_test)."""
    monkeypatch.setattr(
        "backend.api.live_auth.live_org_permission_barrier", _live_access_held
    )
    monkeypatch.setattr("backend.api.live_auth.live_spend_view", _spend_view_held)


@pytest.fixture(autouse=True)
def track_checkout_started(mocker: pytest_mock.MockFixture) -> AsyncMock:
    """Keep analytics off the network and let tests assert the event."""
    return mocker.patch(
        "backend.api.features.billing.credits.routes.track_checkout_started",
        new_callable=AsyncMock,
    )


@pytest.fixture(autouse=True)
def account_open(mocker: pytest_mock.MockFixture) -> AsyncMock:
    """The auto top-up route asks the database whether the account is closed."""
    return mocker.patch(
        "backend.api.features.billing.credits.routes.refuse_closed_account",
        new_callable=AsyncMock,
    )


EXPECTED_OPERATIONS = {
    ("get", "/api/credits"),
    ("post", "/api/credits"),
    ("patch", "/api/credits"),
    ("post", "/api/credits/{transaction_key}/refund"),
    ("get", "/api/credits/auto-top-up"),
    ("post", "/api/credits/auto-top-up"),
    ("get", "/api/credits/transactions"),
    ("get", "/api/credits/refunds"),
    ("get", "/api/credits/invoices"),
}


@pytest.mark.parametrize("method,path", sorted(EXPECTED_OPERATIONS))
def test_credit_operation_is_published(method: str, path: str):
    operation = real_app.openapi()["paths"][path][method]
    assert operation["tags"] == ["v1", "credits"]
    assert "security" in operation


@pytest.mark.parametrize("path", sorted({p for _, p in EXPECTED_OPERATIONS}))
def test_credit_route_requires_an_authenticated_user(path: str):
    """`security` in the schema does not prove this: each handler's own
    Security(get_user_id) puts it there, so removing the router's requires_user
    leaves the schema unchanged. Assert the dependency."""
    for route in real_app.routes:
        if isinstance(route, APIRoute) and route.path == path:
            assert "requires_user" in {
                d.call.__name__ for d in route.dependant.dependencies if d.call
            }


def test_credit_surface_has_no_other_operations():
    served = {
        (method.lower(), route.path)
        for route in real_app.routes
        if isinstance(route, APIRoute)
        and route.endpoint.__module__ == "backend.api.features.billing.credits.routes"
        for method in route.methods
        if method != "HEAD"
    }
    assert served == EXPECTED_OPERATIONS


# The subscription and Stripe routes share the /credits prefix from their own
# module; /credits/{transaction_key}/refund is the only wildcard among them.
@pytest.mark.parametrize(
    "path,module",
    [
        (
            "/api/credits/subscription",
            "backend.api.features.billing.subscriptions.routes",
        ),
        (
            "/api/credits/manage",
            "backend.api.features.billing.subscriptions.routes",
        ),
        (
            "/api/credits/stripe_webhook",
            "backend.api.features.billing.subscriptions.routes",
        ),
        ("/api/credits/transactions", "backend.api.features.billing.credits.routes"),
        (
            "/api/credits/{transaction_key}/refund",
            "backend.api.features.billing.credits.routes",
        ),
    ],
)
def test_credit_subpath_is_served_by_the_expected_module(path: str, module: str):
    handlers = {
        route.endpoint.__module__
        for route in real_app.routes
        if isinstance(route, APIRoute) and route.path == path
    }
    assert handlers == {module}


def test_get_user_credits(
    mocker: pytest_mock.MockFixture,
    snapshot: Snapshot,
) -> None:
    """Test get user credits endpoint"""
    mock_credit_model = Mock()
    mock_credit_model.get_credits = AsyncMock(return_value=1000)
    mocker.patch(
        "backend.api.features.billing.credits.routes.get_credit_model",
        return_value=mock_credit_model,
    )

    response = client.get("/credits")

    assert response.status_code == 200
    response_data = response.json()
    assert response_data["credits"] == 1000

    snapshot.snapshot_dir = "snapshots"
    snapshot.assert_match(
        json.dumps(response_data, indent=2, sort_keys=True),
        "cred_bal",
    )


def test_request_top_up(
    mocker: pytest_mock.MockFixture,
    snapshot: Snapshot,
) -> None:
    """Test request top up endpoint"""
    mock_credit_model = Mock()
    mock_credit_model.top_up_intent = AsyncMock(
        return_value="https://checkout.example.com/session123"
    )
    mocker.patch(
        "backend.api.features.billing.credits.routes.get_credit_model",
        return_value=mock_credit_model,
    )

    request_data = {"credit_amount": 500}

    response = client.post("/credits", json=request_data)

    assert response.status_code == 200
    response_data = response.json()
    assert "checkout_url" in response_data

    snapshot.snapshot_dir = "snapshots"
    snapshot.assert_match(
        json.dumps(response_data, indent=2, sort_keys=True),
        "cred_topup_req",
    )


def test_request_top_up_sends_checkout_started(
    mocker: pytest_mock.MockFixture,
    track_checkout_started: AsyncMock,
    test_user_id: str,
) -> None:
    mock_credit_model = Mock()
    mock_credit_model.top_up_intent = AsyncMock(
        return_value="https://checkout.example.com/session123"
    )
    mocker.patch(
        "backend.api.features.billing.credits.routes.get_credit_model",
        return_value=mock_credit_model,
    )

    response = client.post(
        "/credits", json={"credit_amount": 500, "surface": "billing"}
    )

    assert response.status_code == 200
    track_checkout_started.assert_awaited_once_with(
        user_id=test_user_id, checkout_kind="top_up", surface="billing"
    )


def test_request_top_up_without_a_checkout_sends_no_checkout_started(
    mocker: pytest_mock.MockFixture,
    track_checkout_started: AsyncMock,
) -> None:
    """With credits disabled there is no checkout session, so no checkout started."""
    mock_credit_model = Mock()
    mock_credit_model.top_up_intent = AsyncMock(return_value="")
    mocker.patch(
        "backend.api.features.billing.credits.routes.get_credit_model",
        return_value=mock_credit_model,
    )

    response = client.post(
        "/credits", json={"credit_amount": 500, "surface": "billing"}
    )

    assert response.status_code == 200
    track_checkout_started.assert_not_awaited()


def test_request_top_up_in_a_team_organization_says_autogpt_adds_its_credits(
    mocker: pytest_mock.MockFixture,
    track_checkout_started: AsyncMock,
) -> None:
    """A team organization has no checkout of its own, so its billing
    manager hears why instead of a server error."""
    mocker.patch(
        "backend.api.features.billing.credits.routes.get_credit_model",
        AsyncMock(return_value=OrgCreditModel("team-org")),
    )

    response = client.post(
        "/credits", json={"credit_amount": 500, "surface": "billing"}
    )

    assert response.status_code == 409
    assert response.json() == {"detail": TEAM_ORG_TOP_UP_REFUSED}
    track_checkout_started.assert_not_awaited()


def test_request_top_up_forwards_datafast_headers(
    mocker: pytest_mock.MockFixture,
) -> None:
    """DataFast attribution headers are forwarded to top_up_intent."""
    mock_credit_model = Mock()
    mock_credit_model.top_up_intent = AsyncMock(
        return_value="https://checkout.example.com/session123"
    )
    mocker.patch(
        "backend.api.features.billing.credits.routes.get_credit_model",
        return_value=mock_credit_model,
    )

    response = client.post(
        "/credits",
        json={"credit_amount": 500},
        headers={
            "X-Datafast-Visitor-Id": "vis_1",
            "X-Datafast-Session-Id": "ses_1",
        },
    )

    assert response.status_code == 200
    mock_credit_model.top_up_intent.assert_awaited_once_with(
        ANY,
        500,
        datafast_visitor_id="vis_1",
        datafast_session_id="ses_1",
    )


def test_get_auto_top_up(
    mocker: pytest_mock.MockFixture,
    snapshot: Snapshot,
) -> None:
    """Test get auto top-up configuration endpoint"""
    mock_config = AutoTopUpConfig(threshold=100, amount=500)

    mocker.patch(
        "backend.api.features.billing.credits.routes.get_auto_top_up",
        return_value=mock_config,
    )

    response = client.get("/credits/auto-top-up")

    assert response.status_code == 200
    response_data = response.json()
    assert response_data["threshold"] == 100
    assert response_data["amount"] == 500

    snapshot.snapshot_dir = "snapshots"
    snapshot.assert_match(
        json.dumps(response_data, indent=2, sort_keys=True),
        "cred_topup_cfg",
    )


def test_configure_auto_top_up(
    mocker: pytest_mock.MockFixture,
    snapshot: Snapshot,
) -> None:
    """Test configure auto top-up endpoint - this test would have caught the enum casting bug"""
    # Mock the set_auto_top_up function to avoid database operations
    mocker.patch(
        "backend.api.features.billing.credits.routes.set_auto_top_up",
        return_value=None,
    )

    # Mock credit model to avoid Stripe API calls
    mock_credit_model = mocker.AsyncMock()
    mock_credit_model.get_credits.return_value = 50  # Current balance below threshold
    mock_credit_model.top_up_credits.return_value = None

    mocker.patch(
        "backend.api.features.billing.credits.routes.get_credit_model",
        return_value=mock_credit_model,
    )

    # Test data
    request_data = {
        "threshold": 100,
        "amount": 500,
    }

    response = client.post("/credits/auto-top-up", json=request_data)

    # This should succeed with our fix, but would have failed before with the enum casting error
    assert response.status_code == 200
    assert response.json() == "Auto top-up settings updated"


def test_a_closed_account_cannot_set_auto_top_up(
    mocker: pytest_mock.MockFixture, account_open: AsyncMock
) -> None:
    """Closing switched it off; for a few seconds after the close another
    worker's cache can still let an old token through."""
    account_open.side_effect = fastapi.HTTPException(
        status_code=401, detail="This account is closed."
    )
    saved = mocker.patch("backend.api.features.billing.credits.routes.set_auto_top_up")
    model = mocker.AsyncMock()
    mocker.patch(
        "backend.api.features.billing.credits.routes.get_credit_model",
        return_value=model,
    )

    response = client.post(
        "/credits/auto-top-up", json={"threshold": 1000, "amount": 1000}
    )

    assert response.status_code == 401
    model.top_up_credits.assert_not_called()
    saved.assert_not_called()


def test_auto_top_up_set_as_the_account_closed_is_switched_off(
    mocker: pytest_mock.MockFixture, account_open: AsyncMock
) -> None:
    """The account closed while the request ran: closing's sweep may have
    switched auto top-up off already, so the write is undone here."""
    account_open.side_effect = [
        None,
        fastapi.HTTPException(status_code=401, detail="This account is closed."),
    ]
    saved = mocker.patch("backend.api.features.billing.credits.routes.set_auto_top_up")
    model = mocker.AsyncMock()
    model.get_credits.return_value = 5000
    mocker.patch(
        "backend.api.features.billing.credits.routes.get_credit_model",
        return_value=model,
    )

    response = client.post(
        "/credits/auto-top-up", json={"threshold": 1000, "amount": 1000}
    )

    assert response.status_code == 401
    assert saved.await_args_list[-1].args[1] == AutoTopUpConfig(threshold=0, amount=0)


def test_configure_auto_top_up_refuses_when_model_has_no_payment_path(
    mocker: pytest_mock.MockFixture,
) -> None:
    set_auto_top_up = mocker.patch(
        "backend.api.features.billing.credits.routes.set_auto_top_up"
    )

    mock_credit_model = mocker.AsyncMock()
    mock_credit_model.get_credits.return_value = 50
    mock_credit_model.top_up_credits.side_effect = NotImplementedError(
        "Org-level Stripe top-up not yet implemented"
    )
    mocker.patch(
        "backend.api.features.billing.credits.routes.get_credit_model",
        return_value=mock_credit_model,
    )

    response = client.post(
        "/credits/auto-top-up", json={"threshold": 500, "amount": 500}
    )

    assert response.status_code == 501
    set_auto_top_up.assert_not_called()


def test_configure_auto_top_up_validation_errors(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Test configure auto top-up endpoint validation"""
    # Mock set_auto_top_up to avoid database operations for successful case
    mocker.patch("backend.api.features.billing.credits.routes.set_auto_top_up")

    # Mock credit model to avoid Stripe API calls for the successful case
    mock_credit_model = mocker.AsyncMock()
    mock_credit_model.get_credits.return_value = 50
    mock_credit_model.top_up_credits.return_value = None

    mocker.patch(
        "backend.api.features.billing.credits.routes.get_credit_model",
        return_value=mock_credit_model,
    )

    # Test negative threshold
    response = client.post(
        "/credits/auto-top-up", json={"threshold": -1, "amount": 500}
    )
    assert response.status_code == 422  # Validation error

    # Test amount too small (but not 0)
    response = client.post(
        "/credits/auto-top-up", json={"threshold": 100, "amount": 100}
    )
    assert response.status_code == 422  # Validation error

    # Test amount = 0 (should be allowed)
    response = client.post("/credits/auto-top-up", json={"threshold": 100, "amount": 0})
    assert response.status_code == 200  # Should succeed


def test_configure_auto_top_up_at_stripes_ceiling_is_saved(
    mocker: pytest_mock.MockFixture,
    test_user_id: str,
) -> None:
    set_auto_top_up = mocker.patch(
        "backend.api.features.billing.credits.routes.set_auto_top_up"
    )
    credit_model = mocker.AsyncMock()
    credit_model.get_credits.return_value = 0
    mocker.patch(
        "backend.api.features.billing.credits.routes.get_credit_model",
        return_value=credit_model,
    )

    response = client.post(
        "/credits/auto-top-up",
        json={"threshold": MAX_TOP_UP_AMOUNT, "amount": MAX_TOP_UP_AMOUNT},
    )

    assert response.status_code == 200
    assert credit_model.top_up_credits.await_args.args[1] == MAX_TOP_UP_AMOUNT
    set_auto_top_up.assert_called_once_with(
        test_user_id,
        AutoTopUpConfig(threshold=MAX_TOP_UP_AMOUNT, amount=MAX_TOP_UP_AMOUNT),
    )


@pytest.mark.parametrize(
    "config",
    [
        {"threshold": 1000, "amount": MAX_TOP_UP_AMOUNT + 100},
        {"threshold": 2_147_483_700, "amount": 0},
        {"threshold": MAX_TOP_UP_AMOUNT + 1, "amount": 0},
    ],
)
def test_configure_auto_top_up_beyond_stripes_ceiling_is_refused(
    mocker: pytest_mock.MockFixture, config: dict[str, int]
) -> None:
    set_auto_top_up = mocker.patch(
        "backend.api.features.billing.credits.routes.set_auto_top_up"
    )
    credit_model = mocker.AsyncMock()
    mocker.patch(
        "backend.api.features.billing.credits.routes.get_credit_model",
        return_value=credit_model,
    )

    response = client.post("/credits/auto-top-up", json=config)

    assert response.status_code == 422
    assert "at most $999,999" in response.json()["detail"]
    credit_model.top_up_credits.assert_not_called()
    set_auto_top_up.assert_not_called()


def test_list_invoices_returns_mapped_payload(
    mocker: pytest_mock.MockFixture,
) -> None:
    """The /credits/invoices route should return whatever the credit model
    yields, serialised through the InvoiceListItem schema."""
    from backend.data.credit import InvoiceListItem

    invoice = InvoiceListItem(
        id="in_1",
        number="INV-001",
        created_at=datetime(2026, 4, 1, tzinfo=timezone.utc),
        total_cents=2500,
        amount_paid_cents=0,
        currency="usd",
        status="open",
        description="Subscription",
        hosted_invoice_url="https://invoice.stripe.com/i/test",
        invoice_pdf_url="https://invoice.stripe.com/i/test/pdf",
    )

    mock_credit_model = Mock()
    mock_credit_model.list_invoices = AsyncMock(return_value=[invoice])
    mocker.patch(
        "backend.api.features.billing.credits.routes.get_credit_model",
        return_value=mock_credit_model,
    )

    response = client.get("/credits/invoices?limit=24")

    assert response.status_code == 200
    payload = response.json()
    assert len(payload) == 1
    row = payload[0]
    assert row["id"] == "in_1"
    assert row["total_cents"] == 2500
    assert row["amount_paid_cents"] == 0
    assert row["status"] == "open"
    assert row["hosted_invoice_url"] == "https://invoice.stripe.com/i/test"
    mock_credit_model.list_invoices.assert_awaited_once()
    # Ensure the limit query param is forwarded.
    assert mock_credit_model.list_invoices.await_args.kwargs == {"limit": 24}


def test_list_invoices_clamps_limit(mocker: pytest_mock.MockFixture) -> None:
    """FastAPI's Query(le=100) should reject limit > 100."""
    mock_credit_model = Mock()
    mock_credit_model.list_invoices = AsyncMock(return_value=[])
    mocker.patch(
        "backend.api.features.billing.credits.routes.get_credit_model",
        return_value=mock_credit_model,
    )

    response = client.get("/credits/invoices?limit=500")

    assert response.status_code == 422  # Validation error
    mock_credit_model.list_invoices.assert_not_awaited()


def test_list_invoices_default_limit(mocker: pytest_mock.MockFixture) -> None:
    """Omitting ?limit should default to 24."""
    mock_credit_model = Mock()
    mock_credit_model.list_invoices = AsyncMock(return_value=[])
    mocker.patch(
        "backend.api.features.billing.credits.routes.get_credit_model",
        return_value=mock_credit_model,
    )

    response = client.get("/credits/invoices")

    assert response.status_code == 200
    assert response.json() == []
    assert mock_credit_model.list_invoices.await_args.kwargs == {"limit": 24}


def test_refund_top_up_forwards_the_transaction_key_and_metadata(
    mocker: pytest_mock.MockFixture,
) -> None:
    """The key identifies which top-up is being refunded; dropping it would
    refund the wrong transaction."""
    credit_model = Mock()
    credit_model.top_up_refund = AsyncMock(return_value=500)
    mocker.patch(
        "backend.api.features.billing.credits.routes.get_credit_model",
        AsyncMock(return_value=credit_model),
    )

    response = client.post("/credits/txn-1/refund", json={"reason": "duplicate"})

    assert response.status_code == 200
    args = credit_model.top_up_refund.await_args.args
    assert args[1] == "txn-1"
    assert args[2] == {"reason": "duplicate"}


def test_refund_in_a_team_organization_says_to_contact_autogpt(
    mocker: pytest_mock.MockFixture,
) -> None:
    """A team organization's credits are added by AutoGPT, so its billing
    manager hears where a refund goes instead of a server error."""
    mocker.patch(
        "backend.api.features.billing.credits.routes.get_credit_model",
        AsyncMock(return_value=OrgCreditModel("team-org")),
    )

    response = client.post("/credits/txn-1/refund", json={"reason": "duplicate"})

    assert response.status_code == 409
    assert response.json() == {"detail": TEAM_ORG_REFUND_REFUSED}


def test_fulfill_checkout_in_a_team_organization_says_there_is_none(
    mocker: pytest_mock.MockFixture,
) -> None:
    """A team organization has no checkout of its own, so finishing one there
    is refused with a reason instead of a server error."""
    mocker.patch(
        "backend.api.features.billing.credits.routes.get_credit_model",
        AsyncMock(return_value=OrgCreditModel("team-org")),
    )

    response = client.patch("/credits")

    assert response.status_code == 409
    assert response.json() == {"detail": TEAM_ORG_CHECKOUT_REFUSED}


def test_fulfill_checkout_credits_the_calling_user(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Fulfilment is keyed on the authenticated user, not on anything in the
    request — that is what stops one account fulfilling another's checkout."""
    credit_model = Mock()
    credit_model.fulfill_checkout = AsyncMock()
    mocker.patch(
        "backend.api.features.billing.credits.routes.get_credit_model",
        AsyncMock(return_value=credit_model),
    )

    response = client.patch("/credits")

    assert response.status_code == 200
    assert set(credit_model.fulfill_checkout.await_args.kwargs) == {"user_id"}


def test_get_refund_requests_is_scoped_to_the_caller(
    mocker: pytest_mock.MockFixture,
    test_user_id: str,
) -> None:
    credit_model = Mock()
    credit_model.get_refund_requests = AsyncMock(return_value=[])
    mocker.patch(
        "backend.api.features.billing.credits.routes.get_credit_model",
        AsyncMock(return_value=credit_model),
    )

    response = client.get("/credits/refunds")

    assert response.status_code == 200
    assert credit_model.get_refund_requests.await_args.args[0] == test_user_id


def test_configure_auto_top_up_maps_an_unavailable_backend_to_501(
    mocker: pytest_mock.MockFixture,
) -> None:
    """A context without auto top-up must say so, not surface as a 500."""
    credit_model = Mock()
    credit_model.get_credits = AsyncMock(return_value=0)
    credit_model.top_up_credits = AsyncMock(side_effect=NotImplementedError)
    mocker.patch(
        "backend.api.features.billing.credits.routes.get_credit_model",
        AsyncMock(return_value=credit_model),
    )

    response = client.post(
        "/credits/auto-top-up", json={"threshold": 1000, "amount": 1000}
    )

    assert response.status_code == 501


@pytest.mark.parametrize("balance,threshold", [(0, 1000), (5000, 1000)])
@pytest.mark.parametrize(
    "stripes_text, code, decline_code, shown",
    [
        (
            "Your card has insufficient funds.",
            "card_declined",
            "insufficient_funds",
            "Your card has insufficient funds. Your auto top-up settings were not"
            " saved; please update your payment method and try again.",
        ),
        (
            "An error occurred while processing your card. Try again in a little"
            " bit.",
            "processing_error",
            "processing_error",
            "Your bank couldn't process the payment right now. Your auto top-up"
            " settings were not saved; please try again later.",
        ),
        (
            "This payment requires authentication. If the customer is off session,"
            " ask them to return to your application and complete the payment.",
            "authentication_required",
            "authentication_required",
            "Your card was declined. Your bank wants to approve each charge, which"
            " automatic top-ups can't do. Your auto top-up settings were not saved;"
            " please add a different card or contact support.",
        ),
    ],
    ids=["no funds", "temporary", "3-D Secure"],
)
def test_configure_auto_top_up_with_a_declined_card_says_why(
    mocker: pytest_mock.MockFixture,
    balance: int,
    threshold: int,
    stripes_text: str,
    code: str,
    decline_code: str,
    shown: str,
) -> None:
    """A decline is the card's answer, not a server fault: 402 with the
    reason, nothing saved, whether it was a charge or the card check."""
    set_auto_top_up = mocker.patch(
        "backend.api.features.billing.credits.routes.set_auto_top_up"
    )
    credit_model = UserCredit()
    mocker.patch.object(credit_model, "get_credits", AsyncMock(return_value=balance))
    mocker.patch.object(
        credit_model, "_add_transaction", AsyncMock(return_value=(0, "tx_pending"))
    )
    enable = mocker.patch.object(credit_model, "_enable_transaction", AsyncMock())
    mocker.patch(
        "backend.api.features.billing.credits.routes.get_credit_model",
        AsyncMock(return_value=credit_model),
    )
    mocker.patch(
        "backend.data.credit.get_stripe_customer_id",
        AsyncMock(return_value="cus_123"),
    )
    card = Mock()
    card.id = "pm_1"
    mocker.patch(
        "backend.data.credit.stripe.PaymentMethod.list_async",
        AsyncMock(return_value=[card]),
    )
    declined = stripe.CardError(
        stripes_text,
        None,
        code,
        http_status=402,
        json_body={
            "error": {
                "type": "card_error",
                "code": code,
                "decline_code": decline_code,
                "message": stripes_text,
            }
        },
        headers={"request-id": "req_secret123"},
    )
    mocker.patch(
        "backend.data.credit.stripe.PaymentIntent.create_async",
        AsyncMock(side_effect=declined),
    )
    mocker.patch(
        "backend.data.credit.stripe.SetupIntent.create_async",
        AsyncMock(side_effect=declined),
    )
    lenient_client = fastapi.testclient.TestClient(app, raise_server_exceptions=False)

    response = lenient_client.post(
        "/credits/auto-top-up", json={"threshold": threshold, "amount": 1000}
    )

    assert response.status_code == 402
    assert response.json() == {"detail": shown}
    set_auto_top_up.assert_not_called()
    enable.assert_not_called()


def test_configure_auto_top_up_with_a_card_wanting_bank_approval_says_why(
    mocker: pytest_mock.MockFixture,
) -> None:
    """A card check on a 3D Secure card comes back as requires_action instead of
    raising. That is still the card's answer: 402, nothing saved."""
    set_auto_top_up = mocker.patch(
        "backend.api.features.billing.credits.routes.set_auto_top_up"
    )
    credit_model = UserCredit()
    mocker.patch.object(credit_model, "get_credits", AsyncMock(return_value=5000))
    mocker.patch.object(
        credit_model, "_add_transaction", AsyncMock(return_value=(0, "tx_pending"))
    )
    enable = mocker.patch.object(credit_model, "_enable_transaction", AsyncMock())
    mocker.patch(
        "backend.api.features.billing.credits.routes.get_credit_model",
        AsyncMock(return_value=credit_model),
    )
    mocker.patch(
        "backend.data.credit.get_stripe_customer_id",
        AsyncMock(return_value="cus_123"),
    )
    card = Mock()
    card.id = "pm_1"
    mocker.patch(
        "backend.data.credit.stripe.PaymentMethod.list_async",
        AsyncMock(return_value=[card]),
    )
    setup_intent = Mock()
    setup_intent.status = "requires_action"
    mocker.patch(
        "backend.data.credit.stripe.SetupIntent.create_async",
        AsyncMock(return_value=setup_intent),
    )
    lenient_client = fastapi.testclient.TestClient(app, raise_server_exceptions=False)

    response = lenient_client.post(
        "/credits/auto-top-up", json={"threshold": 1000, "amount": 1000}
    )

    assert response.status_code == 402
    detail = response.json()["detail"]
    assert detail.startswith("Your card was declined.")
    assert "Your bank wants to approve each charge" in detail
    set_auto_top_up.assert_not_called()
    enable.assert_not_called()


@pytest.mark.parametrize("balance", [5000, -100])
def test_turning_auto_top_up_off_checks_no_card(
    mocker: pytest_mock.MockFixture, test_user_id: str, balance: int
) -> None:
    """The billing page turns auto top-up off with {amount: 0, threshold: 0}.
    There is nothing to charge, so no card is checked, and a card that would
    decline cannot keep auto top-up on."""
    set_auto_top_up = mocker.patch(
        "backend.api.features.billing.credits.routes.set_auto_top_up"
    )
    credit_model = UserCredit()
    mocker.patch.object(credit_model, "get_credits", AsyncMock(return_value=balance))
    add_transaction = mocker.patch.object(
        credit_model, "_add_transaction", AsyncMock(return_value=(0, "tx_pending"))
    )
    mocker.patch(
        "backend.api.features.billing.credits.routes.get_credit_model",
        AsyncMock(return_value=credit_model),
    )
    mocker.patch(
        "backend.data.credit.get_stripe_customer_id",
        AsyncMock(return_value="cus_123"),
    )
    card = Mock()
    card.id = "pm_1"
    list_cards = mocker.patch(
        "backend.data.credit.stripe.PaymentMethod.list_async",
        AsyncMock(return_value=[card]),
    )
    declined = stripe.CardError(
        "Your card has expired.", None, "expired_card", http_status=402
    )
    charge = mocker.patch(
        "backend.data.credit.stripe.PaymentIntent.create_async",
        AsyncMock(side_effect=declined),
    )
    card_check = mocker.patch(
        "backend.data.credit.stripe.SetupIntent.create_async",
        AsyncMock(side_effect=declined),
    )
    lenient_client = fastapi.testclient.TestClient(app, raise_server_exceptions=False)

    response = lenient_client.post(
        "/credits/auto-top-up", json={"threshold": 0, "amount": 0}
    )

    assert response.status_code == 200
    assert response.json() == "Auto top-up settings updated"
    set_auto_top_up.assert_awaited_once_with(
        test_user_id, AutoTopUpConfig(threshold=0, amount=0)
    )
    add_transaction.assert_not_called()
    list_cards.assert_not_called()
    charge.assert_not_called()
    card_check.assert_not_called()


def test_request_top_up_rejects_a_missing_amount() -> None:
    """Moved with its route from v1_test's invalid-request section."""
    response = client.post("/credits", json={})

    assert response.status_code == 422


# Routes that answer through the ValueError -> 400 handler the real app installs
# run against their own app; the module-level client above does not carry it.
HISTORY_CONTEXT = RequestContext(
    user_id="user",
    org_id="org",
    team_id=None,
    is_org_owner=True,
    is_org_admin=False,
    is_org_billing_manager=False,
    is_team_admin=False,
    is_team_billing_manager=False,
    seat_status="ACTIVE",
)


@pytest.fixture
def handled_client():
    history_app = fastapi.FastAPI()
    history_app.include_router(router)
    add_exception_handlers(history_app)
    history_app.dependency_overrides[requires_user] = lambda: None
    history_app.dependency_overrides[get_user_id] = lambda: "user"
    history_app.dependency_overrides[get_request_context] = lambda: HISTORY_CONTEXT
    return fastapi.testclient.TestClient(history_app)


@pytest.mark.parametrize("limit", [0, -1, 1001])
def test_invalid_history_limit_returns_400(handled_client, limit):
    response = handled_client.get(
        "/credits/transactions", params={"transaction_count_limit": limit}
    )
    assert response.status_code == 400
    assert "Transaction count limit" in response.json()["detail"]
    assert response.json()["message"] == "Failed to process GET /credits/transactions"


def test_invalid_cursor_returns_400(handled_client, monkeypatch):
    model = AsyncMock(spec=UserCreditBase)
    model.get_transaction_history.side_effect = ValueError(
        "Invalid credit history cursor"
    )
    monkeypatch.setattr(
        "backend.api.features.billing.credits.routes.get_credit_model",
        AsyncMock(return_value=model),
    )
    response = handled_client.get("/credits/transactions", params={"cursor": "invalid"})
    assert response.status_code == 400
    assert response.json()["detail"] == "Invalid credit history cursor"
    assert response.json()["message"] == "Failed to process GET /credits/transactions"


def test_top_up_at_stripes_ceiling_reaches_stripe(handled_client, mocker):
    stripe_create, _ = _real_top_up_path(mocker)

    response = handled_client.post(
        "/credits", json={"credit_amount": MAX_TOP_UP_AMOUNT}
    )

    assert response.status_code == 200
    line_item = stripe_create.call_args.kwargs["line_items"][0]
    assert line_item["price_data"]["unit_amount"] == MAX_TOP_UP_AMOUNT


def test_a_closed_account_gets_no_top_up_checkout(handled_client, mocker):
    """Asked of the database first: for a few seconds after the close,
    another worker's cache can still let an old token through."""
    stripe_create, add_transaction = _real_top_up_path(mocker)
    mocker.patch(
        "backend.data.account_deletion.is_account_closed",
        AsyncMock(return_value=True),
    )

    response = handled_client.post("/credits", json={"credit_amount": 500})

    assert (response.status_code, response.json()) == (
        401,
        {"detail": "This account is closed."},
    )
    stripe_create.assert_not_called()
    add_transaction.assert_not_called()


def test_a_top_up_checkout_made_as_the_account_closed_is_expired(
    handled_client, mocker
):
    """The account closed while Stripe made the Checkout: closing's sweep may
    have run already, so the Checkout is expired here and never recorded."""
    _, add_transaction = _real_top_up_path(mocker)
    mocker.patch(
        "backend.data.account_deletion.is_account_closed",
        AsyncMock(side_effect=[False, True]),
    )
    expire = mocker.patch(
        "backend.data.subscription_checkout.stripe.checkout.Session.expire_async",
        AsyncMock(),
    )

    response = handled_client.post("/credits", json={"credit_amount": 500})

    assert response.status_code == 401
    expire.assert_awaited_once_with("cs_test_topup")
    add_transaction.assert_not_called()


@pytest.mark.parametrize("amount", [MAX_TOP_UP_AMOUNT + 100, 2_147_483_700])
def test_top_up_beyond_stripes_ceiling_is_refused_before_stripe(
    handled_client, mocker, amount
):
    stripe_create, add_transaction = _real_top_up_path(mocker)

    response = handled_client.post("/credits", json={"credit_amount": amount})

    assert response.status_code == 400
    assert "at most $999,999" in response.json()["detail"]
    stripe_create.assert_not_called()
    add_transaction.assert_not_called()


def _real_top_up_path(mocker: pytest_mock.MockFixture) -> tuple[AsyncMock, AsyncMock]:
    """Run the real UserCredit.top_up_intent with Stripe and the ledger mocked."""
    credit_model = UserCredit()
    add_transaction = mocker.patch.object(
        credit_model, "_add_transaction", new_callable=AsyncMock
    )
    mocker.patch(
        "backend.api.features.billing.credits.routes.get_credit_model",
        AsyncMock(return_value=credit_model),
    )
    mocker.patch("backend.api.features.billing.credits.routes.schedule_checkout_opened")
    mocker.patch(
        "backend.data.credit.get_stripe_customer_id",
        AsyncMock(return_value="cus_123"),
    )
    mocker.patch(
        "backend.data.credit.get_feature_flag_value", AsyncMock(return_value=None)
    )
    mocker.patch(
        "backend.data.account_deletion.is_account_closed",
        AsyncMock(return_value=False),
    )
    session = MagicMock(id="cs_test_topup", url="https://checkout.stripe.com/c/cs")
    stripe_create = mocker.patch(
        "backend.data.credit.stripe.checkout.Session.create_async",
        AsyncMock(return_value=session),
    )
    return stripe_create, add_transaction


@pytest.mark.asyncio
async def test_history_route_forwards_cursor_and_org_context(monkeypatch):
    model = AsyncMock(spec=UserCreditBase)
    model.get_transaction_history.return_value = TransactionHistory(
        transactions=[], next_transaction_time=None
    )
    get_model = AsyncMock(return_value=model)
    monkeypatch.setattr(
        "backend.api.features.billing.credits.routes.get_credit_model", get_model
    )
    view = SpendView(user_id="user", organization_id="org", kind="teams")
    result = await get_credit_history(
        user_id="user", view=view, cursor="cursor", transaction_count_limit=50
    )
    get_model.assert_awaited_once_with("user", "org")
    model.get_transaction_history.assert_awaited_once_with(
        user_id="user",
        transaction_time_ceiling=None,
        transaction_count_limit=50,
        transaction_type=None,
        cursor="cursor",
        viewer_organization_id="org",
        spend_view=view,
    )
    assert result.transactions == []
