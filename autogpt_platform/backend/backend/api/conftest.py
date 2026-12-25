"""Common test fixtures for server tests.

Database-backed setup fixtures are defined in the parent conftest.py.
"""

import asyncio
import pickle
import uuid
from datetime import datetime, timedelta, timezone
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
from prisma.enums import SubscriptionTier
from pytest_snapshot.plugin import Snapshot

from backend.api.features import oauth_client_metadata, oauth_registration
from backend.api.utils import rate_limit
from backend.copilot.rate_limit import SubscriptionTier as PlanTier
from backend.data import entitlement, org_plan
from backend.data.org_plan import OrgPlan, OrgPlanSnapshot
from backend.data.pro_activation import UsageActivationState
from backend.data.user import is_user_account_closed as _REAL_IS_USER_ACCOUNT_CLOSED
from backend.data.user import is_user_banned as _REAL_IS_USER_BANNED
from backend.data.user import is_user_refused as _REAL_IS_USER_REFUSED
from backend.executor import direct_block_execution, direct_block_run_parent
from backend.util import posthog_client

# The one check every paywall asks (``backend.data.entitlement``), and the
# modules that call it by name.
_PAYWALL_CHECK_SITES = (
    "backend.data.entitlement.paywall_reason",
    "backend.api.external.v2.mcp_calls.paywall_reason",
)

_REAL_PAYWALL_REASON = entitlement.paywall_reason
# Whether a team organization's plan has ended, which work that needs no plan
# of its own (a chat on the person's own connection, a queued turn) asks
# instead, and the modules that call it by name.
_ORG_PLAN_ENDED_SITES = (
    "backend.data.entitlement.org_plan_has_ended",
    "backend.copilot.turn_queue.org_plan_has_ended",
)
_REAL_ORG_PLAN_HAS_ENDED = entitlement.org_plan_has_ended
_REAL_ORG_PLAN_DB = entitlement.org_plan_db
_BAN_CHECK_SITES = (
    "backend.data.user.is_user_banned",
    "backend.api.external.middleware.is_user_banned",
    "backend.api.ws_api.is_user_banned",
    "backend.data.auth.oauth.is_user_banned",
    "backend.api.features.account_deletion.restore.is_user_banned",
)
# Background work is refused for a banned or a closed account.
_REFUSAL_CHECK_SITES = (
    "backend.api.features.integrations.router.is_user_refused",
    "backend.executor.utils.is_user_refused",
)
# A WebSocket's per-message check reads the ban, then the closure.
_CLOSURE_CHECK_SITES = ("backend.api.ws_api.is_user_account_closed",)


@pytest.fixture
def test_user_id() -> str:
    return "3e53486c-cf57-477e-ba2a-cb02dc828e1a"


@pytest.fixture
def admin_user_id() -> str:
    return "4e53486c-cf57-477e-ba2a-cb02dc828e1b"


@pytest.fixture
def target_user_id() -> str:
    return "5e53486c-cf57-477e-ba2a-cb02dc828e1c"


@pytest.fixture
def blocks_run_in_process(monkeypatch):
    """Direct block runs run on the test's own loop, so a route test can see what
    its stub block was called with; what they are given and return still crosses
    the boundary a run's process does. Runs in their own process are tested in
    ``executor/direct_block_execution_test.py``."""
    monkeypatch.setattr(direct_block_execution, "_run_parent", _RunsInProcess())


class _RunsInProcess:
    def running(self) -> bool:
        return True

    async def run(self, block, input_data, execute_kwargs, timeout):
        input_data, execute_kwargs = pickle.loads(
            pickle.dumps((input_data, execute_kwargs))
        )
        async with asyncio.timeout(timeout):
            outputs = await direct_block_run_parent._collect(
                block.execute(input_data, **execute_kwargs)
            )
        return direct_block_run_parent.encode_outputs(outputs)


@pytest.fixture
def fresh_registration_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """OAuth client registrations count per address for an hour, and a verified
    client's per client too; limits of the test's own keep reruns from
    reaching the cap."""
    _fresh_limiters(
        monkeypatch,
        oauth_registration,
        "_per_ip_limiter",
        "_overall_limiter",
        "_verified_ip_limiter",
        "_verified_client_limiter",
    )


@pytest.fixture
def fresh_metadata_document_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    """New metadata-document clients count per user for an hour, likewise."""
    _fresh_limiters(
        monkeypatch, oauth_client_metadata, "_per_user_limiter", "_overall_limiter"
    )


def _fresh_limiters(
    monkeypatch: pytest.MonkeyPatch, module: ModuleType, *names: str
) -> None:
    run = uuid.uuid4().hex
    # These limiters refuse a request they could not count, and a stalled CI
    # runner has held one count ~2 s against the 0.25 s timeout: allow 10x that.
    monkeypatch.setattr(rate_limit, "REDIS_TIMEOUT_SECONDS", 20)
    for name in names:
        limiter: rate_limit.RateLimiter = getattr(module, name)
        fresh = rate_limit.RateLimiter(
            f"{limiter.name}:test:{run}",
            max_requests=limiter.max_requests,
            window_seconds=limiter.window_seconds,
        )
        monkeypatch.setattr(module, name, fresh)


@pytest.fixture
def posthog_capture(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """A stub PostHog client's ``capture``, which records every event sent.
    Read it with ``backend.util.posthog_test_helpers``."""
    posthog = Mock()
    monkeypatch.setattr(posthog_client, "get_posthog_client", lambda: posthog)
    return posthog.capture


@pytest.fixture
def configured_snapshot(snapshot: Snapshot) -> Snapshot:
    """Pre-configured snapshot fixture with standard settings."""
    snapshot.snapshot_dir = "snapshots"
    return snapshot


@pytest.fixture
def mock_jwt_user(test_user_id):
    """Provide mock JWT payload for regular user testing."""
    import fastapi
    from autogpt_libs.auth.models import RequestContext

    def override_get_jwt_payload(request: fastapi.Request) -> dict[str, str]:
        return {"sub": test_user_id, "role": "user", "email": "test@example.com"}

    def override_get_request_context() -> RequestContext:
        return RequestContext(
            user_id=test_user_id,
            org_id="test-org",
            team_id="test-team",
            is_org_owner=True,
            is_org_admin=True,
            is_org_billing_manager=False,
            is_team_admin=True,
            is_team_billing_manager=False,
            seat_status="ACTIVE",
        )

    return {
        "get_jwt_payload": override_get_jwt_payload,
        "get_request_context": override_get_request_context,
        "user_id": test_user_id,
    }


@pytest.fixture
def mock_jwt_admin(admin_user_id):
    """Provide mock JWT payload for admin user testing."""
    import fastapi
    from autogpt_libs.auth.models import RequestContext

    def override_get_jwt_payload(request: fastapi.Request) -> dict[str, str]:
        return {
            "sub": admin_user_id,
            "role": "admin",
            "email": "test-admin@example.com",
        }

    def override_get_request_context() -> RequestContext:
        return RequestContext(
            user_id=admin_user_id,
            org_id="test-org",
            team_id="test-team",
            is_org_owner=True,
            is_org_admin=True,
            is_org_billing_manager=True,
            is_team_admin=True,
            is_team_billing_manager=True,
            seat_status="ACTIVE",
        )

    return {
        "get_jwt_payload": override_get_jwt_payload,
        "get_request_context": override_get_request_context,
        "user_id": admin_user_id,
    }


@pytest.fixture(autouse=True)
def _bypass_paywall(mocker):
    """Make every API test treat the user as entitled by default.

    Tests have no real rows backing the JWT or its organization, so without
    this bypass every paywalled route would 503 on the lookup failure inside
    ``enforce_payment_paywall``. Tests of the check itself live beside
    ``backend/data/entitlement.py``; ``paywalled_user`` runs it for real.
    Whoever an ended plan refuses is a member who can't renew it, of an
    organization whose owner isn't named (``_NobodyRenews``).
    """
    paywall_off = mocker.AsyncMock(return_value=None)
    for site in _PAYWALL_CHECK_SITES:
        mocker.patch(site, new=paywall_off)
    for site in _ORG_PLAN_ENDED_SITES:
        mocker.patch(site, new=mocker.AsyncMock(return_value=False))
    mocker.patch.object(entitlement, "org_plan_db", return_value=_NobodyRenews())


class _NobodyRenews:
    """``org_plan_db()`` in API tests: the real accessor, except the two reads
    that word an ended plan's refusal, which would otherwise wait on a
    database most of these tests don't run. Nobody can renew the plan, and no
    owner is named."""

    def __getattr__(self, name: str):
        return getattr(_REAL_ORG_PLAN_DB(), name)

    async def query_renewal_role(self, org_id: str, user_id: str) -> str:
        return "member"

    async def query_owner_display_name(self, org_id: str) -> str | None:
        return None


@pytest.fixture
def real_entitlement(mocker):
    """Undoes ``_bypass_paywall``: the entitlement check reads the database."""
    for site in _PAYWALL_CHECK_SITES:
        mocker.patch(site, new=_REAL_PAYWALL_REASON)
    for site in _ORG_PLAN_ENDED_SITES:
        mocker.patch(site, new=_REAL_ORG_PLAN_HAS_ENDED)
    mocker.patch.object(entitlement, "org_plan_db", new=_REAL_ORG_PLAN_DB)


@pytest.fixture
def ended_org_plan(mocker, set_platform_payment) -> str:
    """The id of a team organization whose plan has ended, judged by the real
    plan-ended check (``org_plan_has_ended``) with payments on. Every other
    organization reads as a personal one."""
    org_id = "org-whose-plan-ended"
    ended_at = datetime.now(timezone.utc) - timedelta(days=1)
    ended = OrgPlan(
        tier=PlanTier.BUSINESS,
        seats=3,
        status="active",
        ends_at=ended_at,
        note=None,
        updated_at=ended_at,
    )

    async def snapshot(requested: str) -> OrgPlanSnapshot:
        if requested != org_id:
            return OrgPlanSnapshot(org_id=requested, exists=True, is_personal=True)
        return OrgPlanSnapshot(org_id=org_id, exists=True, is_live=True, plan=ended)

    for site in _ORG_PLAN_ENDED_SITES:
        mocker.patch(site, new=_REAL_ORG_PLAN_HAS_ENDED)
    mocker.patch.object(entitlement, "get_org_plan_snapshot", new=snapshot)
    mocker.patch.object(org_plan.settings.config, "org_plan_grace_days", 0)
    set_platform_payment(True)
    return org_id


@pytest.fixture
def paywalled_user(mocker, set_platform_payment, test_user_id):
    """Make the signed-in test user one without a plan, judged by the real check.

    Undoes ``_bypass_paywall``, stubs the stored tier and the organization (the
    user's personal one) and turns payment on, so a 402 comes from the same
    entitlement check production runs.
    """

    async def no_plan(user_id: str) -> UsageActivationState:
        return UsageActivationState(
            user_id=user_id, tier=SubscriptionTier.NO_TIER, ready=True
        )

    async def personal_org(org_id: str) -> OrgPlanSnapshot:
        return OrgPlanSnapshot(org_id=org_id, exists=True, is_personal=True)

    for site in _PAYWALL_CHECK_SITES:
        mocker.patch(site, new=_REAL_PAYWALL_REASON)
    for site in _ORG_PLAN_ENDED_SITES:
        mocker.patch(site, new=_REAL_ORG_PLAN_HAS_ENDED)
    mocker.patch.object(entitlement, "get_org_plan_snapshot", new=personal_org)
    mocker.patch(
        "backend.copilot.usage_activation.pro_activation_db",
        return_value=SimpleNamespace(get_usage_activation_state=no_plan),
    )
    set_platform_payment(True)
    return test_user_id


@pytest.fixture(autouse=True)
def _no_bans(mocker):
    """No account is banned unless a test asks for ``real_ban_lookup``. Once a
    session test has connected Prisma, the real lookup would query it from
    TestClient's own event loop."""
    ban_off = mocker.AsyncMock(return_value=False)
    for site in _BAN_CHECK_SITES + _REFUSAL_CHECK_SITES + _CLOSURE_CHECK_SITES:
        mocker.patch(site, new=ban_off)


@pytest.fixture(autouse=True)
def onboarding_interview_flag(mocker):
    """The onboarding interview's flag reads on in every API test, as no flag
    service runs here; the tests of the flag set it off themselves."""
    return mocker.patch(
        "backend.api.features.onboarding_dump.interview.evaluate_feature_flag",
        new=mocker.AsyncMock(return_value=(True, True)),
    )


@pytest.fixture(autouse=True)
def onboarding_interview_arm(mocker):
    """Nobody is enrolled in the onboarding interview experiment in an API
    test, so the flag alone decides, as with no experiment configured; the
    tests of the arm serve one themselves."""
    return mocker.patch(
        "backend.api.features.onboarding_dump.interview.assign_experiment",
        new=mocker.AsyncMock(return_value=None),
    )


@pytest.fixture(autouse=True)
def interview_takes(mocker):
    """The onboarding interview's takes are recorded on fakes in every API
    test, so no test writes their rows; the tests of the takes read what was
    written from here."""
    from types import SimpleNamespace

    from backend.data import onboarding_interview_takes as real

    fake = SimpleNamespace(
        open_take=mocker.AsyncMock(),
        set_take_counts=mocker.AsyncMock(),
        end_take=mocker.AsyncMock(),
        confirm_take_profile=mocker.AsyncMock(),
        take_end_reason=real.take_end_reason,
    )
    mocker.patch("backend.api.features.onboarding_dump.interview.takes", new=fake)
    # Counting reads the interview back, which these tests' sessions are not.
    fake.count_typed_take = mocker.patch(
        "backend.api.features.onboarding_dump.interview._count_typed_take",
        new=mocker.AsyncMock(),
    )
    mocker.patch(
        "backend.api.features.onboarding_dump.routes.confirm_take_profile",
        new=fake.confirm_take_profile,
    )
    return fake


@pytest.fixture
def real_ban_lookup(mocker):
    """Undoes ``_no_bans``."""
    for site in _BAN_CHECK_SITES:
        mocker.patch(site, new=_REAL_IS_USER_BANNED)
    for site in _REFUSAL_CHECK_SITES:
        mocker.patch(site, new=_REAL_IS_USER_REFUSED)
    for site in _CLOSURE_CHECK_SITES:
        mocker.patch(site, new=_REAL_IS_USER_ACCOUNT_CLOSED)


@pytest.fixture
def auth_row(mocker, real_ban_lookup):
    """Give a fresh user id an auth row in one ban state, read by the real
    ``is_user_banned``: ``auth_row("banned" | "until_tomorrow" | "lapsed" |
    "unbanned") -> user_id``."""
    import uuid
    from datetime import datetime, timedelta, timezone

    from prisma.models import AuthUser

    from backend.data import db
    from backend.data import user as user_module

    now = datetime.now(timezone.utc)
    states = {
        "banned": (True, None),
        "until_tomorrow": (True, now + timedelta(days=1)),
        "lapsed": (True, now - timedelta(minutes=1)),
        "unbanned": (None, None),
    }
    rows: dict[str, AuthUser] = {}

    async def find_unique(where):
        return rows.get(where["id"])

    # Connected, so the lookup reads the row here rather than over the RPC.
    mocker.patch.object(db, "is_connected", return_value=True)
    mocker.patch.object(user_module, "AuthUser").prisma.return_value.find_unique = (
        find_unique
    )

    def make(state: str) -> str:
        user_id = str(uuid.uuid4())
        banned, ban_expires = states[state]
        rows[user_id] = AuthUser(
            id=user_id,
            name="Test",
            email=f"{user_id}@example.com",
            emailVerified=True,
            banned=banned,
            banExpires=ban_expires,
            createdAt=now,
            updatedAt=now,
        )
        return user_id

    yield make
    for user_id in rows:
        _REAL_IS_USER_BANNED.cache_delete(user_id)
