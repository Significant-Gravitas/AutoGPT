"""A real authenticated request through the app counts once against its account,
for a session on the internal API and an API key on the external one, and
answers the same while Redis fails or hangs."""

import asyncio
import random
from datetime import UTC, date, datetime, time, timedelta
from uuid import uuid4

import httpx
import pytest
from autogpt_libs.auth import forget_account_state
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from prisma.enums import AccountDeletionSource, APIKeyPermission, OrgMemberStatus
from prisma.models import AccountDeletionRequest, APIKey, Organization, OrgMember, User
from redis.exceptions import ConnectionError as RedisConnectionError

from backend.api.rest_api import app as rest_app
from backend.data import account_deletion, api_activity
from backend.data.auth import api_key as api_key_db
from backend.data.redis_client import HOST, PORT
from backend.util.test import SpinTestServer
from backend.util.testing import is_tcp_port_reachable

pytestmark = pytest.mark.skipif(
    not is_tcp_port_reachable(HOST, PORT), reason="needs a live Redis"
)

SESSION_PATH = "/api/experiments/assignments"
# Resolves its caller through `get_optional_user_id`, and answers a signed-out one.
OPTIONAL_SESSION_PATH = "/api/feature-flags"


@pytest.fixture
def day(mocker) -> date:
    """Midday on a day no other run writes to, so a run can't straddle midnight."""
    pinned = date(2001, 1, 1) + timedelta(days=random.randrange(5000))
    noon = datetime.combine(pinned, time(12), tzinfo=UTC)

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return noon

    mocker.patch.object(api_activity, "datetime", Clock)
    return pinned


@pytest.fixture(autouse=True)
async def tally(mocker):
    """A tally of the test's own, so no other test's flusher writes its counts."""
    # Earlier files' requests leave counts in the real tally, which its flushers
    # (one per test client's loop) would write through this file's patched Redis.
    with api_activity._tally._lock:
        api_activity._tally._counts.clear()
    tally = api_activity._Tally()
    mocker.patch.object(api_activity, "_tally", tally)
    # A loaded runner can outlast the write's own 2 s bound, which drops the
    # counts; only the fails-or-hangs test is about that bound.
    mocker.patch.object(api_activity, "_FLUSH_TIMEOUT_SECONDS", 30.0)
    yield tally
    if tally._flusher is not None:
        tally._flusher.cancel()
        await asyncio.gather(tally._flusher, return_exceptions=True)


@pytest.fixture(autouse=True)
def payments_on(set_platform_payment):
    set_platform_payment(True)


@pytest.fixture
async def user_id(server: SpinTestServer, mocker):
    user_id = str(uuid4())
    await User.prisma().create(
        data={"id": user_id, "email": f"{user_id}@example.com", "name": "Counted"}
    )
    # Only the token is faked: SpinTestServer's own override of `get_user_id`
    # would skip the resolver that counts.
    mocker.patch.dict(
        rest_app.dependency_overrides,
        {get_jwt_payload: lambda: {"sub": user_id, "role": "user"}},
        clear=True,
    )
    yield user_id
    await AccountDeletionRequest.prisma().delete_many(where={"userId": user_id})
    forget_account_state(user_id)
    await APIKey.prisma().delete_many(where={"userId": user_id})
    await User.prisma().delete_many(where={"id": user_id})


@pytest.mark.asyncio(loop_scope="session")
async def test_a_session_request_counts_once_as_internal(user_id, day):
    async with _client() as client:
        response = await client.get(SESSION_PATH)
    await api_activity.flush()

    assert response.status_code == 200
    counts = await api_activity.get_request_counts(day, [user_id])
    assert counts[user_id].model_dump() == {"internal": 1, "external": 0}


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "report, payment",
    [(True, True), (True, False), (False, True)],
    ids=["on", "payment-off", "report-off"],
)
async def test_requests_are_counted_only_where_the_report_can_list_anyone(
    monkeypatch, set_platform_payment, tally, user_id, day, report, payment
):
    # With payment off no account is paywalled, so the report would list no one.
    monkeypatch.setattr(api_activity.config, "no_plan_activity_report_enabled", report)
    set_platform_payment(payment)

    async with _client() as client:
        response = await client.get(SESSION_PATH)
    await api_activity.flush()

    assert response.status_code == 200
    counts = await api_activity.get_request_counts(day, [user_id])
    assert counts[user_id].total == int(report and payment)
    assert (tally._flusher is not None) == (report and payment)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("path", ["/external-api/v1/me", "/api/v2/me"])
async def test_an_api_key_request_counts_once_as_external(user_id, day, path):
    # v2 verifies the key in its rate limiter and again in the route.
    headers = await _api_key_headers(user_id)

    async with _client() as client:
        await client.get(path, headers=headers)
    await api_activity.flush()

    counts = await api_activity.get_request_counts(day, [user_id])
    assert counts[user_id].model_dump() == {"internal": 0, "external": 1}


@pytest.fixture
async def former_members_key(user_id):
    """A key issued in an organization while its owner was a member, which
    the owner has since left."""
    org = await Organization.prisma().create(
        data={"name": "Left behind", "slug": f"left-{uuid4().hex[:12]}"}
    )
    await OrgMember.prisma().create(data={"orgId": org.id, "userId": user_id})
    headers = await _api_key_headers(user_id, organization_id=org.id)
    await OrgMember.prisma().update_many(
        where={"orgId": org.id, "userId": user_id},
        data={"status": OrgMemberStatus.REMOVED},
    )
    yield headers
    await Organization.prisma().delete_many(where={"id": org.id})


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("path", ["/external-api/v1/me", "/api/v2/me"])
async def test_a_former_members_key_is_counted_once_and_refused(
    user_id, former_members_key, day, path
):
    async with _client() as client:
        response = await client.get(path, headers=former_members_key)
    await api_activity.flush()

    assert response.status_code == 403
    counts = await api_activity.get_request_counts(day, [user_id])
    assert counts[user_id].model_dump() == {"internal": 0, "external": 1}


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "path, credential, closed_status",
    [
        (SESSION_PATH, "session", 401),
        (OPTIONAL_SESSION_PATH, "session", 200),
        ("/external-api/v1/me", "api_key", 401),
        ("/api/v2/me", "api_key", 401),
    ],
)
async def test_a_closed_accounts_requests_are_refused_and_not_counted(
    mocker, user_id, day, path, credential, closed_status
):
    if credential == "session":
        mocker.patch(
            "autogpt_libs.auth.dependencies.get_jwt_payload",
            return_value={"sub": user_id, "role": "user"},
        )
        headers = {"Authorization": "Bearer token"}
    else:
        headers = await _api_key_headers(user_id)
    closed_check = mocker.spy(account_deletion, "is_account_closed")

    async with _client() as client:
        open_status = (await client.get(path, headers=headers)).status_code
        await _close_account(user_id)
        statuses = (open_status, (await client.get(path, headers=headers)).status_code)
    await api_activity.flush()

    assert statuses == (200, closed_status)
    counts = await api_activity.get_request_counts(day, [user_id])
    assert counts[user_id].total == 1
    # Counting reads nothing of its own: one closed-account lookup per request.
    assert closed_check.call_count == 2


@pytest.mark.asyncio(loop_scope="session")
async def test_counts_reach_redis_without_an_explicit_flush(mocker, user_id, day):
    mocker.patch.object(api_activity, "_FLUSH_INTERVAL_SECONDS", 0.05)

    async with _client() as client:
        await client.get(SESSION_PATH)
    counted = await asyncio.wait_for(_counted(day, user_id), timeout=10)

    assert counted.internal == 1


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("redis", ["fails", "hangs"])
@pytest.mark.parametrize("credential", ["session", "api_key"])
async def test_requests_answer_while_redis_fails_or_hangs(
    mocker, caplog, user_id, credential, redis
):
    async def unreachable():
        raise RedisConnectionError("Redis is unreachable")

    async def unanswered():
        await asyncio.Event().wait()

    get_redis = mocker.patch.object(
        api_activity,
        "get_redis_async",
        side_effect=unreachable if redis == "fails" else unanswered,
    )
    mocker.patch.object(
        api_activity, "_failures", api_activity._FailureLog("Writing counts failed")
    )
    mocker.patch.object(api_activity, "_FLUSH_TIMEOUT_SECONDS", 2.0)
    # Only this test's own flushes may reach Redis, however slow the runner.
    mocker.patch.object(api_activity, "_FLUSH_INTERVAL_SECONDS", 3600.0)
    path, headers = (
        (SESSION_PATH, {})
        if credential == "session"
        else ("/external-api/v1/me", await _api_key_headers(user_id))
    )

    async with _client() as client:
        statuses = []
        for flushed in range(2):
            statuses.append((await client.get(path, headers=headers)).status_code)
            # The request itself never touched Redis.
            assert get_redis.await_count == flushed
            # Ten times the write's own timeout, so a lost timeout fails, not hangs.
            await asyncio.wait_for(api_activity.flush(), timeout=20)

    assert statuses == [200, 200]
    assert get_redis.await_count == 2
    warnings = [r for r in caplog.records if r.name == api_activity.logger.name]
    assert len(warnings) == 1
    assert api_activity._failures.held_back == 1


async def _api_key_headers(
    user_id: str, organization_id: str | None = None
) -> dict[str, str]:
    _, key = await api_key_db.create_api_key(
        "counted",
        user_id,
        [APIKeyPermission.IDENTITY],
        organization_id=organization_id,
    )
    return {"X-API-Key": key}


async def _close_account(user_id: str) -> None:
    await AccountDeletionRequest.prisma().create(
        data={
            "userId": user_id,
            "eraseAfter": datetime.now(UTC) + account_deletion.GRACE_PERIOD,
            "source": AccountDeletionSource.SETTINGS,
        }
    )
    # This process cached the account as open; the next request reads the row.
    forget_account_state(user_id)


async def _counted(day: date, user_id: str) -> api_activity.APIRequestCounts:
    while not (counts := await api_activity.get_request_counts(day, [user_id]))[
        user_id
    ].total:
        await asyncio.sleep(0.05)
    return counts[user_id]


def _client() -> httpx.AsyncClient:
    # On the test's own loop: the session's Prisma client is bound to it.
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=rest_app), base_url="http://test"
    )
