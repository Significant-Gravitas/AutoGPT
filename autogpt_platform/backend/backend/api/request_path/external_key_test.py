"""An API key's live check follows the rule the web app's requests follow
(`backend.data.lease_policy.scope_needs_locks`), end to end through the
External API's v1 on the real app.

A key acting in its owner's own personal scope is read once, with no row
lock and no transaction, under ``off`` and ``team_orgs``: no change can end
the owner's access there, so nothing waits on its requests, and a revocation
is refused from its next request on. Any other key takes ``FOR SHARE`` on its
row in the request's transaction, which a revocation waits for, and so does a
personal key under ``all``.
"""

import inspect
from collections.abc import Callable
from contextlib import AbstractContextManager

import httpx
import pytest
from prisma.enums import APIKeyPermission

from backend.api.external import middleware
from backend.api.request_path.conftest import Account, Accounts
from backend.data.auth import api_key
from backend.data.db import prisma
from backend.data.round_trip_count import RoundTrips
from backend.util.cache import cached
from backend.util.settings import LiveLeaseMode

pytestmark = pytest.mark.asyncio(loop_scope="session")

CountRoundTrips = Callable[[], AbstractContextManager[RoundTrips]]
ME = "/external-api/v1/me"
KEY_ROW_LOCK = 'queryRaw SELECT "id" FROM "APIKey" WHERE "id" = $1 FOR SHARE'
# GET /v1/me with a personal key, once the first request filled the caches:
# the key's candidates by head, the personal org and the default team it acts
# in, and the key's live row. With the row lock, the transaction's start and
# commit and the lock statement come on top. The owner's membership is
# answered from the cache (`membership_answers_kept`).
PERSONAL_KEY_ROUND_TRIPS = 4


@pytest.fixture(autouse=True)
def membership_answers_kept(monkeypatch: pytest.MonkeyPatch) -> None:
    """The counted request finds the warm-up request's membership answer in
    the cache however long the runner pauses between the two. The cache keeps
    an answer for 10 s (`middleware.MEMBERSHIP_CACHE_SECONDS`); here the same
    check keeps it for an hour."""
    monkeypatch.setattr(
        middleware,
        "holds_membership",
        cached(maxsize=1000, ttl_seconds=3600)(
            inspect.unwrap(middleware.holds_membership)
        ),
    )


async def _key(
    me: Account, org_id: str | None = None, team_id: str | None = None
) -> tuple[str, str]:
    """A key of *me*'s with every permission, made in *org_id* and *team_id*
    (by default in no organization, as keys made before organizations
    were); its id and plaintext."""
    key, plaintext = await api_key.create_api_key(
        name="request path",
        user_id=me.user_id,
        permissions=list(APIKeyPermission),
        organization_id=org_id,
        team_id_restriction=team_id,
    )
    return key.id, plaintext


async def _identity(
    api: httpx.AsyncClient, round_trips: CountRoundTrips, plaintext: str
) -> RoundTrips:
    """GET /v1/me with the key, after a first request fills the caches."""
    warm = await api.get(ME, headers={"X-API-Key": plaintext})
    assert warm.status_code == 200, warm.text
    with round_trips() as counted:
        response = await api.get(ME, headers={"X-API-Key": plaintext})
    assert response.status_code == 200, response.text
    return counted


@pytest.mark.parametrize("issued_in", ["no organization", "the personal org"])
async def test_a_personal_key_is_read_once_with_no_row_lock(
    api: httpx.AsyncClient,
    accounts: Accounts,
    round_trips: CountRoundTrips,
    issued_in: str,
):
    me = await accounts.personal()
    _, plaintext = await _key(me, None if issued_in == "no organization" else me.org_id)

    counted = await _identity(api, round_trips, plaintext)

    made = str(counted)
    assert counted.calls.count(KEY_ROW_LOCK) == 0, made
    assert counted.transactions == 0, made
    assert counted.total == PERSONAL_KEY_ROUND_TRIPS, made


async def test_a_personal_key_revoked_mid_request_is_refused_by_its_live_check(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
):
    """The key is revoked after its request was verified and bound, before the
    route's live check: the check's one read sees it, so the request is
    refused, as the next one is."""
    me = await accounts.personal()
    key_id, plaintext = await _key(me)

    async def revoke_while_checking_membership(*_args) -> bool:
        await api_key.revoke_api_key(key_id, me.user_id)
        return True

    with monkeypatch.context() as patched:
        patched.setattr(
            middleware, "holds_membership", revoke_while_checking_membership
        )
        response = await api.get(ME, headers={"X-API-Key": plaintext})
    following = await api.get(ME, headers={"X-API-Key": plaintext})

    assert response.status_code == 401, response.text
    assert "no longer active" in response.text
    assert following.status_code == 401, following.text


async def test_a_personal_key_is_still_stamped_as_used(
    api: httpx.AsyncClient, accounts: Accounts
):
    me = await accounts.personal()
    key_id, plaintext = await _key(me)

    response = await api.get(ME, headers={"X-API-Key": plaintext})

    assert response.status_code == 200, response.text
    stored = await prisma.apikey.find_unique(where={"id": key_id})
    assert stored is not None and stored.lastUsedAt is not None


async def test_a_team_org_key_still_locks_its_row(
    api: httpx.AsyncClient,
    accounts: Accounts,
    round_trips: CountRoundTrips,
):
    me = await accounts.personal()
    org_id, team_id = await accounts.team_org(me)
    _, plaintext = await _key(me, org_id, team_id)

    counted = await _identity(api, round_trips, plaintext)

    made = str(counted)
    assert counted.calls.count(KEY_ROW_LOCK) == 1, made
    assert counted.transactions == 1, made


async def test_under_all_a_personal_key_locks_its_row(
    api: httpx.AsyncClient,
    accounts: Accounts,
    round_trips: CountRoundTrips,
    set_live_leases,
):
    set_live_leases(LiveLeaseMode.ALL)
    me = await accounts.personal()
    _, plaintext = await _key(me)

    counted = await _identity(api, round_trips, plaintext)

    made = str(counted)
    assert counted.calls.count(KEY_ROW_LOCK) == 1, made
    assert counted.transactions == 1, made
