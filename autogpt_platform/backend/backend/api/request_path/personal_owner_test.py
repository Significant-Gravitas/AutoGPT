"""A personal org's owner takes no live-tenancy locks, and is still checked on
every request (`backend.data.lease_policy.request_needs_locks`).

No membership change can end the owner's access to their own personal org, so
their requests make nothing wait and wait for nothing. Their membership is
still read on every request: the request context's read is the check, and the
barriers answer from what it verified (`backend.data.request_scopes`).
Everyone else takes the locks: anyone in a personal org who isn't its owner,
every team-org member in every ``LIVE_LEASES`` mode, and a personal org's
owner under ``all``. So does the owner of a personal org converted to a team
org, from their next request on.
"""

from collections.abc import Callable
from contextlib import AbstractContextManager
from datetime import datetime, timezone

import httpx
import pytest
from prisma.enums import OrgMemberStatus

from backend.api.request_path.conftest import Account, Accounts
from backend.data.db import prisma
from backend.data.round_trip_count import RoundTrips
from backend.util.settings import LiveLeaseMode

pytestmark = pytest.mark.asyncio(loop_scope="session")

CountRoundTrips = Callable[[], AbstractContextManager[RoundTrips]]
LIBRARY = "/api/library/agents"


async def _read(
    api: httpx.AsyncClient,
    round_trips: CountRoundTrips,
    headers: dict[str, str],
) -> RoundTrips:
    """Read the library, after a first read fills the per-process caches."""
    warm = await api.get(LIBRARY, headers=headers)
    assert warm.status_code == 200, warm.text
    with round_trips() as counted:
        response = await api.get(LIBRARY, headers=headers)
    assert response.status_code == 200, response.text
    return counted


@pytest.mark.parametrize("path", [LIBRARY, "/api/credits"])
async def test_a_personal_owner_takes_no_locks(
    api: httpx.AsyncClient,
    accounts: Accounts,
    round_trips: CountRoundTrips,
    path: str,
):
    """A resource read in the org's default team, and an org-level one."""
    me = await accounts.personal()
    warm = await api.get(path, headers=me.headers())
    assert warm.status_code == 200, warm.text

    with round_trips() as counted:
        response = await api.get(path, headers=me.headers())

    assert response.status_code == 200, response.text
    assert counted.lock_statements_on("tenancy") == 0, str(counted)
    assert counted.transactions == 0, str(counted)


async def _suspended(accounts: Accounts, me: Account) -> dict[str, str]:
    await prisma.orgmember.update(
        where={"orgId_userId": {"orgId": me.org_id, "userId": me.user_id}},
        data={"status": OrgMemberStatus.SUSPENDED},
    )
    return {}


async def _org_deleted(accounts: Accounts, me: Account) -> dict[str, str]:
    await prisma.organization.update(
        where={"id": me.org_id}, data={"deletedAt": datetime.now(timezone.utc)}
    )
    return {}


async def _someone_elses_personal_org(
    accounts: Accounts, me: Account
) -> dict[str, str]:
    other = await accounts.personal()
    return {"org_id": other.org_id, "team_id": other.team_id}


async def _a_team_that_isnt_the_default(
    accounts: Accounts, me: Account
) -> dict[str, str]:
    return {"team_id": await accounts.team(me.org_id, me)}


@pytest.mark.parametrize(
    "refusal",
    [
        _suspended,
        _org_deleted,
        _someone_elses_personal_org,
        _a_team_that_isnt_the_default,
    ],
    ids=[
        "a suspended membership",
        "a deleted org",
        "someone else's personal org",
        "a team that isn't the default",
    ],
)
async def test_a_personal_owner_is_still_checked_on_every_request(
    api: httpx.AsyncClient, accounts: Accounts, refusal
):
    """Each is refused although the account's earlier request was served:
    nothing verified is carried from one request to the next."""
    me = await accounts.personal()
    served = await api.get(LIBRARY, headers=me.headers())
    assert served.status_code == 200, served.text

    scope = await refusal(accounts, me)
    response = await api.get(LIBRARY, headers=me.headers(**scope))

    assert response.status_code == 403, response.text


async def test_under_all_a_personal_owner_takes_the_locks(
    api: httpx.AsyncClient,
    accounts: Accounts,
    round_trips: CountRoundTrips,
    set_live_leases,
):
    set_live_leases(LiveLeaseMode.ALL)
    me = await accounts.personal()

    counted = await _read(api, round_trips, me.headers())

    assert counted.lock_statements_on("tenancy") > 0, str(counted)
    assert counted.transactions == 1, str(counted)


async def test_after_a_conversion_the_owners_next_request_takes_the_locks(
    api: httpx.AsyncClient,
    accounts: Accounts,
    round_trips: CountRoundTrips,
    monkeypatch: pytest.MonkeyPatch,
):
    """Organizations on, so the request may act in the org once it is a team
    org."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    me = await accounts.personal()
    before = await _read(api, round_trips, me.headers())
    assert before.lock_statements_on("tenancy") == 0, str(before)

    await accounts.convert(me)
    after = await _read(api, round_trips, me.headers())

    assert after.lock_statements_on("tenancy") > 0, str(after)


async def test_a_member_of_a_personal_org_who_isnt_its_owner_takes_the_locks(
    api: httpx.AsyncClient,
    accounts: Accounts,
    round_trips: CountRoundTrips,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    owner, me = await accounts.personal(), await accounts.personal()
    await accounts.join(me, owner.org_id, owner.team_id)

    counted = await _read(
        api, round_trips, me.headers(org_id=owner.org_id, team_id=owner.team_id)
    )

    assert counted.lock_statements_on("tenancy") > 0, str(counted)


@pytest.mark.parametrize("mode", [LiveLeaseMode.OFF, LiveLeaseMode.TEAM_ORGS])
async def test_a_team_org_member_takes_the_locks_in_every_mode(
    api: httpx.AsyncClient,
    accounts: Accounts,
    round_trips: CountRoundTrips,
    monkeypatch: pytest.MonkeyPatch,
    set_live_leases,
    mode: LiveLeaseMode,
):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    set_live_leases(mode)
    owner, me = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(me, org_id, team_id)

    counted = await _read(api, round_trips, me.headers(org_id=org_id, team_id=team_id))

    assert counted.lock_statements_on("tenancy") > 0, str(counted)
