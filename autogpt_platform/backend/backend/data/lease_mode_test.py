"""The live-lease switch: which leases each position holds, and the ids of
those it lets go unheld (`backend.data.lease_mode`, `backend.data.lease_policy`)."""

import asyncio
import logging
from collections.abc import Callable
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from backend.data import lease_holder, lease_mode, lease_policy
from backend.data.lease_holder import (
    LeaseHolder,
    holder_of,
    lease_holder_address,
    named_lease,
    refuse_unroutable_leases,
    require_held_here,
)
from backend.data.lease_mode import (
    is_unheld,
    log_live_lease_mode,
    new_unheld_lease_id,
    unheld_lease_id,
)
from backend.data.lease_policy import (
    PERSONAL_ORG,
    TEAM_ORG,
    converting_to_team_org,
    holds_lease,
    holds_platform_link_lease,
    is_team_org,
)
from backend.util.cache_redis import get_async_redis
from backend.util.settings import Config, LiveLeaseMode

OFF, TEAM_ORGS, ALL = LiveLeaseMode.OFF, LiveLeaseMode.TEAM_ORGS, LiveLeaseMode.ALL
TEAM, PERSONAL = "team-org", "personal-org"
ELSEWHERE = LeaseHolder(instance="another-instance", address="10.0.0.6:8005")


@pytest.mark.parametrize(
    ("value", "mode"),
    [("off", OFF), ("team_orgs", TEAM_ORGS), ("all", ALL), (" Team-Orgs ", TEAM_ORGS)],
)
def test_the_setting_reads_each_position(monkeypatch, value: str, mode) -> None:
    monkeypatch.setenv("LIVE_LEASES", value)

    assert Config(_env_file=None).live_leases is mode


def test_leases_are_off_unless_set(monkeypatch) -> None:
    monkeypatch.delenv("LIVE_LEASES", raising=False)

    assert Config(_env_file=None).live_leases is OFF


def test_a_value_it_doesnt_know_holds_no_lease(monkeypatch, caplog) -> None:
    """A typo can't stop a service from booting, nor have every lease refused
    where no pod address is set."""
    monkeypatch.setenv("LIVE_LEASES", "sometimes")

    with caplog.at_level(logging.WARNING):
        assert Config(_env_file=None).live_leases is OFF
    (record,) = [r for r in caplog.records if "Unknown LIVE_LEASES" in r.getMessage()]
    # An error, not a warning: whoever set it meant leases to be held.
    assert record.levelno == logging.ERROR
    assert "Unknown LIVE_LEASES 'sometimes'" in record.getMessage()


@pytest.mark.parametrize(
    ("value", "said"),
    [
        ("team_orgs", "[DatabaseManager] Live leases: team_orgs (LIVE_LEASES)"),
        ("off", "[DatabaseManager] Live leases: off (LIVE_LEASES)"),
        (None, "[DatabaseManager] Live leases: off; LIVE_LEASES is not set"),
    ],
)
def test_a_service_says_which_leases_it_holds_and_whether_it_was_told(
    monkeypatch, caplog, value: str | None, said: str
) -> None:
    """A rollout reads it off each service's start: one the setting missed
    says so, rather than looking like one set to off."""
    if value is None:
        monkeypatch.delenv("LIVE_LEASES", raising=False)
    else:
        monkeypatch.setenv("LIVE_LEASES", value)
    monkeypatch.setattr(lease_mode.settings, "config", Config(_env_file=None))

    with caplog.at_level(logging.INFO, logger=lease_mode.__name__):
        log_live_lease_mode("DatabaseManager")

    assert said in caplog.messages


def test_an_unheld_lease_names_no_holder_so_any_replica_answers_it() -> None:
    named = named_lease(ELSEWHERE)
    unheld = unheld_lease_id(named)

    assert is_unheld(unheld) and not is_unheld(named)
    assert holder_of(unheld) is None
    assert lease_holder_address({"lease_id": unheld}) is None
    require_held_here(unheld)
    # A retried acquire under the same name gets the same answer.
    assert unheld_lease_id(named) == unheld
    assert unheld_lease_id(unheld) == unheld
    assert is_unheld(unheld_lease_id(None))
    assert new_unheld_lease_id() != new_unheld_lease_id()


@pytest.fixture
def org_kinds(monkeypatch) -> AsyncMock:
    is_team_org = AsyncMock(side_effect=lambda organization_id: organization_id == TEAM)
    monkeypatch.setattr(lease_policy, "is_team_org", is_team_org)
    return is_team_org


@pytest.mark.parametrize(
    ("mode", "organization_ids", "held"),
    [
        (OFF, [TEAM], False),
        (OFF, None, False),
        (ALL, [PERSONAL], True),
        (ALL, [None], True),
        (TEAM_ORGS, [TEAM], True),
        (TEAM_ORGS, [PERSONAL, TEAM], True),
        (TEAM_ORGS, [PERSONAL], False),
        (TEAM_ORGS, [None], False),
        (TEAM_ORGS, [], False),
        # A caller that names no orgs gets its lease held.
        (TEAM_ORGS, None, True),
    ],
)
async def test_which_leases_each_position_holds(
    set_live_leases, org_kinds, mode, organization_ids, held: bool
) -> None:
    set_live_leases(mode)

    assert await holds_lease(named_lease(None), organization_ids) is held


@pytest.mark.parametrize("mode", list(LiveLeaseMode))
async def test_no_position_holds_a_lease_its_taker_named_unheld(
    set_live_leases, org_kinds, mode
) -> None:
    """A service set to off names its leases unheld; a database manager set
    otherwise, as during a rollout, grants them unheld all the same."""
    set_live_leases(mode)

    assert not await holds_lease(new_unheld_lease_id(), [TEAM])
    assert not await holds_lease(new_unheld_lease_id(), None)
    assert not holds_platform_link_lease(new_unheld_lease_id())


@pytest.mark.parametrize(
    ("mode", "held"), [(OFF, False), (TEAM_ORGS, False), (ALL, True)]
)
def test_only_all_holds_a_platform_link_lease(
    set_live_leases, mode, held: bool
) -> None:
    """A platform link is a person's, and its bot chats run in their
    personal org."""
    set_live_leases(mode)

    assert holds_platform_link_lease(named_lease(None)) is held
    assert holds_platform_link_lease(None) is held


@pytest.fixture
def org_rows(monkeypatch) -> tuple[dict[str, bool], AsyncMock]:
    """Whether each org's row says it is personal, read through Prisma; an
    org with no row is absent."""
    is_personal: dict[str, bool] = {}

    async def find_unique(where: dict) -> MagicMock | None:
        if where["id"] not in is_personal:
            return None
        return MagicMock(isPersonal=is_personal[where["id"]])

    find = AsyncMock(side_effect=find_unique)
    monkeypatch.setattr(
        lease_policy, "prisma", MagicMock(organization=MagicMock(find_unique=find))
    )
    return is_personal, find


@pytest.fixture
async def new_orgs():
    """Ids of orgs no test has asked about, whose cached kinds go after."""
    made: list[str] = []

    def make(count: int) -> list[str]:
        made.extend(f"org-{uuid4()}" for _ in range(count))
        return made[-count:]

    yield make
    redis = await get_async_redis()
    for org in made:
        await redis.delete(lease_policy._org_kind_key(org))


async def test_an_orgs_kind_is_read_once_for_every_process(
    org_rows, new_orgs: Callable[[int], list[str]]
) -> None:
    """Every process shares the answer, so a lease reads no row to find it."""
    team, personal, deleted = new_orgs(3)
    is_personal, find = org_rows
    is_personal.update({team: False, personal: True})

    asked = [team, team, personal, personal, deleted, deleted]

    assert [await is_team_org(org) for org in asked] == [
        True,
        True,
        False,
        False,
        False,
        False,
    ]
    assert find.await_count == 3


async def test_team_orgs_asks_the_cache_about_every_org_of_a_lease_at_once(
    monkeypatch, set_live_leases, org_rows
) -> None:
    """So a cache that doesn't answer costs a lease one timeout, not one for
    each org it names."""
    set_live_leases(TEAM_ORGS)
    orgs = [f"org-{uuid4()}" for _ in range(3)]
    kinds = {lease_policy._org_kind_key(org): PERSONAL_ORG for org in orgs}
    kinds[lease_policy._org_kind_key(orgs[-1])] = TEAM_ORG
    every_org_asked = asyncio.Barrier(len(orgs))

    async def get(key: str) -> bytes:
        await every_org_asked.wait()
        return kinds[key]

    redis = MagicMock(get=AsyncMock(side_effect=get))
    monkeypatch.setattr(lease_policy, "get_async_redis", AsyncMock(return_value=redis))
    # Longer than the test waits: one org at a time can't get past the barrier.
    monkeypatch.setattr(lease_policy, "REDIS_OP_TIMEOUT_S", 60)

    async with asyncio.timeout(10):
        assert await holds_lease(named_lease(None), orgs)
    _, find = org_rows
    find.assert_not_awaited()


async def test_a_conversion_makes_every_process_read_a_team_org_before_it_commits(
    org_rows, new_orgs: Callable[[int], list[str]]
) -> None:
    (org,) = new_orgs(1)
    is_personal, find = org_rows
    is_personal[org] = True
    assert not await is_team_org(org)

    async with converting_to_team_org(org):
        assert await is_team_org(org)
        is_personal[org] = False

    assert await is_team_org(org)
    assert find.await_count == 1


async def test_an_answer_read_before_a_conversion_never_replaces_the_one_it_stored(
    monkeypatch, new_orgs: Callable[[int], list[str]]
) -> None:
    """A process reads the row of an org about to be converted, then stalls
    until the conversion has committed before it caches what it read."""
    (org,) = new_orgs(1)
    read, converted = asyncio.Event(), asyncio.Event()

    async def read_before_the_conversion(organization_id: str) -> bool:
        read.set()
        await converted.wait()
        return False

    monkeypatch.setattr(lease_policy, "query_is_team_org", read_before_the_conversion)
    stale = asyncio.create_task(is_team_org(org))
    try:
        async with asyncio.timeout(30):
            await read.wait()
        async with converting_to_team_org(org):
            pass
        converted.set()
        assert not await stale
    finally:
        # Should the wait time out, the stalled read ends with the test.
        converted.set()
        stale.cancel()
        await asyncio.gather(stale, return_exceptions=True)

    monkeypatch.setattr(
        lease_policy,
        "query_is_team_org",
        AsyncMock(side_effect=AssertionError("the cached answer was dropped")),
    )
    assert await is_team_org(org)
    assert await (await get_async_redis()).get(lease_policy._org_kind_key(org)) == (
        TEAM_ORG
    )


async def test_a_conversion_the_cache_cant_record_doesnt_start(
    monkeypatch, new_orgs: Callable[[int], list[str]]
) -> None:
    """Otherwise the org would turn into a team org that a process can still
    read as personal for up to a minute."""
    (org,) = new_orgs(1)
    redis = MagicMock(set=AsyncMock(side_effect=ConnectionError("cache down")))
    monkeypatch.setattr(lease_policy, "get_async_redis", AsyncMock(return_value=redis))
    flip = AsyncMock()

    with pytest.raises(ConnectionError):
        async with converting_to_team_org(org):
            await flip()

    flip.assert_not_awaited()


async def test_a_conversion_still_succeeds_when_only_the_later_write_fails(
    monkeypatch, caplog, new_orgs: Callable[[int], list[str]]
) -> None:
    """The answer stored before the flip still covers it."""
    (org,) = new_orgs(1)
    redis = MagicMock(set=AsyncMock(side_effect=[True, ConnectionError("cache down")]))
    monkeypatch.setattr(lease_policy, "get_async_redis", AsyncMock(return_value=redis))
    flip = AsyncMock()

    with caplog.at_level(logging.WARNING, logger=lease_policy.logger.name):
        async with converting_to_team_org(org):
            await flip()

    flip.assert_awaited_once()
    assert redis.set.await_count == 2
    assert "still holds" in caplog.text


@pytest.mark.parametrize(
    ("mode", "level", "refused"),
    [
        (OFF, logging.INFO, "none is held or refused"),
        (TEAM_ORGS, logging.ERROR, "every lease on a resource in a team org"),
        (ALL, logging.ERROR, "every lease is refused"),
    ],
)
def test_a_replica_without_an_address_says_what_it_refuses(
    monkeypatch, caplog, set_live_leases, mode, level: int, refused: str
) -> None:
    """Only a replica that holds leases raises an alarm about its missing
    address; with leases off it is a note for whoever turns them on."""
    monkeypatch.setattr(lease_holder, "_refusing_leases", False)
    monkeypatch.setenv("KUBERNETES_SERVICE_HOST", "10.0.0.1")
    monkeypatch.delenv(lease_holder.LEASE_HOST_ENV, raising=False)
    set_live_leases(mode)

    with caplog.at_level(logging.INFO, logger=lease_holder.logger.name):
        refuse_unroutable_leases()

    (record,) = [r for r in caplog.records if r.name == lease_holder.logger.name]
    assert record.levelno == level
    assert refused in record.getMessage()
