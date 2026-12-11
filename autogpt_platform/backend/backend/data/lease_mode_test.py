"""The live-lease switch: which leases each position holds, and the ids of
those it lets go unheld (`backend.data.lease_mode`, `backend.data.lease_policy`)."""

import logging
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from backend.data import lease_holder, lease_policy
from backend.data.lease_holder import (
    LeaseHolder,
    holder_of,
    lease_holder_address,
    named_lease,
    refuse_unroutable_leases,
    require_held_here,
)
from backend.data.lease_mode import is_unheld, new_unheld_lease_id, unheld_lease_id
from backend.data.lease_policy import (
    forget_org_kind,
    holds_lease,
    holds_platform_link_lease,
)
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
    assert "Unknown LIVE_LEASES 'sometimes'" in caplog.text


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
        # A caller that names no orgs gets its lease held, as before the switch.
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


async def test_an_orgs_kind_is_read_once_until_it_is_converted(monkeypatch) -> None:
    """Every process shares the answer, so a lease reads no row to find it;
    converting an org drops it, so the next lease reads the org again."""
    team, personal, deleted = (f"org-{uuid4()}" for _ in range(3))
    is_personal = {team: False, personal: True}

    async def find_unique(where: dict) -> MagicMock | None:
        if where["id"] not in is_personal:
            return None
        return MagicMock(isPersonal=is_personal[where["id"]])

    find = AsyncMock(side_effect=find_unique)
    monkeypatch.setattr(
        lease_policy, "prisma", MagicMock(organization=MagicMock(find_unique=find))
    )
    asked = [team, team, personal, personal, deleted, deleted]
    try:
        assert [await lease_policy.is_team_org(org) for org in asked] == [
            True,
            True,
            False,
            False,
            False,
            False,
        ]
        assert find.await_count == 3

        is_personal[personal] = False
        forget_org_kind(personal)

        assert await lease_policy.is_team_org(personal)
        assert find.await_count == 4
    finally:
        for org in (team, personal, deleted):
            forget_org_kind(org)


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
