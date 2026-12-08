from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.data import lease_holder
from backend.data.lease_holder import (
    INSTANCE_ID,
    LeaseHolder,
    LeaseRoutingUnavailable,
    WrongLeaseHolder,
    drop_pin,
    holder_of,
    lease_holder_address,
    named_lease,
    own_holder,
    pinned_holder,
    pinned_holder_sync,
    refuse_unroutable_leases,
    require_held_here,
    require_routable,
)

HERE = LeaseHolder(instance=INSTANCE_ID, address="10.0.0.5:8005")
ELSEWHERE = LeaseHolder(instance="another-instance", address="10.0.0.6:8005")


@pytest.mark.parametrize("holder", [HERE, ELSEWHERE])
def test_a_lease_name_carries_its_holder(holder: LeaseHolder) -> None:
    lease_id = named_lease(holder)

    assert holder_of(lease_id) == holder
    assert lease_holder_address({"lease_id": lease_id}) == holder.address


def test_a_lease_named_where_no_address_is_advertised_names_no_holder() -> None:
    lease_id = named_lease(None)

    assert holder_of(lease_id) is None
    assert lease_holder_address({"lease_id": lease_id}) is None
    assert lease_holder_address({"user_id": "user-1"}) is None


@pytest.mark.parametrize(
    ("host", "address"),
    [("10.0.0.5", "10.0.0.5:8005"), ("fd00::5", "[fd00::5]:8005")],
)
def test_the_database_manager_advertises_its_pod_address(
    monkeypatch, host: str, address: str
) -> None:
    monkeypatch.setenv(lease_holder.LEASE_HOST_ENV, host)
    monkeypatch.setattr(
        lease_holder, "Config", lambda: MagicMock(database_api_port=8005)
    )

    assert own_holder() == LeaseHolder(instance=INSTANCE_ID, address=address)


def test_a_call_about_a_lease_another_replica_holds_is_refused() -> None:
    """A renewal or release that reaches the wrong replica is told so, rather
    than told the lease is gone; one held here, or naming no holder, goes on."""
    with pytest.raises(WrongLeaseHolder):
        require_held_here(named_lease(ELSEWHERE))

    require_held_here(named_lease(HERE))
    require_held_here(named_lease(None))


@pytest.mark.parametrize(
    ("in_kubernetes", "advertised", "refused"),
    [(True, False, True), (True, True, False), (False, False, False)],
)
def test_a_replica_with_no_address_to_route_by_refuses_every_lease(
    monkeypatch, in_kubernetes: bool, advertised: bool, refused: bool
) -> None:
    """In Kubernetes the database manager runs as several replicas, and a
    lease granted with no address to route back by would be reached again
    only by chance: it refuses them all instead, loudly. A single replica,
    as in docker compose, needs no address."""
    monkeypatch.setattr(lease_holder, "_refusing_leases", False)
    for name, on in [
        ("KUBERNETES_SERVICE_HOST", in_kubernetes),
        (lease_holder.LEASE_HOST_ENV, advertised),
    ]:
        if on:
            monkeypatch.setenv(name, "10.0.0.5")
        else:
            monkeypatch.delenv(name, raising=False)

    refuse_unroutable_leases()

    if refused:
        with pytest.raises(LeaseRoutingUnavailable):
            require_routable()
    else:
        require_routable()


@pytest.mark.asyncio
async def test_a_client_keeps_its_holder_until_it_expires_or_is_dropped(
    monkeypatch,
) -> None:
    """Leases are named after one replica for a while, then whichever answers
    next, so they spread across replicas; one that fails is dropped at once."""
    clock = [100.0]
    monkeypatch.setattr(lease_holder, "monotonic", lambda: clock[0])
    monkeypatch.setattr(lease_holder, "_pins", {})
    lease_db = MagicMock(
        live_lease_holder=AsyncMock(side_effect=[HERE, ELSEWHERE, HERE])
    )

    assert await pinned_holder(lease_db) == HERE
    clock[0] += lease_holder.PIN_SECONDS - 1
    assert await pinned_holder(lease_db) == HERE
    clock[0] += 1
    assert await pinned_holder(lease_db) == ELSEWHERE

    drop_pin(HERE)
    assert await pinned_holder(lease_db) == ELSEWHERE
    drop_pin(ELSEWHERE)
    assert await pinned_holder(lease_db) == HERE
    assert lease_db.live_lease_holder.await_count == 3


def test_a_synchronous_client_asks_again_once_its_holder_expires(
    monkeypatch,
) -> None:
    clock = [100.0]
    monkeypatch.setattr(lease_holder, "monotonic", lambda: clock[0])
    monkeypatch.setattr(lease_holder, "_pins", {})
    lease_db = MagicMock(live_lease_holder=MagicMock(side_effect=[HERE, ELSEWHERE]))

    assert pinned_holder_sync(lease_db) == HERE
    clock[0] += lease_holder.PIN_SECONDS
    assert pinned_holder_sync(lease_db) == ELSEWHERE


@pytest.mark.parametrize(
    "address, routed",
    [
        ("10.0.0.5:8005", True),
        ("[fd00::5]:8005", True),
        ("database-manager.dev.svc:8005", True),
        ("10.0.0.5", False),
        ("10.0.0.5:8005/admin", False),
        ("evil.example/path:80", False),
        ("10.0.0.5:8005?next=1", False),
        ("user@10.0.0.5:8005", False),
    ],
)
def test_a_lease_routes_only_to_a_plain_host_and_port(address, routed) -> None:
    """Only this code names leases, but a lease's address goes into a URL
    that carries the internal key, so anything but a host and port routes
    nowhere, and the replica that gets the call refuses it."""
    lease_id = f"lease-1@replica-1@{address}"

    assert lease_holder.lease_holder_address({"lease_id": lease_id}) == (
        address if routed else None
    )
