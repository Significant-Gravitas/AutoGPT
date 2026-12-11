"""The database manager's side of the live-lease switch, against the real
membership tables: what it grants on a Kubernetes replica that has no pod
address to route leases by (`backend.data.lease_mode`)."""

import asyncio
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from backend.api.features.orgs.db import (
    convert_personal_org,
    create_org,
    get_user_default_team,
)
from backend.data import lease_holder, lease_policy, tenancy
from backend.data.db import prisma
from backend.data.lease_holder import LeaseRoutingUnavailable
from backend.data.lease_mode import is_unheld, new_unheld_lease_id
from backend.data.tenancy import (
    acquire_agent_graph_attachment_lease,
    acquire_alert_condition_delivery_lease,
    acquire_live_resource_lease,
    acquire_live_resource_scopes_lease,
    acquire_store_listing_version_delivery_lease,
    is_agent_graph_attachment_lease_active,
    is_alert_condition_delivery_lease_active,
    is_live_resource_lease_active,
    is_store_listing_version_delivery_lease_active,
    lock_live_org_membership_scope,
    release_agent_graph_attachment_lease,
    release_alert_condition_delivery_lease,
    release_live_resource_lease,
    release_store_listing_version_delivery_lease,
)
from backend.platform_linking import db as platform_linking_db
from backend.util.settings import LiveLeaseMode

pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.usefixtures("server"),
]

# Ten times what an uncontended lock takes on a slow runner; a lease that was
# held after all would make the change wait its full minute.
UNCONTENDED_SECONDS = 10


@pytest.mark.usefixtures("kubernetes_replica_without_address")
async def test_with_leases_off_every_kind_is_granted_and_nothing_is_held(
    set_live_leases,
) -> None:
    set_live_leases(LiveLeaseMode.OFF)
    user_id, org_id, team_id = await _personal_account("leases-off")

    resource = await acquire_live_resource_lease(user_id, org_id, team_id, "execute")
    scopes, authorized = await acquire_live_resource_scopes_lease(
        user_id, [(org_id, team_id)], "execute"
    )
    attachment = await acquire_agent_graph_attachment_lease(
        [str(uuid4())], organization_ids=[org_id]
    )
    condition = await acquire_alert_condition_delivery_lease(
        [str(uuid4())], organization_ids=[org_id]
    )
    verdict = await acquire_store_listing_version_delivery_lease(
        str(uuid4()), organization_ids=[org_id]
    )
    link = await platform_linking_db.acquire_platform_link_lease(
        "DISCORD", None, f"platform-user-{uuid4()}"
    )

    assert resource is not None and authorized == [(org_id, team_id)]
    granted = [resource, scopes, attachment, condition, verdict, link]
    assert all(is_unheld(lease_id) for lease_id in granted)
    assert not tenancy._live_transaction_lease_holders
    assert not platform_linking_db._platform_link_leases
    # Renewing and releasing succeed, with nothing to renew or release.
    for is_active, release, lease_id in [
        (is_live_resource_lease_active, release_live_resource_lease, resource),
        (is_live_resource_lease_active, release_live_resource_lease, scopes),
        (
            is_agent_graph_attachment_lease_active,
            release_agent_graph_attachment_lease,
            attachment,
        ),
        (
            is_alert_condition_delivery_lease_active,
            release_alert_condition_delivery_lease,
            condition,
        ),
        (
            is_store_listing_version_delivery_lease_active,
            release_store_listing_version_delivery_lease,
            verdict,
        ),
        (
            platform_linking_db.is_platform_link_lease_active,
            platform_linking_db.release_platform_link_lease,
            link,
        ),
    ]:
        assert await is_active(lease_id)
        assert await release(lease_id)


@pytest.mark.usefixtures("kubernetes_replica_without_address")
async def test_with_leases_off_taking_a_lease_still_checks_access(
    set_live_leases,
) -> None:
    set_live_leases(LiveLeaseMode.OFF)
    _, org_id, team_id = await _personal_account("off-owner")
    stranger_id, own_org_id, own_team_id = await _personal_account("off-stranger")

    assert (
        await acquire_live_resource_lease(stranger_id, org_id, team_id, "execute")
        is None
    )
    _, authorized = await acquire_live_resource_scopes_lease(
        stranger_id, [(org_id, team_id), (own_org_id, own_team_id)], "execute"
    )
    assert authorized == [(own_org_id, own_team_id)]


@pytest.mark.usefixtures("kubernetes_replica_without_address")
async def test_with_leases_off_a_removal_doesnt_wait_for_a_lease(
    set_live_leases,
) -> None:
    """What off gives up: a membership change takes its locks at once, with a
    member's lease granted in the same org."""
    set_live_leases(LiveLeaseMode.OFF)
    owner_id, org_id, team_id = await _team_org("off-removal")

    lease_id = await acquire_live_resource_lease(owner_id, org_id, team_id, "execute")
    assert lease_id is not None
    try:
        async with prisma.tx() as tx:
            async with asyncio.timeout(UNCONTENDED_SECONDS):
                await lock_live_org_membership_scope(tx, org_id, owner_id)
    finally:
        assert await release_live_resource_lease(lease_id)


@pytest.mark.usefixtures("kubernetes_replica_without_address")
async def test_team_orgs_refuses_only_team_org_leases_without_an_address(
    set_live_leases,
) -> None:
    set_live_leases(LiveLeaseMode.TEAM_ORGS)
    user_id, personal_org_id, personal_team_id = await _personal_account("tos")
    owner_id, team_org_id, team_team_id = await _team_org("tos-team")

    personal = await acquire_live_resource_lease(
        user_id, personal_org_id, personal_team_id, "execute"
    )
    attachment = await acquire_agent_graph_attachment_lease(
        [str(uuid4())], organization_ids=[personal_org_id]
    )
    link = await platform_linking_db.acquire_platform_link_lease(
        "DISCORD", None, f"platform-user-{uuid4()}"
    )

    assert personal is not None
    assert all(is_unheld(lease_id) for lease_id in (personal, attachment, link))
    with pytest.raises(LeaseRoutingUnavailable):
        await acquire_live_resource_lease(
            owner_id, team_org_id, team_team_id, "execute"
        )
    with pytest.raises(LeaseRoutingUnavailable):
        await acquire_agent_graph_attachment_lease(
            [str(uuid4())], organization_ids=[personal_org_id, team_org_id]
        )
    # A lease over a personal and a team scope is held, all of it.
    with pytest.raises(LeaseRoutingUnavailable):
        await acquire_live_resource_scopes_lease(
            owner_id,
            [(team_org_id, team_team_id), (personal_org_id, personal_team_id)],
            "execute",
        )


async def test_team_orgs_holds_team_org_leases_where_they_can_be_routed(
    monkeypatch, set_live_leases
) -> None:
    monkeypatch.setattr(lease_holder, "_refusing_leases", False)
    set_live_leases(LiveLeaseMode.TEAM_ORGS)
    owner_id, org_id, team_id = await _team_org("tos-held")

    lease_id = await acquire_live_resource_lease(owner_id, org_id, team_id, "execute")

    await _assert_held(lease_id)


async def test_team_orgs_holds_a_converted_orgs_leases_at_once(
    monkeypatch, set_live_leases
) -> None:
    """Whether an org is a team org is cached for every process, and
    converting one stores the new answer: a member could join it straight
    away, so its next lease is held, not granted on the old answer."""
    monkeypatch.setattr(lease_holder, "_refusing_leases", False)
    set_live_leases(LiveLeaseMode.TEAM_ORGS)
    user_id, org_id, team_id = await _personal_account("tos-convert")

    personal = await acquire_live_resource_lease(user_id, org_id, team_id, "execute")
    await convert_personal_org(org_id, user_id)
    converted = await acquire_live_resource_lease(user_id, org_id, team_id, "execute")

    assert personal is not None and is_unheld(personal)
    await _assert_held(converted)


async def test_a_lease_checked_as_an_org_converts_cant_make_it_personal_again(
    monkeypatch, set_live_leases
) -> None:
    """A lease reads the org's row while it is still personal, then stalls
    until the conversion has committed before it caches what it read. That
    answer must not replace the conversion's, or the org's leases would go
    unheld for the minute it is cached."""
    monkeypatch.setattr(lease_holder, "_refusing_leases", False)
    set_live_leases(LiveLeaseMode.TEAM_ORGS)
    user_id, org_id, team_id = await _personal_account("tos-race")
    read, converted = asyncio.Event(), asyncio.Event()
    query = lease_policy.query_is_team_org

    async def read_before_the_conversion(organization_id: str) -> bool:
        team = await query(organization_id)
        read.set()
        await converted.wait()
        return team

    monkeypatch.setattr(lease_policy, "query_is_team_org", read_before_the_conversion)
    before = asyncio.create_task(
        acquire_live_resource_lease(user_id, org_id, team_id, "execute")
    )
    try:
        async with asyncio.timeout(UNCONTENDED_SECONDS):
            await read.wait()
        monkeypatch.setattr(lease_policy, "query_is_team_org", query)
        await convert_personal_org(org_id, user_id)
        converted.set()
        granted_before = await before
    finally:
        # Should the wait time out, the stalled lease ends with the test.
        converted.set()
        before.cancel()
        await asyncio.gather(before, return_exceptions=True)

    after = await acquire_live_resource_lease(user_id, org_id, team_id, "execute")

    assert granted_before is not None and is_unheld(granted_before)
    await _assert_held(after)


async def test_a_conversion_the_shared_cache_cant_record_doesnt_happen(
    monkeypatch,
) -> None:
    """Otherwise the org would be a team org that every process still reads
    as personal for up to a minute."""
    user_id, org_id, _ = await _personal_account("tos-unrecorded")
    redis = MagicMock(set=AsyncMock(side_effect=ConnectionError("cache down")))
    monkeypatch.setattr(lease_policy, "get_async_redis", AsyncMock(return_value=redis))

    with pytest.raises(ConnectionError):
        await convert_personal_org(org_id, user_id)

    org = await prisma.organization.find_unique(where={"id": org_id})
    assert org is not None and org.isPersonal
    assert await prisma.orgmember.count(where={"userId": user_id}) == 1


@pytest.mark.usefixtures("kubernetes_replica_without_address")
async def test_all_refuses_every_lease_without_an_address(set_live_leases) -> None:
    """Today's behaviour, kept: the reason the switch exists."""
    set_live_leases(LiveLeaseMode.ALL)
    user_id, org_id, team_id = await _personal_account("all")

    with pytest.raises(LeaseRoutingUnavailable):
        await acquire_live_resource_lease(user_id, org_id, team_id, "execute")
    with pytest.raises(LeaseRoutingUnavailable):
        await acquire_agent_graph_attachment_lease(
            [str(uuid4())], organization_ids=[org_id]
        )
    with pytest.raises(LeaseRoutingUnavailable):
        await platform_linking_db.acquire_platform_link_lease(
            "DISCORD", None, f"platform-user-{uuid4()}"
        )


@pytest.mark.usefixtures("kubernetes_replica_without_address")
async def test_a_replica_set_to_all_holds_nothing_a_service_set_to_off_names_unheld(
    set_live_leases,
) -> None:
    """Mid-rollout: a service already set to off asks for its lease unheld,
    and a replica still set to all grants it so, rather than refuse it."""
    set_live_leases(LiveLeaseMode.ALL)
    user_id, org_id, team_id = await _personal_account("rollout")
    name = new_unheld_lease_id()

    granted = await acquire_live_resource_lease(
        user_id, org_id, team_id, "execute", lease_id=name
    )

    assert granted == name
    assert await is_live_resource_lease_active(name)
    assert await release_live_resource_lease(name)
    assert not tenancy._live_transaction_lease_holders


async def _assert_held(lease_id: str | None) -> None:
    """*lease_id* is a resource lease this process holds; it is released."""
    assert lease_id is not None and not is_unheld(lease_id)
    try:
        assert lease_id in tenancy._live_resource_leases
    finally:
        assert await release_live_resource_lease(lease_id)


async def _personal_account(prefix: str) -> tuple[str, str, str]:
    """A new user, their personal org and its default team."""
    user_id = f"{prefix}-{uuid4()}"
    await prisma.user.create(data={"id": user_id, "email": f"{user_id}@example.com"})
    org_id, team_id = await get_user_default_team(user_id)
    assert org_id is not None and team_id is not None
    return user_id, org_id, team_id


async def _team_org(prefix: str) -> tuple[str, str, str]:
    """A new team org's owner, the org and its default team."""
    owner_id = f"{prefix}-owner-{uuid4()}"
    await prisma.user.create(data={"id": owner_id, "email": f"{owner_id}@example.com"})
    org = await create_org(prefix, f"{prefix}-{uuid4()}", owner_id)
    team = await prisma.team.find_first(where={"orgId": org.id, "isDefault": True})
    assert team is not None
    return owner_id, org.id, team.id
