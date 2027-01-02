"""DB-backed tests for execute_transfer (#15267, #15271).

These run against the real database on purpose: the original audit-log bug
was invisible to tests that mock ``prisma.auditlog.create``.
"""

import asyncio
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from prisma.enums import GrantPrincipalType
from prisma.errors import UniqueViolationError
from prisma.models import (
    AgentGraph,
    AgentGraphGrant,
    AuditLog,
    StoreListing,
    Team,
    TransferRequest,
)

from backend.api.features.transfers import db as transfers_db
from backend.util.exceptions import ConflictError


async def _approved_transfer(world: dict, target_org: str) -> str:
    tr = await transfers_db.create_transfer(
        source_org_id=world["org_a"],
        target_org_id=target_org,
        resource_type=world["resource_type"],
        resource_id=world["resource_id"],
        user_id=world["source_user"],
    )
    await transfers_db.approve_transfer(tr.id, world["source_user"], world["org_a"])
    await transfers_db.approve_transfer(tr.id, world["target_user"], target_org)
    return tr.id


async def _stale_transfer(world: dict, target_org: str) -> str:
    """An approved request for the resource, written straight to the table.

    A resource has at most one open transfer (create_transfer refuses a second
    and the `TransferRequest_one_open_per_resource` index backs it), so this
    can only be added once no other transfer of the resource is open.
    """
    tr = await TransferRequest.prisma().create(
        data={
            "resourceType": world["resource_type"],
            "resourceId": world["resource_id"],
            "sourceOrganizationId": world["org_a"],
            "targetOrganizationId": target_org,
            "initiatedByUserId": world["source_user"],
            "status": "SOURCE_APPROVED",
            "sourceApprovedByUserId": world["source_user"],
            "targetApprovedByUserId": world["target_user"],
        }
    )
    return tr.id


async def _resource_orgs(world: dict) -> set[str | None]:
    if world["resource_type"] == "StoreListing":
        listing = await StoreListing.prisma().find_unique_or_raise(
            where={"id": world["resource_id"]}
        )
        return {listing.owningOrgId}
    rows = await AgentGraph.prisma().find_many(where={"id": world["graph_id"]})
    return {row.organizationId for row in rows}


async def _status(transfer_id: str) -> str:
    tr = await TransferRequest.prisma().find_unique_or_raise(where={"id": transfer_id})
    return tr.status


@pytest.mark.asyncio(loop_scope="session")
async def test_execute_moves_resource_and_writes_audit_rows(transfer_world):
    world = transfer_world
    t1 = await _approved_transfer(world, world["org_b"])

    result = await transfers_db.execute_transfer(
        t1, world["source_user"], world["org_a"]
    )

    assert result.status == "COMPLETED"
    assert await _resource_orgs(world) == {world["org_b"]}
    # Every version lands at the target org's home, owned by the target approver;
    # a listing takes its workflow with it.
    versions = await AgentGraph.prisma().find_many(where={"id": world["graph_id"]})
    assert len(versions) == 2
    assert all(
        v.organizationId == world["org_b"]
        and v.teamId is None
        and v.userId == world["target_user"]
        for v in versions
    )
    if world["resource_type"] == "StoreListing":
        listing = await StoreListing.prisma().find_unique_or_raise(
            where={"id": world["resource_id"]}
        )
        assert listing.owningUserId == world["target_user"]
    audit = await AuditLog.prisma().find_many(where={"entityId": t1})
    assert len(audit) == 2
    assert {row.organizationId for row in audit} == {world["org_a"], world["org_b"]}
    for row in audit:
        assert row.action == "TRANSFER_EXECUTED"
        assert row.afterJson == {
            "resourceType": world["resource_type"],
            "resourceId": world["resource_id"],
            "sourceOrganizationId": world["org_a"],
            "targetOrganizationId": world["org_b"],
        }
        assert row.beforeJson == {"organizationId": world["org_a"]}


@pytest.mark.asyncio(loop_scope="session")
async def test_audit_failure_rolls_back_the_move(transfer_world):
    world = transfer_world
    t1 = await _approved_transfer(world, world["org_b"])
    audit_actions = type(transfers_db.prisma.auditlog)
    create_audit = audit_actions.create
    inserted = []

    async def fail_second_audit(self, **kwargs):
        if inserted:
            raise RuntimeError("second audit down")
        row = await create_audit(self, **kwargs)
        inserted.append(row.id)
        return row

    with (
        patch.object(audit_actions, "create", fail_second_audit),
        pytest.raises(RuntimeError, match="second audit down"),
    ):
        await transfers_db.execute_transfer(t1, world["source_user"], world["org_a"])

    assert len(inserted) == 1
    assert await _resource_orgs(world) == {world["org_a"]}
    assert await _status(t1) == "SOURCE_APPROVED"
    assert await AuditLog.prisma().count(where={"entityId": t1}) == 0


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.asyncio(loop_scope="session")
async def test_a_move_ends_its_shares_and_says_so_in_the_log(
    transfer_world, fails: bool
):
    """One entry for each team, with what it had, or none when nothing moved."""
    world = transfer_world
    teams = [
        await Team.prisma().create(
            data={"orgId": world["org_a"], "name": name, "slug": str(uuid4())}
        )
        for name in ("Design", "Sales")
    ]
    shares = {
        team.id: await AgentGraphGrant.prisma().create(
            data={
                "agentGraphId": world["graph_id"],
                "agentGraphVersion": version,
                "principalType": GrantPrincipalType.TEAM,
                "principalId": team.id,
                "organizationId": world["org_a"],
                "createdByUserId": world["source_user"],
            }
        )
        for version, team in enumerate(teams, start=1)
    }
    t1 = await _approved_transfer(world, world["org_b"])

    if fails:
        with (
            patch.object(
                transfers_db, "_claim_completion", side_effect=RuntimeError("down")
            ),
            pytest.raises(RuntimeError, match="down"),
        ):
            await transfers_db.execute_transfer(
                t1, world["source_user"], world["org_a"]
            )
    else:
        await transfers_db.execute_transfer(t1, world["source_user"], world["org_a"])

    left = await AgentGraphGrant.prisma().count(
        where={"agentGraphId": world["graph_id"]}
    )
    entries = await AuditLog.prisma().find_many(
        where={"entityType": "AgentGraphGrant", "organizationId": world["org_a"]}
    )
    assert left == (2 if fails else 0)
    assert {
        entry.teamId: (
            entry.entityId,
            entry.action,
            entry.actorUserId,
            entry.beforeJson["version"],
            entry.afterJson,
        )
        for entry in entries
    } == (
        {}
        if fails
        else {
            team_id: (
                share.id,
                "GRAPH_SHARE_REMOVED",
                world["source_user"],
                share.agentGraphVersion,
                None,
            )
            for team_id, share in shares.items()
        }
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_stale_transfer_cannot_move_resource_away_from_new_owner(transfer_world):
    world = transfer_world
    t1 = await _approved_transfer(world, world["org_b"])

    await transfers_db.execute_transfer(t1, world["source_user"], world["org_a"])

    # A request still naming the old owner can't move the resource away from
    # the new one: execute re-checks ownership and closes it.
    t2 = await _stale_transfer(world, world["org_c"])
    with pytest.raises(ValueError, match="no longer belongs"):
        await transfers_db.execute_transfer(t2, world["source_user"], world["org_a"])
    assert await _resource_orgs(world) == {world["org_b"]}
    assert await _status(t2) == "REJECTED"


@pytest.mark.asyncio(loop_scope="session")
async def test_deleted_resource_rejects_the_transfer(transfer_world):
    world = transfer_world
    t1 = await _approved_transfer(world, world["org_b"])
    if world["resource_type"] == "AgentGraph":
        await AgentGraph.prisma().update_many(
            where={"id": world["graph_id"]}, data={"isActive": False}
        )
    else:
        await StoreListing.prisma().update(
            where={"id": world["resource_id"]}, data={"isDeleted": True}
        )

    with pytest.raises(ValueError):
        await transfers_db.execute_transfer(t1, world["source_user"], world["org_a"])

    assert await _resource_orgs(world) == {world["org_a"]}
    assert await _status(t1) == "REJECTED"


@pytest.mark.asyncio(loop_scope="session")
async def test_cancelled_transfer_cannot_be_executed(transfer_world):
    world = transfer_world
    t1 = await _approved_transfer(world, world["org_b"])
    await TransferRequest.prisma().update(
        where={"id": t1}, data={"status": "CANCELLED"}
    )

    with pytest.raises(ValueError):
        await transfers_db.execute_transfer(t1, world["source_user"], world["org_a"])

    assert await _resource_orgs(world) == {world["org_a"]}
    assert await _status(t1) == "CANCELLED"


@pytest.mark.asyncio(loop_scope="session")
async def test_reject_racing_execute_cannot_undo_a_completed_transfer(
    transfer_world,
):
    world = transfer_world
    t1 = await _approved_transfer(world, world["org_b"])
    # The reject read the transfer while it was still open...
    stale = await TransferRequest.prisma().find_unique_or_raise(where={"id": t1})

    # ...then the execute committed before the reject wrote.
    await transfers_db.execute_transfer(t1, world["source_user"], world["org_a"])

    # The actions object uses __slots__, so patch its class for this call.
    with patch.object(
        type(transfers_db.prisma.transferrequest),
        "find_unique",
        AsyncMock(return_value=stale),
    ), pytest.raises(ValueError):
        await transfers_db.reject_transfer(t1, world["target_user"], world["org_b"])

    assert await _status(t1) == "COMPLETED"
    assert await _resource_orgs(world) == {world["org_b"]}


@pytest.mark.asyncio(loop_scope="session")
async def test_a_resource_never_has_two_open_transfers(transfer_world):
    """Two approved requests for one resource can't race to move it: a second
    open request is refused, by create_transfer and by the database."""
    world = transfer_world
    t1 = await _approved_transfer(world, world["org_b"])

    with pytest.raises(ValueError, match="already has an open transfer"):
        await transfers_db.create_transfer(
            source_org_id=world["org_a"],
            target_org_id=world["org_c"],
            resource_type=world["resource_type"],
            resource_id=world["resource_id"],
            user_id=world["source_user"],
        )
    with pytest.raises(UniqueViolationError):
        await _stale_transfer(world, world["org_c"])

    await transfers_db.execute_transfer(t1, world["source_user"], world["org_a"])
    assert await _resource_orgs(world) == {world["org_b"]}
    assert await _status(t1) == "COMPLETED"


@pytest.mark.asyncio(loop_scope="session")
async def test_concurrent_double_execute_moves_once(transfer_world):
    world = transfer_world
    t1 = await _approved_transfer(world, world["org_b"])

    results = await asyncio.gather(
        *(
            transfers_db.execute_transfer(t1, world["source_user"], world["org_a"])
            for _ in range(2)
        ),
        return_exceptions=True,
    )

    assert sum(not isinstance(r, BaseException) for r in results) == 1, results
    assert all(
        isinstance(r, (ValueError, transfers_db.TransferResponse)) for r in results
    ), results
    assert await _status(t1) == "COMPLETED"
    assert await AuditLog.prisma().count(where={"entityId": t1}) == 2


@pytest.mark.asyncio(loop_scope="session")
async def test_execute_claim_rechecks_status_after_stale_read(transfer_world):
    world = transfer_world
    t1 = await _approved_transfer(world, world["org_b"])
    stale = await TransferRequest.prisma().find_unique_or_raise(where={"id": t1})
    await transfers_db.reject_transfer(t1, world["target_user"], world["org_b"])

    with patch.object(
        type(transfers_db.prisma.transferrequest),
        "find_unique",
        AsyncMock(return_value=stale),
    ), pytest.raises(ValueError, match="no longer open"):
        await transfers_db.execute_transfer(t1, world["source_user"], world["org_a"])

    assert await _resource_orgs(world) == {world["org_a"]}
    assert await _status(t1) == "REJECTED"
    assert await AuditLog.prisma().count(where={"entityId": t1}) == 0


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("transfer_world", ["StoreListing"], indirect=True)
async def test_a_listing_moves_only_to_an_org_without_its_slug(transfer_world):
    """A listing's slug is unique within its org, not across orgs: the target
    org may hold a listing with the same slug, and moving this one there is
    then a conflict (409) that moves nothing and leaves the transfer open, to
    run again once one of the two has another slug."""
    world = transfer_world
    listing = await StoreListing.prisma().find_unique_or_raise(
        where={"id": world["resource_id"]}
    )
    other_graph_id = str(uuid4())
    await AgentGraph.prisma().create(
        data={
            "id": other_graph_id,
            "version": 1,
            "userId": world["target_user"],
            "organizationId": world["org_b"],
        }
    )
    try:
        await StoreListing.prisma().create(
            data={
                "agentGraphId": other_graph_id,
                "owningUserId": world["target_user"],
                "owningOrgId": world["org_b"],
                "slug": listing.slug,
            }
        )
        t1 = await _approved_transfer(world, world["org_b"])

        with pytest.raises(ConflictError, match=listing.slug):
            await transfers_db.execute_transfer(
                t1, world["source_user"], world["org_a"]
            )

        assert await _resource_orgs(world) == {world["org_a"]}
        assert await _status(t1) == "SOURCE_APPROVED"
        assert await AuditLog.prisma().count(where={"entityId": t1}) == 0
    finally:
        await StoreListing.prisma().delete_many(where={"agentGraphId": other_graph_id})
        await AgentGraph.prisma().delete_many(where={"id": other_graph_id})
