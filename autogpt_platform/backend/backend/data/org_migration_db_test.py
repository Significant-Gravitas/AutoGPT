"""The start-up org bootstrap against the real schema and its triggers.

The bootstrap's steps update every unassigned row in the database, so each
test runs it inside a transaction, reads where its own rows landed through
that transaction, and rolls everything back.
"""

import uuid
from collections.abc import AsyncIterator
from datetime import timedelta
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from prisma import Prisma
from prisma.enums import SubmissionStatus
from pydantic import BaseModel
from pytest_mock import MockerFixture

from backend.data import org_migration
from backend.data.db import prisma, transaction
from backend.data.org_migration import create_personal_org, run_migration

STEPS_NOT_UNDER_TEST = (
    "create_orgs_for_existing_users",
    "migrate_org_balances",
    "migrate_credit_transactions",
    "create_store_listing_aliases",
    "migrate_credentials_to_table",
)


class Person(BaseModel):
    user: str
    org: str
    team: str


class PreOrgsListing(BaseModel):
    """A workflow, its marketplace listing and one listing version, all made
    before organizations existed, so none of them has an org yet."""

    graph: str
    listing: str
    version: str


class Placement(BaseModel):
    graph: tuple[str | None, str | None]
    listing: str | None
    version: tuple[str | None, str | None]
    later_steps_ran: bool


class _RolledBack(Exception):
    """Undoes every write the bootstrap made inside the test's transaction."""


@pytest_asyncio.fixture(loop_scope="session")
async def db() -> AsyncIterator[None]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    try:
        yield
    finally:
        if connected_here and prisma.is_connected():
            await prisma.disconnect()


@pytest.mark.asyncio(loop_scope="session")
async def test_a_pre_orgs_listing_and_its_version_take_their_workflows_org(
    db: None, mocker: MockerFixture
):
    made: list[str] = []
    try:
        seller = await _person(made)
        rows = await _pre_orgs_listing(seller=seller.user, workflow_owner=seller.user)

        placement = await _bootstrap(mocker, rows)

        assert placement == Placement(
            graph=(seller.org, seller.team),
            listing=seller.org,
            version=(seller.org, seller.team),
            later_steps_ran=True,
        )
    finally:
        await _forget(made)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_listing_whose_workflow_is_in_another_org_is_left_and_the_rest_runs(
    db: None, mocker: MockerFixture
):
    made: list[str] = []
    try:
        seller, workflow_owner = await _person(made), await _person(made)
        rows = await _pre_orgs_listing(
            seller=seller.user, workflow_owner=workflow_owner.user
        )

        placement = await _bootstrap(mocker, rows)

        assert placement == Placement(
            graph=(workflow_owner.org, workflow_owner.team),
            listing=None,
            version=(None, None),
            later_steps_ran=True,
        )
    finally:
        await _forget(made)


async def _bootstrap(mocker: MockerFixture, rows: PreOrgsListing) -> Placement:
    """Run ``run_migration`` in a transaction, read where *rows* landed, and
    roll the whole run back."""
    steps = {
        name: mocker.patch.object(org_migration, name, AsyncMock(return_value=0))
        for name in STEPS_NOT_UNDER_TEST
    }
    redis = AsyncMock()
    redis.set = AsyncMock(return_value=True)
    redis.execute_command = AsyncMock(return_value=1)
    mocker.patch(
        "backend.data.redis_client.get_redis_async",
        AsyncMock(return_value=redis),
    )
    placements: list[Placement] = []
    with pytest.raises(_RolledBack):
        async with transaction(timeout=timedelta(seconds=120)) as tx:
            mocker.patch.object(org_migration, "prisma", tx)
            await run_migration()
            placements.append(
                await _placement(
                    tx,
                    rows,
                    later_steps_ran=all(
                        steps[name].await_count == 1
                        for name in (
                            "create_store_listing_aliases",
                            "migrate_credentials_to_table",
                        )
                    ),
                )
            )
            raise _RolledBack
    return placements[0]


async def _placement(
    tx: Prisma, rows: PreOrgsListing, later_steps_ran: bool
) -> Placement:
    graph = await tx.agentgraph.find_unique_or_raise(
        where={"graphVersionId": {"id": rows.graph, "version": 1}}
    )
    listing = await tx.storelisting.find_unique_or_raise(where={"id": rows.listing})
    version = await tx.storelistingversion.find_unique_or_raise(
        where={"id": rows.version}
    )
    return Placement(
        graph=(graph.organizationId, graph.teamId),
        listing=listing.owningOrgId,
        version=(version.organizationId, version.teamId),
        later_steps_ran=later_steps_ran,
    )


async def _person(made: list[str]) -> Person:
    """A user with their personal org, recorded in *made* before anything is
    written, so the test's cleanup finds whatever got created."""
    user = f"bootstrap-{uuid.uuid4().hex[:8]}"
    made.append(user)
    await prisma.user.create(data={"id": user, "email": f"{user}@example.com"})
    org = await create_personal_org(user, user, user)
    team = await prisma.team.find_first_or_raise(
        where={"orgId": org.id, "isDefault": True}
    )
    return Person(user=user, org=org.id, team=team.id)


async def _pre_orgs_listing(seller: str, workflow_owner: str) -> PreOrgsListing:
    await prisma.profile.create(
        data={
            "userId": seller,
            "name": "Seller",
            "username": f"seller-{uuid.uuid4().hex[:8]}",
            "description": "",
            "links": [],
        }
    )
    graph = await prisma.agentgraph.create(
        data={
            "id": str(uuid.uuid4()),
            "version": 1,
            "name": "Briefing",
            "userId": workflow_owner,
        }
    )
    listing = await prisma.storelisting.create(
        data={
            "slug": f"briefing-{uuid.uuid4().hex[:8]}",
            "agentGraphId": graph.id,
            "owningUserId": seller,
        }
    )
    version = await prisma.storelistingversion.create(
        data={
            "storeListingId": listing.id,
            "version": 1,
            "agentGraphId": graph.id,
            "agentGraphVersion": 1,
            "name": "Briefing",
            "subHeading": "",
            "description": "",
            "imageUrls": [],
            "categories": [],
            "submissionStatus": SubmissionStatus.PENDING,
        }
    )
    return PreOrgsListing(graph=graph.id, listing=listing.id, version=version.id)


async def _forget(users: list[str]) -> None:
    await prisma.storelisting.delete_many(where={"owningUserId": {"in": users}})
    await prisma.profile.delete_many(where={"userId": {"in": users}})
    await prisma.agentgraph.delete_many(where={"userId": {"in": users}})
    await prisma.user.delete_many(where={"id": {"in": users}})
    await prisma.organization.delete_many(
        where={"isPersonal": True, "bootstrapUserId": {"in": users}}
    )
