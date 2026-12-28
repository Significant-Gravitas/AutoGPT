"""The start-up org bootstrap against the real schema and its triggers.

Every workflow, listing and listing version carries an organization since
#16963, so of the bootstrap's listing steps only the last still finds work: a
listing version left at its organization's home takes its workflow's team.
The bootstrap's steps update every such row in the database, so each test
runs it inside a transaction, reads where its own rows landed through that
transaction, and rolls everything back.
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

from backend.api.features.orgs.db import create_org
from backend.data import org_migration
from backend.data.db import prisma, transaction
from backend.data.org_migration import run_migration

STEPS_NOT_UNDER_TEST = (
    "create_orgs_for_existing_users",
    "migrate_org_balances",
    "migrate_credit_transactions",
    "create_store_listing_aliases",
    "migrate_credentials_to_table",
)


class Company(BaseModel):
    """A seller and the team organization they made, with its default team."""

    seller: str
    org: str
    team: str


class Listing(BaseModel):
    """A workflow, its marketplace listing and one version of it."""

    graph: str
    listing: str
    version: str


class Placement(BaseModel):
    graph: tuple[str, str | None]
    version: tuple[str, str | None]
    later_steps_ran: bool


class _RolledBack(Exception):
    """Undoes every write the bootstrap made inside the test's transaction."""


@pytest_asyncio.fixture(loop_scope="session")
async def company() -> AsyncIterator[Company]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    seller = f"bootstrap-{uuid.uuid4().hex[:8]}"
    org_id = ""
    try:
        await prisma.user.create(data={"id": seller, "email": f"{seller}@example.com"})
        await prisma.profile.create(
            data={
                "userId": seller,
                "name": "Seller",
                "username": f"seller-{uuid.uuid4().hex[:8]}",
                "description": "",
                "links": [],
            }
        )
        org = await create_org("Bootstrap", f"bootstrap-{uuid.uuid4().hex[:8]}", seller)
        org_id = org.id
        team = await prisma.team.find_first_or_raise(
            where={"orgId": org.id, "isDefault": True}
        )
        yield Company(seller=seller, org=org.id, team=team.id)
    finally:
        await prisma.storelisting.delete_many(where={"owningUserId": seller})
        await prisma.agentgraph.delete_many(where={"organizationId": org_id})
        await prisma.profile.delete_many(where={"userId": seller})
        await prisma.user.delete_many(where={"id": seller})
        await prisma.organization.delete_many(where={"id": org_id})
        if connected_here and prisma.is_connected():
            await prisma.disconnect()


@pytest.mark.asyncio(loop_scope="session")
async def test_a_listing_version_at_its_orgs_home_takes_its_workflows_team(
    company: Company, mocker: MockerFixture
):
    rows = await _listing(company, workflow_team=company.team)

    placement = await _bootstrap(mocker, rows)

    assert placement == Placement(
        graph=(company.org, company.team),
        version=(company.org, company.team),
        later_steps_ran=True,
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_version_whose_workflow_is_at_the_home_stays_there_and_the_rest_runs(
    company: Company, mocker: MockerFixture
):
    rows = await _listing(company, workflow_team=None)

    placement = await _bootstrap(mocker, rows)

    assert placement == Placement(
        graph=(company.org, None),
        version=(company.org, None),
        later_steps_ran=True,
    )


async def _bootstrap(mocker: MockerFixture, rows: Listing) -> Placement:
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


async def _placement(tx: Prisma, rows: Listing, later_steps_ran: bool) -> Placement:
    graph = await tx.agentgraph.find_unique_or_raise(
        where={"graphVersionId": {"id": rows.graph, "version": 1}}
    )
    version = await tx.storelistingversion.find_unique_or_raise(
        where={"id": rows.version}
    )
    return Placement(
        graph=(graph.organizationId, graph.teamId),
        version=(version.organizationId, version.teamId),
        later_steps_ran=later_steps_ran,
    )


async def _listing(company: Company, workflow_team: str | None) -> Listing:
    """A workflow of the company's in *workflow_team* (None: at its home), its
    listing, and a version of it at the company's home, as rows from before
    organizations were placed. The version's guard
    (20261222120202_tenancy_guards) refuses one whose team isn't its
    workflow's, so it is off for the version's insert, in its transaction."""
    graph = await prisma.agentgraph.create(
        data={
            "id": str(uuid.uuid4()),
            "version": 1,
            "name": "Briefing",
            "userId": company.seller,
            "organizationId": company.org,
            "teamId": workflow_team,
        }
    )
    listing = await prisma.storelisting.create(
        data={
            "slug": f"briefing-{uuid.uuid4().hex[:8]}",
            "agentGraphId": graph.id,
            "owningUserId": company.seller,
            "owningOrgId": company.org,
        }
    )
    async with prisma.tx() as tx:
        await tx.execute_raw(
            'ALTER TABLE "StoreListingVersion" '
            "DISABLE TRIGGER enforce_listing_version_tenancy"
        )
        version = await tx.storelistingversion.create(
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
                "organizationId": company.org,
            }
        )
        await tx.execute_raw(
            'ALTER TABLE "StoreListingVersion" '
            "ENABLE TRIGGER enforce_listing_version_tenancy"
        )
    return Listing(graph=graph.id, listing=listing.id, version=version.id)
