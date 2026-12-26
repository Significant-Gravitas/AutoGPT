"""A member who gave a workflow to their team and leaves the organization
leaves its marketplace listing with it: the listing, its versions and its
reviews stay, the organization's owner's now. End to end through the
removal, against Postgres.

Lives outside ``orgs/``, whose conftest stubs out the ``server`` fixture these
tests need for Postgres."""

import uuid
from unittest.mock import AsyncMock

import prisma.models
import pytest
from prisma.enums import OwnerType, SubmissionStatus

from backend.api.features.member_removal_busy_db_test import (
    _shared_organization,
    people,
)
from backend.api.features.orgs import db as orgs_db
from backend.api.features.orgs.member_removal import remove_org_member

__all__ = ["people"]

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.usefixtures("server"),
]


async def _listed_workflow(
    member: str, owner: str, org: str, team: str
) -> tuple[str, str, str]:
    """A workflow the member made and gave to the team, with the listing they
    published, an approved version and the owner's review of it:
    (workflow, listing, review)."""
    graph = await prisma.models.AgentGraph.prisma().create(
        data={
            "id": str(uuid.uuid4()),
            "version": 1,
            "name": "Weekly digest",
            "userId": None,
            "createdByUserId": member,
            "ownerType": OwnerType.TEAM,
            "organizationId": org,
            "teamId": team,
        }
    )
    listing = await prisma.models.StoreListing.prisma().create(
        data={
            "slug": f"weekly-digest-{uuid.uuid4().hex[:8]}",
            "agentGraphId": graph.id,
            "owningUserId": member,
            "owningOrgId": org,
        }
    )
    version = await prisma.models.StoreListingVersion.prisma().create(
        data={
            "storeListingId": listing.id,
            "version": 1,
            "agentGraphId": graph.id,
            "agentGraphVersion": 1,
            "name": "Weekly digest",
            "subHeading": "",
            "description": "",
            "imageUrls": [],
            "categories": [],
            "submissionStatus": SubmissionStatus.APPROVED,
            "organizationId": org,
            "teamId": team,
        }
    )
    review = await prisma.models.StoreListingReview.prisma().create(
        data={"storeListingVersionId": version.id, "reviewByUserId": owner, "score": 5}
    )
    return graph.id, listing.id, review.id


async def test_a_listing_of_a_workflow_given_to_the_team_stays_with_it(
    people: list[str], monkeypatch: pytest.MonkeyPatch
):
    org, team, owner, member = await _shared_organization(people)
    monkeypatch.setattr(orgs_db, "assert_no_owned_schedules", AsyncMock())
    given, listing, review = await _listed_workflow(member, owner, org, team)
    try:
        await remove_org_member(org, member, owner)

        kept = await prisma.models.StoreListing.prisma().find_unique(
            where={"id": listing}
        )
        assert kept is not None and (kept.owningUserId, kept.agentGraphId) == (
            owner,
            given,
        )
        assert (
            await prisma.models.StoreListingVersion.prisma().count(
                where={"storeListingId": listing}
            )
            == 1
        )
        assert await prisma.models.StoreListingReview.prisma().find_unique(
            where={"id": review}
        )
        assert await prisma.models.AgentGraph.prisma().find_first(where={"id": given})
    finally:
        # Its versions and reviews go with it; the workflow holds the team.
        await prisma.models.StoreListing.prisma().delete_many(where={"id": listing})
        await prisma.models.AgentGraph.prisma().delete_many(where={"id": given})
