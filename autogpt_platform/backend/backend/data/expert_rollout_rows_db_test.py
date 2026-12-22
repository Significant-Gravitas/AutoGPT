"""An expert, an expert pod or a skill marketplace listing an older server
writes while this release rolls out carries no organization. The database
gives it its owner's personal organization, and an expert that organization's
default team, as data step 1 gave the rows already there (the trigger
migration 20261219125901_expert_and_listing_rows_take_an_organization
installs), so this release's code finds it where it finds those: Postgres,
the older server's insert as it writes it, and the code's own reads."""

import uuid
from collections.abc import AsyncIterator

import prisma.models
import pytest
import pytest_asyncio

from backend.api.features.experts import experts_db
from backend.api.features.orgs import db as orgs_db
from backend.api.features.store import skill_submission_db
from backend.data.db import prisma as db_client
from backend.data.profile import ensure_user_profile
from backend.data.user import get_or_create_user

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def person() -> AsyncIterator[str]:
    """Someone with their personal organization; it, and what the test made,
    go after it."""
    connected_here = not db_client.is_connected()
    if connected_here:
        await db_client.connect()
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"older-server-{uuid.uuid4().hex[:8]}@example.com",
            "name": "Older Server",
        }
    )
    try:
        yield user.id
    finally:
        try:
            await prisma.models.SkillListing.prisma().delete_many(
                where={"owningUserId": user.id}
            )
            await prisma.models.Expert.prisma().delete_many(
                where={"ownerUserId": user.id}
            )
            await prisma.models.Organization.prisma().delete_many(
                where={"Members": {"some": {"userId": user.id}}}
            )
            await prisma.models.User.prisma().delete_many(where={"id": user.id})
        finally:
            if connected_here and db_client.is_connected():
                await db_client.disconnect()


async def test_rows_an_older_server_writes_are_found_where_their_owner_looks(
    person: str,
):
    organization, team = await orgs_db.get_user_default_team(person)
    assert organization is not None and team is not None
    await ensure_user_profile(person)
    slug = f"older-server-{uuid.uuid4().hex[:8]}"

    # As an older server writes them: no organization, and no team.
    expert = await prisma.models.Expert.prisma().create(
        data={"ownerUserId": person, "name": "Raised", "role": "", "identity": "x"}
    )
    pod = await prisma.models.ExpertPod.prisma().create(
        data={"userId": person, "name": "Pod"}
    )
    listing = await prisma.models.SkillListing.prisma().create(
        data={"slug": slug, "owningUserId": person}
    )
    await prisma.models.SkillListingVersion.prisma().create(
        data={
            "skillListingId": listing.id,
            "name": "Listed",
            "description": "Sorts the inbox",
            "body": "Sort the inbox by sender.",
            "sourceSkillSlug": slug,
        }
    )

    roster = await experts_db.list_experts(person, organization_id=organization)
    pods = await experts_db.list_pods(person, organization_id=organization)
    submissions = await skill_submission_db.list_my_skill_submissions(
        person, organization_id=organization
    )
    assert {
        "expert's scope": (expert.organizationId, expert.teamId),
        "pod's organization": pod.organizationId,
        "listing's organization": listing.organizationId,
        "expert listed": expert.id in {listed.id for listed in roster},
        "expert owned": await experts_db.owns_private_active_expert(
            person, expert.id, organization_id=organization
        ),
        "pod listed": pod.id in {listed.id for listed in pods},
        "submission listed": slug in {listed.slug for listed in submissions},
    } == {
        "expert's scope": (organization, team),
        "pod's organization": organization,
        "listing's organization": organization,
        "expert listed": True,
        "expert owned": True,
        "pod listed": True,
        "submission listed": True,
    }


async def test_a_row_with_no_owner_or_its_own_organization_keeps_what_it_has(
    person: str,
):
    company = await orgs_db.create_org(
        "Older Server Co", f"older-server-{uuid.uuid4().hex[:12]}", person
    )
    name = f"older-server-{uuid.uuid4().hex[:8]}"
    try:
        # A roster template and a platform listing: no owner.
        template = await prisma.models.Expert.prisma().create(
            data={"isTemplate": True, "name": name, "role": "", "identity": "x"}
        )
        platform = await prisma.models.SkillListing.prisma().create(data={"slug": name})
        named = await prisma.models.ExpertPod.prisma().create(
            data={"userId": person, "name": "Named", "organizationId": company.id}
        )

        assert (
            (template.organizationId, template.teamId),
            platform.organizationId,
            named.organizationId,
        ) == ((None, None), None, company.id)
    finally:
        await prisma.models.Expert.prisma().delete_many(
            where={"name": name, "isTemplate": True}
        )
        await prisma.models.SkillListing.prisma().delete_many(where={"slug": name})
