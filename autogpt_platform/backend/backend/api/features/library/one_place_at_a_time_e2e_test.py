"""A person's library in several places, end to end: whichever is open shows its own.

Through the real app and its sign-in, organization and team checks. Dana adds
one marketplace workflow to their personal library and to two teams of an
organization, and favorites each. Those are three entries, each Dana's own, so
nothing but the place tells them apart. With one place open, no way of reading
the library may show an entry of another: the list, Favorites, one entry by
its id, or several by theirs, which the page never lists but a link, a
bookmark or a stale tab still names.
"""

import uuid
from collections.abc import AsyncIterator

import httpx
import prisma.models
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_optional_user_id, get_user_id
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from prisma.enums import SubmissionStatus
from pydantic import BaseModel

from backend.api.model import CreateGraph
from backend.api.rest_api import app
from backend.data.user import get_or_create_user
from backend.usecases.sample import create_test_graph
from backend.util.test import SpinTestServer


class Member(BaseModel):
    user_id: str
    email: str


class Place(BaseModel):
    """Somewhere Dana works, as the app names it on every request, and what
    Dana's library has there."""

    org_id: str
    team_id: str | None = None
    entry_id: str = ""

    def headers(self) -> dict[str, str]:
        return {"X-Org-Id": self.org_id, "X-Team-Id": self.team_id or ""}


class World(BaseModel):
    dana: Member
    owner: Member
    outsider: Member
    places: dict[str, Place]

    def entry_ids(self) -> set[str]:
        return {place.entry_id for place in self.places.values()}


class Shown(BaseModel):
    """The entries each way of reading the library answered with, of those
    asked for by id or among all it returned."""

    listed: set[str]
    listed_total: int
    favorites: set[str]
    favorites_total: int
    opened: set[str]
    together: set[str]


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest_asyncio.fixture(loop_scope="session")
async def client(server: SpinTestServer) -> AsyncIterator[httpx.AsyncClient]:
    # Restored, not cleared: the session's SpinTestServer keeps its own
    # get_user_id override on this app.
    previous = dict(app.dependency_overrides)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
    app.dependency_overrides.update(previous)


@pytest_asyncio.fixture(loop_scope="session")
async def world(client: httpx.AsyncClient) -> AsyncIterator[World]:
    creator, owner, dana = [await _member(n) for n in ("creator", "owner", "dana")]
    try:
        yield await _dana_everywhere(client, creator, owner, dana)
    finally:
        await _clean_up(creator, owner, dana)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("open_place", ["personal", "sales", "research"])
async def test_the_open_place_shows_its_own_entry_and_no_other(
    client: httpx.AsyncClient, world: World, open_place: str
):
    place = world.places[open_place]

    shown = await _shown(client, world.dana, place, world.entry_ids())

    own = {place.entry_id}
    assert shown == Shown(
        listed=own,
        listed_total=1,
        favorites=own,
        favorites_total=1,
        opened=own,
        together=own,
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_an_organization_open_with_no_team_shows_only_that_organizations(
    client: httpx.AsyncClient, world: World
):
    """Both of Dana's teams there, and nothing personal."""
    sales, research = world.places["sales"], world.places["research"]
    acme = Place(org_id=sales.org_id)

    shown = await _shown(client, world.dana, acme, world.entry_ids())

    theirs = {sales.entry_id, research.entry_id}
    assert (shown.listed, shown.opened, shown.together) == (theirs, theirs, theirs)
    assert shown.listed_total == 2
    assert world.places["personal"].entry_id not in shown.favorites


@pytest.mark.asyncio(loop_scope="session")
async def test_a_colleague_in_the_same_team_is_never_shown_danas_entries(
    client: httpx.AsyncClient, world: World
):
    sales = world.places["sales"]

    asked = await _together(client, world.owner, sales, world.entry_ids())

    assert asked == set()


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("path", ["", "/favorites", "/{entry}", "/batch?ids={entry}"])
async def test_naming_a_team_one_is_not_in_is_refused(
    client: httpx.AsyncClient, world: World, path: str
):
    sales = world.places["sales"]
    url = "/api/library/agents" + path.format(entry=sales.entry_id)

    refused = await _as(client, world.outsider, "GET", url, headers=sales.headers())
    assert refused.status_code == 403, refused.text

    allowed = await _as(client, world.dana, "GET", url, headers=sales.headers())
    assert allowed.status_code == 200, allowed.text
    assert sales.entry_id in allowed.text


async def _shown(
    client: httpx.AsyncClient, member: Member, place: Place, entry_ids: set[str]
) -> Shown:
    async def page(path: str) -> tuple[set[str], int]:
        answer = await _as(client, member, "GET", path, headers=place.headers())
        assert answer.status_code == 200, answer.text
        body = answer.json()
        return (
            {entry["id"] for entry in body["agents"]},
            body["pagination"]["total_items"],
        )

    opened = set()
    for entry_id in entry_ids:
        answer = await _as(
            client,
            member,
            "GET",
            f"/api/library/agents/{entry_id}",
            headers=place.headers(),
        )
        assert answer.status_code in (200, 404), answer.text
        if answer.is_success:
            opened.add(answer.json()["id"])
    listed, listed_total = await page("/api/library/agents")
    favorites, favorites_total = await page("/api/library/agents/favorites")
    return Shown(
        listed=listed,
        listed_total=listed_total,
        favorites=favorites,
        favorites_total=favorites_total,
        opened=opened,
        together=await _together(client, member, place, entry_ids),
    )


async def _together(
    client: httpx.AsyncClient, member: Member, place: Place, entry_ids: set[str]
) -> set[str]:
    """What asking for them all at once answers, as an expert's page does."""
    answer = await _as(
        client,
        member,
        "GET",
        "/api/library/agents/batch",
        params={"ids": sorted(entry_ids)},
        headers=place.headers(),
    )
    assert answer.status_code == 200, answer.text
    return {entry["id"] for entry in answer.json()}


async def _dana_everywhere(
    client: httpx.AsyncClient, creator: Member, owner: Member, dana: Member
) -> World:
    listing_version_id = await _listed_workflow(client, creator)
    slug = f"acme-{uuid.uuid4().hex[:8]}"
    org_id = await _made(
        client, owner, "/api/orgs", {"name": "Acme", "slug": slug}, None
    )
    acme = Place(org_id=org_id)
    await _joins(client, owner, dana, acme)
    places = {"personal": Place(org_id=await _personal_org(dana))}
    for name in ("sales", "research"):
        teams = f"/api/orgs/{org_id}/workspaces"
        team_id = await _made(client, owner, teams, {"name": name}, acme)
        await _made(
            client, owner, f"{teams}/{team_id}/members", {"user_id": dana.user_id}, acme
        )
        places[name] = Place(org_id=org_id, team_id=team_id)
    # The personal one first, so with it open the others are the newest.
    for place in places.values():
        added = {"store_listing_version_id": listing_version_id}
        place.entry_id = await _made(client, dana, "/api/library/agents", added, place)
        favorited = await _as(
            client,
            dana,
            "PATCH",
            f"/api/library/agents/{place.entry_id}",
            json={"is_favorite": True},
            headers=place.headers(),
        )
        assert favorited.status_code == 200, favorited.text
    world = World(dana=dana, owner=owner, outsider=creator, places=places)
    assert len(world.entry_ids()) == 3
    return world


async def _joins(
    client: httpx.AsyncClient, owner: Member, invitee: Member, org: Place
) -> None:
    invited = await _as(
        client,
        owner,
        "POST",
        f"/api/orgs/{org.org_id}/invitations",
        json={"email": invitee.email},
        headers=org.headers(),
    )
    assert invited.status_code == 200, invited.text
    accepted = await _as(
        client, invitee, "POST", f"/api/invitations/{invited.json()['token']}/accept"
    )
    assert accepted.status_code == 200, accepted.text


async def _made(
    client: httpx.AsyncClient,
    member: Member,
    path: str,
    body: dict[str, str],
    place: Place | None,
) -> str:
    """The id of what *member* created, "" where the answer names none."""
    answer = await _as(
        client,
        member,
        "POST",
        path,
        json=body,
        headers=place.headers() if place else {},
    )
    assert answer.is_success, answer.text
    return answer.json().get("id", "")


async def _listed_workflow(client: httpx.AsyncClient, creator: Member) -> str:
    """A workflow of the creator's on the marketplace. Only the review that
    would approve it is skipped."""
    graph = CreateGraph(graph=create_test_graph()).model_dump(mode="json")
    saved = await _as(client, creator, "POST", "/api/graphs", json=graph)
    assert saved.status_code == 200, saved.text
    suffix = uuid.uuid4().hex[:8]
    org_id = await _personal_org(creator)
    listing = await prisma.models.StoreListing.prisma().create(
        data={
            "slug": f"weekly-notes-{suffix}",
            "agentGraphId": saved.json()["id"],
            "owningUserId": creator.user_id,
            "owningOrgId": org_id,
            "hasApprovedVersion": True,
        }
    )
    version = await prisma.models.StoreListingVersion.prisma().create(
        data={
            "storeListingId": listing.id,
            "organizationId": org_id,
            "version": 1,
            "agentGraphId": saved.json()["id"],
            "agentGraphVersion": saved.json()["version"],
            "name": "Weekly notes",
            "subHeading": "",
            "description": "",
            "imageUrls": [],
            "categories": [],
            "submissionStatus": SubmissionStatus.APPROVED,
        }
    )
    await prisma.models.StoreListing.prisma().update(
        where={"id": listing.id}, data={"activeVersionId": version.id}
    )
    return version.id


async def _as(
    client: httpx.AsyncClient, member: Member, method: str, url: str, **kwargs
) -> httpx.Response:
    payload = {"sub": member.user_id, "role": "user", "email": member.email}
    app.dependency_overrides[get_jwt_payload] = lambda: payload
    app.dependency_overrides[get_user_id] = lambda: member.user_id
    app.dependency_overrides[get_optional_user_id] = lambda: member.user_id
    return await client.request(method, url, **kwargs)


async def _member(name: str) -> Member:
    email = f"one-place-{name}-{uuid.uuid4().hex[:8]}@example.com"
    user = await get_or_create_user({"sub": str(uuid.uuid4()), "email": email})
    return Member(user_id=user.id, email=email)


async def _personal_org(member: Member) -> str:
    org = await prisma.models.Organization.prisma().find_first_or_raise(
        where={"bootstrapUserId": member.user_id, "isPersonal": True}
    )
    return org.id


async def _clean_up(*members: Member) -> None:
    """The members, and every organization they belong to."""
    users = [member.user_id for member in members]
    memberships = await prisma.models.OrgMember.prisma().find_many(
        where={"userId": {"in": users}}
    )
    orgs = sorted({membership.orgId for membership in memberships})
    await prisma.models.LibraryAgent.prisma().delete_many(
        where={"organizationId": {"in": orgs}}
    )
    await prisma.models.StoreListingVersion.prisma().delete_many(
        where={"organizationId": {"in": orgs}}
    )
    await prisma.models.StoreListing.prisma().delete_many(
        where={"owningOrgId": {"in": orgs}}
    )
    await prisma.models.User.prisma().delete_many(where={"id": {"in": users}})
    await prisma.models.AgentGraph.prisma().delete_many(
        where={"organizationId": {"in": orgs}}
    )
    await prisma.models.Organization.prisma().delete_many(where={"id": {"in": orgs}})
