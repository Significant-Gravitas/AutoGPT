"""An organization's picture, end to end: only ever one it uploaded.

Through the real app, its sign-in and organization checks. Whatever an owner
sends as the picture, and whatever an old row still holds, no member is handed
an address other than an uploaded picture of that organization's.
"""

import uuid
from collections.abc import AsyncIterator

import httpx
import prisma.models
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_optional_user_id, get_user_id
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from pydantic import BaseModel

from backend.api.features.store import media as store_media
from backend.api.rest_api import app
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
ELSEWHERE = [
    "https://outside.example/a.svg",
    "https://outside.example/a.png",
    "//outside.example/a.svg",
    "/\\outside.example/a.svg",
    "\\\\outside.example/a.svg",
    "/\t/outside.example/a.svg",
    # A host the app loads other pictures from, where anyone can keep a file.
    "https://storage.googleapis.com/anyones-bucket/a.svg",
    "data:image/svg+xml,<svg/>",
    "a.svg",
    "/api/orgs/{org}/avatar/../../../auth/user",
    "/api/orgs/{org}/avatar/..\\..\\a.png",
    "/api/orgs/someone-elses/avatar/a.png",
]


class Member(BaseModel):
    user_id: str
    email: str


class Org(BaseModel):
    id: str
    owner: Member
    colleague: Member


@pytest.fixture(scope="module", autouse=True)
def organizations_on():
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
        yield


@pytest.fixture(autouse=True)
def pictures_on_disk(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Uploads land in a folder of the test's own, as without a bucket."""
    monkeypatch.setattr(store_media, "get_local_media_root", lambda: str(tmp_path))
    monkeypatch.setattr(store_media, "org_avatar_bucket", lambda _config: None)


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
async def org(client: httpx.AsyncClient) -> AsyncIterator[Org]:
    members: list[Member] = []
    try:
        for name in ("owner", "colleague"):
            members.append(await _member(name))
        yield await _organization(client, *members)
    finally:
        await _clean_up(*members)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("address", ELSEWHERE)
async def test_an_address_the_owner_sends_reaches_no_member(
    client: httpx.AsyncClient, org: Org, address: str
):
    uploaded = await _upload(client, org)
    address = address.replace("{org}", org.id)

    sent = await _as(
        client,
        org.owner,
        "PATCH",
        f"/api/orgs/{org.id}",
        org,
        json={"name": "Renamed", "avatar_url": address},
    )

    assert sent.status_code == 422, sent.text
    unchanged = await _as(client, org.owner, "GET", f"/api/orgs/{org.id}", org)
    assert unchanged.json()["name"] == "Acme"
    assert await _shown_to_each(client, org) == {uploaded}


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("address", ELSEWHERE)
async def test_an_address_stored_before_reaches_no_member(
    client: httpx.AsyncClient, org: Org, address: str
):
    await prisma.models.Organization.prisma().update(
        where={"id": org.id}, data={"avatarUrl": address.replace("{org}", org.id)}
    )

    assert await _shown_to_each(client, org) == {None}


@pytest.mark.asyncio(loop_scope="session")
async def test_an_uploaded_picture_is_shown_and_loads_for_each_member(
    client: httpx.AsyncClient, org: Org
):
    uploaded = await _upload(client, org)

    assert await _shown_to_each(client, org) == {uploaded}
    for member in (org.owner, org.colleague):
        picture = await _as(client, member, "GET", uploaded, org)
        assert (picture.status_code, picture.content) == (200, PNG)

    renamed = await _as(
        client, org.owner, "PATCH", f"/api/orgs/{org.id}", org, json={"name": "New"}
    )
    assert renamed.status_code == 200, renamed.text
    assert (renamed.json()["name"], renamed.json()["avatar_url"]) == ("New", uploaded)


async def _shown_to_each(client: httpx.AsyncClient, org: Org) -> set[str | None]:
    """The organization's picture as every read the app opens with gives it to
    its owner and to a colleague."""
    shown = set()
    for member in (org.owner, org.colleague):
        opened = await _as(client, member, "GET", f"/api/orgs/{org.id}", org)
        assert opened.status_code == 200, opened.text
        listed = await _as(client, member, "GET", "/api/orgs", org)
        assert listed.status_code == 200, listed.text
        [in_list] = [row for row in listed.json() if row["id"] == org.id]
        shown |= {opened.json()["avatar_url"], in_list["avatar_url"]}
    return shown


async def _upload(client: httpx.AsyncClient, org: Org) -> str:
    answer = await _as(
        client,
        org.owner,
        "POST",
        f"/api/orgs/{org.id}/avatar",
        org,
        files={"file": ("logo.png", PNG, "image/png")},
    )
    assert answer.status_code == 200, answer.text
    stored = await prisma.models.Organization.prisma().find_unique_or_raise(
        where={"id": org.id}
    )
    uploaded = answer.json()["avatar_url"]
    assert uploaded and uploaded == stored.avatarUrl
    return uploaded


async def _organization(
    client: httpx.AsyncClient, owner: Member, colleague: Member
) -> Org:
    slug = f"acme-{uuid.uuid4().hex[:8]}"
    created = await _as(
        client, owner, "POST", "/api/orgs", json={"name": "Acme", "slug": slug}
    )
    assert created.status_code == 200, created.text
    org = Org(id=created.json()["id"], owner=owner, colleague=colleague)
    invited = await _as(
        client,
        owner,
        "POST",
        f"/api/orgs/{org.id}/invitations",
        org,
        json={"email": colleague.email},
    )
    assert invited.status_code == 200, invited.text
    accepted = await _as(
        client,
        colleague,
        "POST",
        f"/api/invitations/{invited.json()['token']}/accept",
    )
    assert accepted.status_code == 200, accepted.text
    return org


async def _as(
    client: httpx.AsyncClient,
    member: Member,
    method: str,
    url: str,
    org: Org | None = None,
    **kwargs,
) -> httpx.Response:
    payload = {"sub": member.user_id, "role": "user", "email": member.email}
    app.dependency_overrides[get_jwt_payload] = lambda: payload
    app.dependency_overrides[get_user_id] = lambda: member.user_id
    app.dependency_overrides[get_optional_user_id] = lambda: member.user_id
    headers = {"X-Org-Id": org.id} if org else {}
    return await client.request(method, url, headers=headers, **kwargs)


async def _member(name: str) -> Member:
    email = f"org-picture-{name}-{uuid.uuid4().hex[:8]}@example.com"
    user = await get_or_create_user({"sub": str(uuid.uuid4()), "email": email})
    return Member(user_id=user.id, email=email)


async def _clean_up(*members: Member) -> None:
    """The members, and every organization they belong to."""
    users = [member.user_id for member in members]
    memberships = await prisma.models.OrgMember.prisma().find_many(
        where={"userId": {"in": users}}
    )
    orgs = sorted({membership.orgId for membership in memberships})
    await prisma.models.User.prisma().delete_many(where={"id": {"in": users}})
    await prisma.models.Organization.prisma().delete_many(where={"id": {"in": orgs}})
