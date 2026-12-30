"""Where an uploaded file lands, and which files the Files page lists, end to
end through the real app.

A file belongs where its request acts: an upload naming a team organization is
kept there, never in the person's own organization, and one naming a workspace
they aren't in is refused. The app works at an organization's home, so the
Files page asks for the files of every team the person is in beside the home's
(``include_team_files``), as the chat list does. They are always the person's
own files: a teammate's never show, nor do those of a team they left, or of
another organization.
"""

import uuid
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from prisma.models import UserWorkspaceFile
from pydantic import BaseModel

from backend.api.request_path.conftest import Account, Accounts
from backend.data.db import prisma
from backend.data.workspace import get_or_create_workspace
from backend.util.workspace_storage import LocalWorkspaceStorage

pytestmark = pytest.mark.asyncio(loop_scope="session")


class Place(BaseModel):
    """The team organization *member* works in: General, Alpha, which they are
    in, and Beta, which only its owner is in."""

    owner: Account
    member: Account
    org_id: str
    general: str
    alpha: str
    beta: str

    def at_home(self, person: Account) -> dict[str, str]:
        """What the web app sends: the organization, and no team."""
        return {**person.signed_in(), "X-Org-Id": self.org_id}

    def in_team(self, person: Account, team_id: str) -> dict[str, str]:
        return person.headers(self.org_id, team_id)


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest.fixture(autouse=True)
def files_kept_here(mocker, tmp_path: Path) -> None:
    storage = LocalWorkspaceStorage(str(tmp_path))
    for where in (
        "backend.util.workspace.get_workspace_storage",
        "backend.api.features.workspace.routes.get_workspace_storage",
    ):
        mocker.patch(where, return_value=storage)
    mocker.patch("backend.util.workspace.scan_content_safe", AsyncMock())


@pytest_asyncio.fixture(loop_scope="session")
async def place(accounts: Accounts) -> Place:
    owner, member = await accounts.personal(), await accounts.personal()
    org_id, general = await accounts.team_org(owner)
    await accounts.join(member, org_id, general)
    alpha = await accounts.team(org_id, owner)
    await _join(member, alpha)
    return Place(
        owner=owner,
        member=member,
        org_id=org_id,
        general=general,
        alpha=alpha,
        beta=await accounts.team(org_id, owner),
    )


async def test_an_upload_lands_in_the_organization_it_names(
    api: httpx.AsyncClient, place: Place
):
    uploaded = await _upload(api, place.at_home(place.member))

    assert uploaded.status_code == 200, uploaded.text
    stored = await UserWorkspaceFile.prisma().find_unique_or_raise(
        where={"id": uploaded.json()["file_id"]}
    )
    assert (stored.organizationId, stored.teamId) == (place.org_id, None)
    assert await _listed(api, place.at_home(place.member)) == {"note.txt"}
    assert await _listed(api, place.member.headers()) == set()


async def test_an_upload_naming_a_workspace_they_are_not_in_is_refused(
    api: httpx.AsyncClient, accounts: Accounts, place: Place
):
    outsider = await accounts.personal()

    answers = [
        await _upload(api, headers)
        for headers in (
            place.at_home(outsider),
            place.in_team(outsider, place.alpha),
            place.in_team(place.member, place.beta),
        )
    ]

    assert [answer.status_code for answer in answers] == [403, 403, 403]
    for person in (outsider, place.member):
        workspace = await get_or_create_workspace(person.user_id)
        assert not await UserWorkspaceFile.prisma().count(
            where={"workspaceId": workspace.id}
        )


async def test_the_files_page_lists_ones_files_in_every_team_they_are_in(
    api: httpx.AsyncClient, accounts: Accounts, place: Place
):
    member, owner = place.member, place.owner
    other_org, other_team = await accounts.team_org(owner)
    await accounts.join(member, other_org, other_team)
    await _keep(member, "home.txt", place.org_id, None)
    await _keep(member, "general.txt", place.org_id, place.general)
    await _keep(member, "alpha.txt", place.org_id, place.alpha)
    await _join(member, place.beta)
    await _keep(member, "beta.txt", place.org_id, place.beta)
    await _leave(member, place.beta)
    await _keep(member, "elsewhere.txt", other_org, other_team)
    await _keep(member, "personal.txt", member.org_id, member.team_id)
    await _keep(owner, "owners.txt", place.org_id, place.alpha)

    at_home = place.at_home(member)

    assert await _listed(api, at_home, include_team_files=True) == {
        "home.txt",
        "general.txt",
        "alpha.txt",
    }
    # Only the home's for a caller that doesn't ask, such as a chat's picker.
    assert await _listed(api, at_home) == {"home.txt"}
    # Naming a team, they get that team's.
    assert await _listed(
        api, place.in_team(member, place.alpha), include_team_files=True
    ) == {"alpha.txt"}
    usage = await api.get("/api/workspace/storage/usage", headers=at_home)
    assert (usage.json()["file_count"], usage.json()["used_bytes"]) == (3, 15)


async def test_a_team_they_leave_takes_its_files_off_the_page(
    api: httpx.AsyncClient, place: Place
):
    await _keep(place.member, "alpha.txt", place.org_id, place.alpha)
    at_home = place.at_home(place.member)
    before = await _listed(api, at_home, include_team_files=True)

    await _leave(place.member, place.alpha)

    assert before == {"alpha.txt"}
    assert await _listed(api, at_home, include_team_files=True) == set()


async def test_someone_outside_the_organization_lists_nothing_there(
    api: httpx.AsyncClient, accounts: Accounts, place: Place
):
    outsider = await accounts.personal()

    answer = await api.get(
        "/api/workspace/files",
        params={"include_team_files": True},
        headers=place.at_home(outsider),
    )

    assert answer.status_code == 403, answer.text


async def test_a_listed_team_file_links_to_its_chat_and_shows_outside_folders(
    api: httpx.AsyncClient, place: Place
):
    """The page lists the home's folders only, so a team's filed file shows
    at the root rather than nowhere; one filed in a home folder doesn't."""
    member = place.member
    chat = await prisma.chatsession.create(
        data={
            "userId": member.user_id,
            "title": "Weekly brief",
            "organizationId": place.org_id,
            "teamId": place.alpha,
        }
    )
    await _keep(
        member,
        "chat.txt",
        place.org_id,
        place.alpha,
        path=f"/sessions/{chat.id}/chat.txt",
    )
    await _keep(member, "filed.txt", place.org_id, place.alpha, folder="Alpha's")
    await _keep(member, "home-filed.txt", place.org_id, None, folder="Home's")

    answer = await api.get(
        "/api/workspace/files",
        params={"include_team_files": True, "root_only": True},
        headers=place.at_home(member),
    )

    files = {file["name"]: file for file in answer.json()["files"]}
    assert set(files) == {"chat.txt", "filed.txt"}
    assert (
        files["chat.txt"]["session_id"],
        files["chat.txt"]["session_title"],
        files["chat.txt"]["team_id"],
    ) == (chat.id, "Weekly brief", place.alpha)


async def test_a_link_opens_ones_own_file_from_any_workspace_they_are_in(
    api: httpx.AsyncClient, place: Place
):
    """A workflow's output links a file by its ID alone, so the app names the
    workflow's workspace for a file that may have come from another."""
    member = place.member
    asking = {
        "personal": member.headers(),
        "home": place.at_home(member),
        "alpha": place.in_team(member, place.alpha),
    }
    kept_in = {
        there: (await _upload(api, headers, f"{there}.txt")).json()["file_id"]
        for there, headers in asking.items()
    }

    opened = {
        (here, there): (await _open(api, file_id, headers)).status_code
        for here, headers in asking.items()
        for there, file_id in kept_in.items()
    }

    assert opened == {(here, there): 200 for here in asking for there in kept_in}


async def test_a_link_opens_no_file_they_could_not_open_where_it_is(
    api: httpx.AsyncClient,
    accounts: Accounts,
    place: Place,
    monkeypatch: pytest.MonkeyPatch,
):
    member, owner = place.member, place.owner
    outsider = await accounts.personal()
    alpha, home, personal = [
        (await _upload(api, headers, name)).json()["file_id"]
        for name, headers in (
            ("alpha.txt", place.in_team(member, place.alpha)),
            ("home.txt", place.at_home(member)),
            ("personal.txt", member.headers()),
        )
    ]

    # Files are private: neither the organization's owner, in the same team,
    # nor an outsider opens the member's.
    for file_id in (alpha, home, personal):
        for headers in (
            place.in_team(owner, place.alpha),
            place.at_home(owner),
            owner.headers(),
            outsider.headers(),
        ):
            assert (await _open(api, file_id, headers)).status_code == 404

    # With organizations off for the account, only its personal files.
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "false")
    assert [
        (await _open(api, file_id, member.headers())).status_code
        for file_id in (alpha, home, personal)
    ] == [404, 404, 200]
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")

    # Out of the team, its files no longer open; out of the organization, none
    # of its do.
    await _leave(member, place.alpha)
    assert (await _open(api, alpha, member.headers())).status_code == 404
    assert (await _open(api, home, member.headers())).status_code == 200
    await prisma.orgmember.update_many(
        where={"orgId": place.org_id, "userId": member.user_id},
        data={"status": "SUSPENDED"},
    )
    assert (await _open(api, home, member.headers())).status_code == 404


async def _open(
    api: httpx.AsyncClient, file_id: str, headers: dict[str, str]
) -> httpx.Response:
    return await api.get(f"/api/workspace/files/{file_id}/download", headers=headers)


async def _join(person: Account, team_id: str) -> None:
    await prisma.teammember.create(
        data={"teamId": team_id, "userId": person.user_id, "status": "ACTIVE"}
    )


async def _leave(person: Account, team_id: str) -> None:
    await prisma.teammember.update(
        where={"teamId_userId": {"teamId": team_id, "userId": person.user_id}},
        data={"status": "SUSPENDED"},
    )


async def _upload(
    api: httpx.AsyncClient, headers: dict[str, str], name: str = "note.txt"
) -> httpx.Response:
    return await api.post(
        "/api/workspace/files/upload",
        files={"file": (name, b"hello", "text/plain")},
        headers=headers,
    )


async def _listed(
    api: httpx.AsyncClient, headers: dict[str, str], **params: bool
) -> set[str]:
    answer = await api.get("/api/workspace/files", params=params, headers=headers)
    assert answer.status_code == 200, answer.text
    return {file["name"] for file in answer.json()["files"]}


async def _keep(
    person: Account,
    name: str,
    org_id: str,
    team_id: str | None,
    *,
    path: str | None = None,
    folder: str | None = None,
) -> None:
    """A file of *person*'s in *team_id*, five bytes long."""
    workspace = await get_or_create_workspace(person.user_id)
    scope = {
        "workspaceId": workspace.id,
        "organizationId": org_id,
        "teamId": team_id,
        "scopeKey": f"{org_id}:{team_id or '__org__'}",
    }
    folder_id = (
        (await prisma.userworkspacefolder.create(data={"name": folder, **scope})).id
        if folder
        else None
    )
    await UserWorkspaceFile.prisma().create(
        data={
            "name": name,
            "path": path or f"/{name}",
            "storagePath": f"local/{uuid.uuid4().hex}/{name}",
            "mimeType": "text/plain",
            "sizeBytes": 5,
            "folderId": folder_id,
            **scope,
        }
    )
