"""A file or folder name with a NUL character in it, which arrives with text
copied out of some programs and which Postgres can't keep, end to end through
the real app.

It is refused as the caller's mistake, never answered as a server error, and
nothing is made, renamed or moved by the request that carried it, whether the
person works in their own organization or a company's.
"""

import json
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from prisma.enums import APIKeyPermission
from prisma.models import UserWorkspaceFile, UserWorkspaceFolder
from pydantic import BaseModel

from backend.api.request_path.conftest import Accounts
from backend.api.rest_api import app
from backend.data.auth import api_key
from backend.data.workspace import get_or_create_workspace
from backend.util.workspace_storage import LocalWorkspaceStorage

pytestmark = pytest.mark.asyncio(loop_scope="session")

WORKSPACE = "/api/workspace"
NUL = "\0"


class Desk(BaseModel):
    """Where someone works, with a folder "Reports" holding "note.txt", and a
    folder "Archive" beside it."""

    user_id: str
    headers: dict[str, str]
    api_key: str
    reports: str
    archive: str
    note: str


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest.fixture(autouse=True)
def files_kept_here(mocker, tmp_path: Path) -> None:
    storage = LocalWorkspaceStorage(str(tmp_path))
    mocker.patch("backend.util.workspace.get_workspace_storage", return_value=storage)
    mocker.patch("backend.util.workspace.scan_content_safe", AsyncMock())


@pytest_asyncio.fixture(loop_scope="session")
async def site(api: httpx.AsyncClient):
    """The real app, whose failures reach the caller as the 500 they'd see. It
    needs *api* for the sign-in that puts on the app."""
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test",
    ) as client:
        yield client


@pytest_asyncio.fixture(
    loop_scope="session", params=["their own", "a company", "a team"]
)
async def desk(request, site: httpx.AsyncClient, accounts: Accounts) -> Desk:
    me = await accounts.personal()
    org_id, team_id = me.org_id, me.team_id
    if request.param != "their own":
        org_id, team_id = await accounts.team_org(me)
    headers = me.headers(org_id, team_id)
    if request.param == "a company":
        headers.pop("X-Team-Id")
    _, plaintext = await api_key.create_api_key(
        name="names",
        user_id=me.user_id,
        permissions=list(APIKeyPermission),
        organization_id=org_id,
    )
    reports = await _made(site, headers, {"name": "Reports", "icon": "chart"})
    archive = await _made(site, headers, {"name": "Archive"})
    uploaded = await _upload(site, headers, "note.txt")
    assert uploaded.status_code == 200, uploaded.text
    note = uploaded.json()["file_id"]
    moved = await site.post(
        f"{WORKSPACE}/folders/files/bulk-move",
        headers=headers,
        json={"file_ids": [note], "folder_id": reports},
    )
    assert moved.status_code == 200, moved.text
    return Desk(
        user_id=me.user_id,
        headers=headers,
        api_key=plaintext,
        reports=reports,
        archive=archive,
        note=note,
    )


async def test_a_name_with_a_nul_is_refused_and_changes_nothing(
    site: httpx.AsyncClient, desk: Desk
):
    shown, kept = await _shown(site, desk), await _kept(desk)

    async def send(method: str, path: str, body: dict) -> httpx.Response:
        return await site.request(
            method, f"{WORKSPACE}{path}", headers=desk.headers, json=body
        )

    bad = f"Q3{NUL}"
    folder, file = f"/folders/{desk.reports}", f"/files/{desk.note}"
    move = "/folders/files/bulk-move"
    # Each request, and what its refusal names.
    refusals = [
        (422, "Name", await send("POST", "/folders", {"name": bad})),
        (422, "Icon", await send("POST", "/folders", {"name": "Q3", "icon": bad})),
        (
            422,
            "Parent folder",
            await send("POST", "/folders", {"name": "Q3", "parent_id": f"x{NUL}"}),
        ),
        (422, "Name", await send("PATCH", folder, {"name": bad})),
        (422, "Icon", await send("PATCH", folder, {"icon": bad})),
        (
            422,
            "Parent folder",
            await send("PATCH", folder, {"parent_id": desk.archive + NUL}),
        ),
        (422, "File name", await send("PATCH", file, {"name": bad})),
        (422, "File name", await send("PATCH", file, {"name": NUL})),
        (
            422,
            "Folder",
            await send(
                "POST",
                move,
                {"file_ids": [desk.note], "folder_id": desk.archive + NUL},
            ),
        ),
        (
            422,
            "File",
            await send(
                "POST",
                move,
                {"file_ids": [desk.note, f"x{NUL}"], "folder_id": desk.archive},
            ),
        ),
        (400, "File name", await _upload(site, desk.headers, f"q3{NUL}.txt")),
        (
            400,
            "Chat ID",
            await _upload(site, desk.headers, "q3.txt", {"session_id": f"chat{NUL}"}),
        ),
        (
            400,
            "File name",
            await _upload(
                site,
                {"X-API-Key": desk.api_key},
                f"q3{NUL}.txt",
                path="/api/v2/files/upload",
            ),
        ),
    ]

    wrong = [
        f"{answer.request.method} {answer.request.url.path}: {answer.status_code} "
        f"for {field}: {answer.text}"
        for status, field, answer in refusals
        if answer.status_code != status
        or f"{field} contains an invisible character that can't be saved"
        not in answer.text
    ]
    assert not wrong, "\n".join(wrong)
    assert await _shown(site, desk) == shown
    assert await _kept(desk) == kept


async def test_other_unusual_names_are_kept_as_typed(
    site: httpx.AsyncClient, desk: Desk
):
    name = "Q3 – «Zürich» 📈 %00 \\0"
    folder = await site.patch(
        f"{WORKSPACE}/folders/{desk.reports}", headers=desk.headers, json={"name": name}
    )
    file_name = "Q3 – «Zürich» 📈 %00.txt"
    file = await site.patch(
        f"{WORKSPACE}/files/{desk.note}", headers=desk.headers, json={"name": file_name}
    )

    assert (folder.status_code, file.status_code) == (200, 200), folder.text + file.text
    folders, files = await _kept(desk)
    assert name in {row["name"] for row in folders}
    assert {row["name"] for row in files} == {file_name}


async def _made(site: httpx.AsyncClient, headers: dict[str, str], body: dict) -> str:
    answer = await site.post(f"{WORKSPACE}/folders", headers=headers, json=body)
    assert answer.status_code == 201, answer.text
    return answer.json()["id"]


async def _upload(
    site: httpx.AsyncClient,
    headers: dict[str, str],
    name: str,
    params: dict[str, str] | None = None,
    path: str = f"{WORKSPACE}/files/upload",
) -> httpx.Response:
    """Sent as raw bytes: httpx would write a NUL in the name as ``%00``."""
    body = (
        b"--edge\r\n"
        b'Content-Disposition: form-data; name="file"; filename="'
        + name.encode()
        + b'"\r\nContent-Type: text/plain\r\n\r\nhello\r\n--edge--\r\n'
    )
    return await site.post(
        path,
        headers={**headers, "Content-Type": "multipart/form-data; boundary=edge"},
        params=params,
        content=body,
    )


async def _shown(site: httpx.AsyncClient, desk: Desk) -> str:
    """The folders and files as the Files page gets them."""
    pages = [
        await site.get(f"{WORKSPACE}/{what}", headers=desk.headers)
        for what in ("folders", "files")
    ]
    assert [page.status_code for page in pages] == [200, 200]
    return json.dumps([page.json() for page in pages], sort_keys=True)


async def _kept(desk: Desk) -> tuple[list[dict], list[dict]]:
    """Every row the person has, wherever it is."""
    workspace = await get_or_create_workspace(desk.user_id)
    folders = await UserWorkspaceFolder.prisma().find_many(
        where={"workspaceId": workspace.id}, order={"id": "asc"}
    )
    files = await UserWorkspaceFile.prisma().find_many(
        where={"workspaceId": workspace.id}, order={"id": "asc"}
    )
    return [f.model_dump() for f in folders], [f.model_dump() for f in files]
