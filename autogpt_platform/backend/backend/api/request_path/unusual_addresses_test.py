"""A file or folder looked up by an id with a NUL in it, ``%00`` in an address or
``\\u0000`` in a body, which Postgres can't be asked for. The real app refuses
it as the caller's mistake, and nothing is changed, whether the person works in
their own organization or in a company's, on the site or with an API key."""

from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from prisma.enums import APIKeyPermission
from pydantic import BaseModel

from backend.api.request_path.conftest import Accounts
from backend.api.rest_api import app
from backend.data.auth import api_key
from backend.util.workspace_storage import LocalWorkspaceStorage

pytestmark = pytest.mark.asyncio(loop_scope="session")

WORKSPACE = "/api/workspace"
V2_FILES = "/api/v2/files"
MOVE = f"{WORKSPACE}/folders/files/bulk-move"


class Desk(BaseModel):
    """Where someone works, with a folder "Reports" and a file "note.txt"."""

    headers: dict[str, str]
    key: dict[str, str]
    reports: str
    note: str


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest.fixture(autouse=True)
def files_kept_here(mocker, tmp_path: Path) -> None:
    storage = LocalWorkspaceStorage(str(tmp_path))
    mocker.patch("backend.util.workspace.get_workspace_storage", return_value=storage)
    mocker.patch("backend.util.workspace.scan_content_safe", AsyncMock())
    mocker.patch(
        "backend.api.features.workspace.routes.get_workspace_storage",
        return_value=storage,
    )


@pytest_asyncio.fixture(loop_scope="session")
async def site(api: httpx.AsyncClient):
    """The real app, whose failures reach the caller as the 500 they'd see. It
    needs *api* for the sign-in that puts on the app."""
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
        base_url="http://test",
    ) as client:
        yield client


@pytest_asyncio.fixture(loop_scope="session", params=["their own", "a company"])
async def desk(request, site: httpx.AsyncClient, accounts: Accounts) -> Desk:
    me = await accounts.personal()
    org_id, team_id = me.org_id, me.team_id
    if request.param == "a company":
        org_id, team_id = await accounts.team_org(me)
    headers = me.headers(org_id, team_id)
    if request.param == "a company":
        # At the company's home, where the key looks too.
        headers.pop("X-Team-Id")
    _, plaintext = await api_key.create_api_key(
        name="addresses",
        user_id=me.user_id,
        permissions=list(APIKeyPermission),
        organization_id=org_id,
    )
    folder = await site.post(
        f"{WORKSPACE}/folders", headers=headers, json={"name": "Reports"}
    )
    assert folder.status_code == 201, folder.text
    file = await site.post(
        f"{WORKSPACE}/files/upload",
        headers=headers,
        files={"file": ("note.txt", b"hello", "text/plain")},
    )
    assert file.status_code == 200, file.text
    return Desk(
        headers=headers,
        key={"X-API-Key": plaintext},
        reports=folder.json()["id"],
        note=file.json()["file_id"],
    )


async def test_an_address_with_a_nul_is_refused_and_changes_nothing(
    site: httpx.AsyncClient, desk: Desk
):
    shown = await _shown(site, desk)
    note, reports = f"{desk.note}%00", f"{desk.reports}%00"
    requests = [
        ("GET", f"{WORKSPACE}/files/{note}/download", None),
        ("GET", f"{WORKSPACE}/files/{note}/preview", None),
        ("PATCH", f"{WORKSPACE}/files/{note}", {"name": "q3.txt"}),
        ("DELETE", f"{WORKSPACE}/files/{note}", None),
        ("PATCH", f"{WORKSPACE}/folders/{reports}", {"name": "Q3"}),
        ("DELETE", f"{WORKSPACE}/folders/{reports}", None),
        *(
            ("GET", f"{WORKSPACE}/files?{name}=x%00", None)
            for name in ("folder_id", "session_id", "expert_id")
        ),
        ("POST", f"{WORKSPACE}/folders", {"name": "Q3", "parent_id": "x\0"}),
        ("PATCH", f"{WORKSPACE}/folders/{desk.reports}", {"parent_id": "x\0"}),
        ("POST", MOVE, {"file_ids": [desk.note], "folder_id": "x\0"}),
        ("POST", MOVE, {"file_ids": ["x\0"], "folder_id": desk.reports}),
        ("GET", f"{V2_FILES}/{note}", None),
        ("GET", f"{V2_FILES}/{note}/download", None),
        ("DELETE", f"{V2_FILES}/{note}", None),
    ]

    answers = {
        f"{method} {path} {body}": await site.request(
            method,
            path,
            headers=desk.key if path.startswith(V2_FILES) else desk.headers,
            json=body,
        )
        for method, path, body in requests
    }
    upload = await site.post(
        f"{WORKSPACE}/files/upload?session_id=x%00",
        headers=desk.headers,
        files={"file": ("other.txt", b"hello", "text/plain")},
    )

    wrong = {
        name: (answer.status_code, answer.text)
        for name, answer in answers.items()
        if answer.status_code != 422 or "an invisible character" not in answer.text
    }
    assert wrong == {}
    # The apps show an upload's refusal only when it is plain text, as a 400's is.
    assert (upload.status_code, upload.json()["detail"]) == (
        400,
        "Chat ID contains an invisible character that can't be saved",
    )
    assert await _shown(site, desk) == shown


async def test_other_addresses_answer_as_before(site: httpx.AsyncClient, desk: Desk):
    """The file and the folder themselves, an id nobody has, and a search for
    text that only looks like an escape."""
    file = await site.get(
        f"{WORKSPACE}/files/{desk.note}/download", headers=desk.headers
    )
    by_key = await site.get(f"{V2_FILES}/{desk.note}", headers=desk.key)
    missing = await site.get(
        f"{WORKSPACE}/files/nobody-has-this/download", headers=desk.headers
    )
    search = await site.get(f"{WORKSPACE}/files?q=%2500", headers=desk.headers)
    renamed = await site.patch(
        f"{WORKSPACE}/folders/{desk.reports}", headers=desk.headers, json={"name": "Q3"}
    )

    assert (file.status_code, file.content) == (200, b"hello")
    assert (by_key.status_code, missing.status_code) == (200, 404)
    assert (search.status_code, search.json()["files"]) == (200, [])
    assert (renamed.status_code, renamed.json()["name"]) == (200, "Q3")


async def _shown(site: httpx.AsyncClient, desk: Desk) -> list[dict]:
    """The folders and files as the Files page gets them."""
    pages = [
        await site.get(f"{WORKSPACE}/{what}", headers=desk.headers)
        for what in ("folders", "files")
    ]
    assert [page.status_code for page in pages] == [200, 200]
    return [page.json() for page in pages]
