"""With organizations off, a personal account's folders work as they did
before organizations, end to end on the real app and Postgres: through the
web app, with and without the org and team it sends, and through a key of the
External API (v2), a folder is made inside the account's own folder, listed,
read, renamed, moved out and back, and deleted.

Every answer is compared with a snapshot recorded on dev, where personal work
has no team: here it lives in the personal org's default team, and none of
those answers may change, nor a folder inside another be refused as a team's
would be. Ids become placeholders, and the times, org and team are left out,
so the two runs compare.
"""

import json
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import fastapi
import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_optional_user_id, get_user_id
from autogpt_libs.auth.dependencies import get_unbanned_jwt_payload
from prisma.enums import APIKeyPermission
from pydantic import BaseModel
from pytest_snapshot.plugin import Snapshot

from backend.api.org_rollout import install_org_rollout_boundary
from backend.api.rest_api import app
from backend.data.auth import api_key
from backend.data.db import prisma
from backend.data.org_migration import create_personal_org

pytestmark = pytest.mark.asyncio(loop_scope="session")

USER_HEADER = "X-Test-User"
LEFT_OUT = {"created_at", "updated_at", "organization_id", "team_id"}


class Account(BaseModel):
    user_id: str
    org_id: str
    team_id: str
    key: str


@pytest.fixture(autouse=True)
def organizations_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "false")


@pytest_asyncio.fixture(loop_scope="session")
async def account() -> AsyncIterator[Account]:
    """A person with their personal org, its default team, and a key of
    theirs with every permission, made as one is with organizations off."""
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    user_id = f"personal-folders-{uuid.uuid4().hex[:8]}"
    await prisma.user.create(data={"id": user_id, "email": f"{user_id}@example.com"})
    org = await create_personal_org(user_id, user_id, user_id)
    try:
        team = await prisma.team.find_first_or_raise(
            where={"orgId": org.id, "isDefault": True}
        )
        _, key = await api_key.create_api_key(
            name="personal folders",
            user_id=user_id,
            permissions=list(APIKeyPermission),
        )
        yield Account(user_id=user_id, org_id=org.id, team_id=team.id, key=key)
    finally:
        try:
            await prisma.libraryfolder.delete_many(where={"userId": user_id})
            await prisma.apikey.delete_many(where={"userId": user_id})
            await prisma.user.delete_many(where={"id": user_id})
            await prisma.organization.delete_many(where={"id": org.id})
        finally:
            if connected_here and prisma.is_connected():
                await prisma.disconnect()


@pytest_asyncio.fixture(loop_scope="session")
async def client() -> AsyncIterator[httpx.AsyncClient]:
    """The real app, signed in as the user ``X-Test-User`` names."""

    def payload(request: fastapi.Request) -> dict:
        user_id = request.headers[USER_HEADER]
        return {"sub": user_id, "role": "authenticated", "email": f"{user_id}@x.com"}

    def user_id(request: fastapi.Request) -> str:
        return request.headers[USER_HEADER]

    previous = dict(app.dependency_overrides)
    install_org_rollout_boundary(app)
    app.dependency_overrides[get_unbanned_jwt_payload] = payload
    app.dependency_overrides[get_user_id] = user_id
    app.dependency_overrides[get_optional_user_id] = user_id
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as http:
            yield http
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous)


@pytest.mark.parametrize("surface", ["web app", "web app, no org sent", "v2 key"])
async def test_a_personal_accounts_folders_answer_as_on_dev(
    client: httpx.AsyncClient, account: Account, surface: str, snapshot: Snapshot
):
    if surface == "v2 key":
        base, headers = "/api/v2/library/folders", {"X-API-Key": account.key}
    else:
        base, headers = "/api/library/folders", {USER_HEADER: account.user_id}
        if surface == "web app":
            headers |= {"X-Org-Id": account.org_id, "X-Team-Id": account.team_id}
    sweep = _Sweep(client, base, headers, {account.user_id: "<user>"})

    root = await sweep.make("made at the top", {"name": "Clients"})
    child = await sweep.make("made inside it", {"name": "Acme", "parent_id": root})
    # Inside its parent's workspace, whatever the call named.
    outer, inner = [
        await prisma.libraryfolder.find_unique_or_raise(where={"id": folder_id})
        for folder_id in (root, child)
    ]
    assert (inner.organizationId, inner.teamId) == (outer.organizationId, outer.teamId)
    await sweep.ask("top level listed", "GET", "")
    await sweep.ask("inside it listed", "GET", f"?parent_id={root}")
    await sweep.ask("tree", "GET", "/tree")
    await sweep.ask("inner one read", "GET", f"/{child}")
    await sweep.ask("inner one renamed", "PATCH", f"/{child}", {"name": "Acme Corp"})
    await sweep.ask(
        "moved to the top", "POST", f"/{child}/move", {"target_parent_id": None}
    )
    await sweep.ask(
        "moved back inside", "POST", f"/{child}/move", {"target_parent_id": root}
    )
    await sweep.ask("outer one deleted", "DELETE", f"/{root}")
    await sweep.ask("tree after", "GET", "/tree")

    snapshot.snapshot_dir = Path(__file__).parent / "snapshots"
    snapshot.assert_match(
        json.dumps(sweep.answers, indent=2, sort_keys=True) + "\n",
        f"personal_folders_{surface.replace(' ', '_').replace(',', '')}",
    )
    # The inner folder was made where the outer one is, not refused.
    assert sweep.answers["made inside it"]["status"] == 201


class _Sweep:
    """Calls one surface's folder routes and keeps each answer, its ids
    replaced in the order they first appear."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        base: str,
        headers: dict[str, str],
        ids: dict[str, str],
    ) -> None:
        self.client, self.base, self.headers, self.ids = client, base, headers, ids
        self.answers: dict[str, dict[str, Any]] = {}

    async def make(self, step: str, body: dict[str, Any]) -> str:
        answer = await self.ask(step, "POST", "", body)
        folder_id = answer["id"]
        assert isinstance(folder_id, str), answer
        return folder_id

    async def ask(
        self, step: str, method: str, path: str, body: dict[str, Any] | None = None
    ) -> Any:
        response = await self.client.request(
            method, f"{self.base}{path}", headers=self.headers, json=body
        )
        answer = response.json() if response.content else None
        for folder_id in _folder_ids(answer):
            self.ids.setdefault(folder_id, f"<folder-{len(self.ids)}>")
        self.answers[step] = {
            "status": response.status_code,
            "body": _placeheld(answer, self.ids),
        }
        return answer


def _folder_ids(answer: Any) -> list[str]:
    if isinstance(answer, list):
        return [found for item in answer for found in _folder_ids(item)]
    if not isinstance(answer, dict):
        return []
    own = [answer["id"]] if isinstance(answer.get("id"), str) else []
    return own + [found for value in answer.values() for found in _folder_ids(value)]


def _placeheld(answer: Any, ids: dict[str, str]) -> Any:
    if isinstance(answer, dict):
        return {
            key: _placeheld(value, ids)
            for key, value in answer.items()
            if key not in LEFT_OUT
        }
    if isinstance(answer, list):
        return [_placeheld(item, ids) for item in answer]
    if isinstance(answer, str):
        return ids.get(answer, answer)
    return answer
