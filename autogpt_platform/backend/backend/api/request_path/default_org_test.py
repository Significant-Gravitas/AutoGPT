"""A personal account opens its workspace from one answer: ``GET
/api/orgs/default`` gives its personal org with the org's default team, as the
workspace list shows it (`backend.api.features.orgs.db.get_personal_org_context`),
so the web app with organizations off makes no second request for the team."""

from datetime import datetime, timedelta

import httpx
import pytest

from backend.api.features.orgs import db as org_db
from backend.api.request_path.conftest import Accounts
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def test_the_default_org_answers_with_its_default_team_as_the_list_shows_it(
    api: httpx.AsyncClient, accounts: Accounts
):
    me = await accounts.personal()

    response = await api.get("/api/orgs/default", headers=me.signed_in())
    # The web app asks for the list the same way: the org, and no team.
    listed = await api.get(
        f"/api/orgs/{me.org_id}/workspaces",
        headers={**me.signed_in(), "X-Org-Id": me.org_id, "X-Team-Id": ""},
    )

    assert response.status_code == 200, response.text
    assert listed.status_code == 200, listed.text
    body = response.json()
    assert body["id"] == me.org_id
    assert body["is_personal"] is True
    team = body["default_team"]
    assert team["id"] == me.team_id
    assert team["is_default"] is True
    assert team["is_member"] is True
    assert [entry for entry in listed.json() if entry["id"] == me.team_id] == [team]


async def test_the_default_org_reads_the_teams_use_as_the_list_does(
    api: httpx.AsyncClient, accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """With organizations on, once the account uses its default team, both
    reads give the same use time and role."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    me = await accounts.personal()
    headers = {**me.signed_in(), "X-Org-Id": me.org_id}

    used = await api.post(
        f"/api/orgs/{me.org_id}/workspaces/{me.team_id}/used", headers=headers
    )
    response = await api.get("/api/orgs/default", headers=me.signed_in())
    listed = await api.get(f"/api/orgs/{me.org_id}/workspaces", headers=headers)

    assert used.status_code == 204, used.text
    assert response.status_code == 200, response.text
    assert listed.status_code == 200, listed.text
    team = response.json()["default_team"]
    use = await prisma.teammemberuse.find_unique_or_raise(
        where={"teamId_userId": {"teamId": me.team_id, "userId": me.user_id}}
    )
    assert team["is_team_admin"] is True
    assert datetime.fromisoformat(team["last_used_at"]) == use.lastUsedAt
    assert [entry for entry in listed.json() if entry["id"] == me.team_id] == [team]


async def test_every_read_of_the_default_team_finds_the_same_live_one(
    api: httpx.AsyncClient, accounts: Accounts
):
    """An archived team still marked default, older than the live one, is
    skipped alike by the read the request context and credentials fall back
    on (`get_user_default_team`) and by ``/api/orgs/default``, as the database
    skips it (`personal_default_team_id`)."""
    me = await accounts.personal()
    live = await prisma.team.find_unique_or_raise(where={"id": me.team_id})
    await prisma.team.create(
        data={
            "orgId": me.org_id,
            "name": f"Archived default {me.user_id}",
            "isDefault": True,
            "archivedAt": live.createdAt,
            "createdAt": live.createdAt - timedelta(days=1),
        }
    )
    database_pick = await prisma.query_raw(
        "SELECT personal_default_team_id($1) AS id", me.org_id
    )

    _, fallback = await org_db.get_user_default_team(me.user_id)
    response = await api.get("/api/orgs/default", headers=me.signed_in())

    assert response.status_code == 200, response.text
    assert database_pick == [{"id": live.id}]
    assert fallback == live.id
    assert response.json()["default_team"]["id"] == live.id
