"""A personal account opens its workspace from one answer: ``GET
/api/orgs/default`` gives its personal org with the org's default team, as the
workspace list shows it (`backend.api.features.orgs.db.get_personal_org_context`),
so the web app with organizations off makes no second request for the team."""

import httpx
import pytest

from backend.api.request_path.conftest import Accounts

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
