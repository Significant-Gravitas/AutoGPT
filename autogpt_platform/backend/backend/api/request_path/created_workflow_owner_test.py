"""Creating or importing a workflow answers with who owns it and where it was
saved, end to end through the real app: the app opens the answer's workspace,
so one naming none sends its maker to a workflow that isn't there.
"""

import httpx
import pytest
import pytest_asyncio
from prisma.enums import APIKeyPermission
from pydantic import BaseModel

from backend.api.request_path.conftest import Account, Accounts
from backend.data import graph as graph_db
from backend.data.auth.api_key import create_api_key
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")

CREATE_WITH_A_KEY = {"v1": "/external-api/v1/graphs", "v2": "/api/v2/graphs"}


class Place(BaseModel):
    owner: Account
    member: Account
    org_id: str
    alpha: str
    beta: str


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest_asyncio.fixture(loop_scope="session")
async def place(accounts: Accounts) -> Place:
    owner, member = await accounts.personal(), await accounts.personal()
    org_id, general = await accounts.team_org(owner)
    await accounts.join(member, org_id, general)
    alpha = await accounts.team(org_id, member)
    beta = await accounts.team(org_id, owner)
    return Place(owner=owner, member=member, org_id=org_id, alpha=alpha, beta=beta)


@pytest.mark.parametrize("source", ["upload", "builder"])
async def test_a_workflow_made_in_a_team_answers_as_the_teams(
    api: httpx.AsyncClient, place: Place, source: str
):
    created = await _create(
        api, place.member.headers(place.org_id, place.alpha), source
    )

    assert _ownership(created) == ("TEAM", None, place.org_id, place.alpha)
    await _assert_opens_where_it_says(api, place.member, created)


async def test_one_made_at_the_organizations_home_answers_as_the_organizations(
    api: httpx.AsyncClient, place: Place
):
    created = await _create(
        api, {**place.member.signed_in(), "X-Org-Id": place.org_id}, "upload"
    )

    assert _ownership(created) == ("ORG", None, place.org_id, None)
    await _assert_opens_where_it_says(api, place.member, created)


async def test_one_made_in_a_personal_workspace_answers_as_its_makers(
    api: httpx.AsyncClient, place: Place
):
    me = place.member

    created = await _create(api, me.headers(), "upload")

    assert _ownership(created) == ("USER", me.user_id, me.org_id, me.team_id)
    await _assert_opens_where_it_says(api, me, created)


@pytest.mark.parametrize("version", ["v1", "v2"])
async def test_one_made_with_an_api_key_answers_where_the_key_acts(
    api: httpx.AsyncClient, place: Place, version: str
):
    _, plaintext = await create_api_key(
        name="created owner",
        user_id=place.member.user_id,
        permissions=list(APIKeyPermission),
        organization_id=place.org_id,
        team_id_restriction=place.alpha,
    )

    created = await api.post(
        CREATE_WITH_A_KEY[version],
        json=_body("upload")["graph"],
        headers={"X-API-Key": plaintext},
    )

    assert created.is_success, created.text
    answer = created.json()
    assert (answer["organization_id"], answer["team_id"]) == (
        place.org_id,
        place.alpha,
    )
    # v2 doesn't say who owns a workflow.
    assert (version, answer.get("owner_type"), answer.get("user_id")) == (
        version,
        "TEAM" if version == "v1" else None,
        None,
    )


async def test_making_one_in_a_team_they_are_not_in_is_refused(
    api: httpx.AsyncClient, accounts: Accounts, place: Place
):
    outsider = await accounts.personal()

    for headers in (
        place.member.headers(place.org_id, place.beta),
        outsider.headers(place.org_id, place.alpha),
    ):
        refused = await api.post("/api/graphs", json=_body("upload"), headers=headers)
        assert refused.status_code == 403, refused.text

    assert not await prisma.agentgraph.count(where={"organizationId": place.org_id})


async def _create(api: httpx.AsyncClient, headers: dict[str, str], source: str) -> dict:
    created = await api.post("/api/graphs", json=_body(source), headers=headers)
    assert created.status_code == 200, created.text
    return created.json()


def _body(source: str) -> dict:
    graph = graph_db.Graph(name="Weekly brief", description="")
    return {"graph": graph.model_dump(mode="json"), "source": source}


def _ownership(graph: dict) -> tuple:
    return tuple(
        graph[field]
        for field in ("owner_type", "user_id", "organization_id", "team_id")
    )


async def _assert_opens_where_it_says(
    api: httpx.AsyncClient, person: Account, created: dict
) -> None:
    """The workflow opens in the workspace the answer names, as the app opens
    it, and says there what the answer said."""
    headers = {**person.signed_in(), "X-Org-Id": created["organization_id"]}
    if created["team_id"]:
        headers["X-Team-Id"] = created["team_id"]
    opened = await api.get(f"/api/graphs/{created['id']}", headers=headers)
    assert opened.status_code == 200, opened.text
    assert _ownership(opened.json()) == _ownership(created)
