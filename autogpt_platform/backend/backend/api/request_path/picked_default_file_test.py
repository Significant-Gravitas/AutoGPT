"""A file input's default is a file somebody picked, saved and read through the real app
and Postgres. Those who may use the sign-in it was picked with see the file, wherever the
workflow is read, and run it; anyone else sees the field empty and picks their own."""

from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from pydantic import BaseModel, SecretStr
from pytest_mock import MockerFixture

from backend.api.features.library import db as library_db
from backend.api.request_path.conftest import Account, Accounts
from backend.blocks.google import sheets
from backend.blocks.io import AgentGoogleDriveFileInputBlock
from backend.data import graph as graph_db
from backend.data.db import prisma
from backend.data.model import OAuth2Credentials
from backend.data.org_credit import OrgCreditModel
from backend.executor import utils as execution_utils
from backend.integrations import picked_files
from backend.integrations.credential_scope import TeamExpertActor, acting_as
from backend.integrations.creds_manager import IntegrationCredentialsManager

pytestmark = pytest.mark.asyncio(loop_scope="session")

INPUT = "Plan"


class Scene(BaseModel):
    """A team's workflow, with a file its maker picked, and another member of the
    team."""

    maker: Account
    member: Account
    org_id: str
    team_id: str
    sign_in: str
    graph_id: str
    entry_id: str

    def headers(self, person: Account) -> dict[str, str]:
        return person.headers(self.org_id, self.team_id)


@pytest.fixture(autouse=True)
def app_settings(monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    mocker.patch.object(sheets, "GOOGLE_SHEETS_DISABLED", False)
    mocker.patch.object(execution_utils, "_require_run_entitlement", AsyncMock())
    queue = MagicMock(publish_message=AsyncMock())
    mocker.patch.object(
        execution_utils, "get_async_execution_queue", AsyncMock(return_value=queue)
    )
    mocker.patch.object(OrgCreditModel, "get_credits", AsyncMock(return_value=1000))


@pytest_asyncio.fixture(loop_scope="session")
async def scene(
    api: httpx.AsyncClient, accounts: Accounts, no_schedules: None
) -> AsyncIterator[Scene]:
    owner, maker, member = [await accounts.personal() for _ in range(3)]
    org_id, general = await accounts.team_org(owner)
    for person in (maker, member):
        await accounts.join(person, org_id, general)
    team_id = await accounts.team(org_id, maker)
    await prisma.teammember.update_many(
        where={"teamId": team_id, "userId": maker.user_id}, data={"isAdmin": True}
    )
    await prisma.teammember.create(data={"teamId": team_id, "userId": member.user_id})
    sign_in = await _connect_google(maker, org_id)
    graph_id = await _save(api, maker.headers(org_id, team_id), sign_in)
    entry = await prisma.libraryagent.find_first_or_raise(
        where={"agentGraphId": graph_id}
    )
    yield Scene(
        maker=maker,
        member=member,
        org_id=org_id,
        team_id=team_id,
        sign_in=sign_in,
        graph_id=graph_id,
        entry_id=entry.id,
    )


async def test_a_picked_default_is_saved_and_read_back(
    api: httpx.AsyncClient, accounts: Accounts
) -> None:
    me = await accounts.personal()
    sign_in = await _connect_google(me, me.org_id)

    graph_id = await _save(api, me.headers(), sign_in)

    read = await api.get(f"/api/graphs/{graph_id}", headers=me.headers())
    assert read.status_code == 200, read.text
    assert read.json()["input_schema"]["properties"][INPUT]["default"] == _file(sign_in)


async def test_its_file_is_for_those_who_may_use_its_sign_in(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    async def seen(person: Account) -> dict[str, str | None]:
        return await _seen(api, scene, person)

    shown: dict[str, str | None] = dict.fromkeys(READS, scene.sign_in)
    hidden: dict[str, str | None] = dict.fromkeys(READS)
    assert (await seen(scene.maker), await seen(scene.member)) == (shown, hidden)

    await _give(api, scene)

    assert (await seen(scene.maker), await seen(scene.member)) == (shown, shown)

    # It is the team's now: whoever leaves the team loses it, and it stays with the rest.
    await prisma.teammember.delete_many(
        where={"teamId": scene.team_id, "userId": scene.maker.user_id}
    )
    assert await seen(scene.member) == shown


async def test_a_member_runs_it_with_the_sign_in_their_team_was_given(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    async def run() -> httpx.Response:
        return await api.post(
            f"/api/graphs/{scene.graph_id}/execute/1",
            json={"inputs": {}, "credentials_inputs": {}},
            headers=scene.headers(scene.member),
        )

    refused = await run()
    assert refused.status_code == 400, refused.text
    assert not await _runs(scene)

    await _give(api, scene)

    started = await run()
    assert started.status_code == 200, started.text
    assert await _runs(scene) == [scene.member.user_id]


async def test_when_a_sign_in_cannot_be_checked_no_file_shows_and_no_save_drops_it(
    api: httpx.AsyncClient, scene: Scene, mocker: MockerFixture
) -> None:
    async def seen() -> set[str | None]:
        return set((await _seen(api, scene, scene.member)).values())

    await _give(api, scene)
    assert await seen() == {scene.sign_in}

    access = picked_files.shared_credential_access_db()
    mocker.patch.object(
        access, "get_usable_shared_credential", side_effect=ConnectionError
    )
    assert await seen() == {None}
    with pytest.raises(ConnectionError):
        await _member_saves(api, scene)


async def test_a_teams_expert_is_shown_no_picked_file(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    async def usable() -> frozenset[str]:
        return await picked_files.usable_sign_ins(
            scene.maker.user_id, scene.org_id, [scene.sign_in]
        )

    await _give(api, scene)
    expert = TeamExpertActor(
        expert_id="expert",
        organization_id=scene.org_id,
        team_id=scene.team_id,
        user_id=scene.maker.user_id,
    )

    assert await usable() == {scene.sign_in}
    with acting_as(expert):
        assert await usable() == frozenset()


@pytest.mark.parametrize("given", [True, False])
async def test_a_members_save_keeps_the_file_they_see(
    api: httpx.AsyncClient, scene: Scene, given: bool
) -> None:
    if given:
        await _give(api, scene)

    saved = await _member_saves(api, scene)

    assert saved.status_code == 200, saved.text
    nodes = await prisma.agentnode.find_many(
        where={"agentGraphId": scene.graph_id, "agentGraphVersion": 2}
    )
    kept = _file(scene.sign_in) if given else None
    values = [dict(node.constantInput) for node in nodes]
    assert [v.get("value", v.get("spreadsheet")) for v in values] == [kept, kept]


# --------------------------------------------------------------------- helpers

READS = (
    "workflow",
    "step",
    "versions",
    "library",
    "library by workflow",
    "library batch",
    "library as Otto lists it",
)


async def _seen(
    api: httpx.AsyncClient, scene: Scene, person: Account
) -> dict[str, str | None]:
    """With which sign-in *person* sees the file picked, in each read of `READS`."""

    async def get(path: str, **params: Any) -> Any:
        answer = await api.get(path, params=params, headers=scene.headers(person))
        assert answer.status_code == 200, answer.text
        return answer.json()

    def default(shown: dict[str, Any]) -> str | None:
        file = shown["input_schema"]["properties"][INPUT].get("default")
        return file and file["_credentials_id"]

    library, graph_id = "/api/library/agents", scene.graph_id
    workflow = await get(f"/api/graphs/{graph_id}")
    [step] = [
        node["input_default"]["spreadsheet"]
        for node in workflow["nodes"]
        if "spreadsheet" in node["input_default"]
    ]
    [version] = await get(f"/api/graphs/{graph_id}/versions")
    otto = await library_db.list_library_agents(
        person.user_id,
        organization_id=scene.org_id,
        team_id_restriction=scene.team_id,
        include_nodes=True,
    )
    [batch] = await get(f"{library}/batch", ids=[scene.entry_id])
    return {
        "workflow": default(workflow),
        "step": step and step["_credentials_id"],
        "versions": default(version),
        "library": default(await get(f"{library}/{scene.entry_id}")),
        "library by workflow": default(await get(f"{library}/by-graph/{graph_id}")),
        "library batch": default(batch),
        "library as Otto lists it": default(otto.agents[0].model_dump(mode="json")),
    }


async def _member_saves(api: httpx.AsyncClient, scene: Scene) -> httpx.Response:
    return await api.put(
        f"/api/graphs/{scene.graph_id}",
        json={
            **_workflow(scene.sign_in),
            "id": scene.graph_id,
            "version": 2,
            "is_active": False,
        },
        headers=scene.headers(scene.member),
    )


async def _connect_google(person: Account, organization_id: str) -> str:
    sign_in = OAuth2Credentials(
        provider="google",
        title="Drive",
        access_token=SecretStr("token"),
        scopes=["https://www.googleapis.com/auth/drive.file"],
    )
    manager = IntegrationCredentialsManager().scoped(organization_id)
    await manager.create(person.user_id, sign_in)
    return sign_in.id


def _file(sign_in: str) -> dict[str, str]:
    return {"_credentials_id": sign_in, "id": "file-1", "name": "Plan.xlsx"}


def _workflow(sign_in: str) -> dict[str, Any]:
    """It asks for a file, with one picked as the default, and reads another."""
    asks = graph_db.Node(
        block_id=AgentGoogleDriveFileInputBlock().id,
        input_default={"name": INPUT, "value": _file(sign_in)},
    )
    reads = graph_db.Node(
        block_id=sheets.GoogleSheetsReadBlock().id,
        input_default={"spreadsheet": _file(sign_in), "range": "A1:B2"},
    )
    return graph_db.Graph(
        name="Plan digest", description="", nodes=[asks, reads]
    ).model_dump(mode="json")


async def _save(api: httpx.AsyncClient, headers: dict[str, str], sign_in: str) -> str:
    saved = await api.post(
        "/api/graphs",
        json={"graph": _workflow(sign_in), "source": "builder"},
        headers=headers,
    )
    assert saved.status_code == 200, saved.text
    return saved.json()["id"]


async def _give(api: httpx.AsyncClient, scene: Scene) -> None:
    given = await api.post(
        f"/api/integrations/credentials/{scene.sign_in}/give",
        json={"team_id": scene.team_id, "confirm_sign_in": True},
        headers=scene.headers(scene.maker),
    )
    assert given.json()["credential"]["team_id"] == scene.team_id, given.text


async def _runs(scene: Scene) -> list[str]:
    runs = await prisma.agentgraphexecution.find_many(
        where={"agentGraphId": scene.graph_id}
    )
    return [run.userId for run in runs]
