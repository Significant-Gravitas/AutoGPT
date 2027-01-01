"""What a step keeps when Otto changes a workflow, by the real tool and Postgres. Otto
reads a workflow without its connections, so what it sends back names none."""

from collections.abc import AsyncIterator
from copy import deepcopy
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from pydantic import BaseModel, SecretStr
from pytest_mock import MockerFixture

from backend.api.request_path.conftest import Account, Accounts
from backend.blocks._base import Block
from backend.blocks.github.issues import GithubListIssuesBlock
from backend.blocks.github.pull_requests import GithubListPullRequestsBlock
from backend.blocks.google.sheets import GoogleSheetsReadBlock
from backend.blocks.io import AgentInputBlock, AgentOutputBlock
from backend.copilot import gate, tools
from backend.copilot.model import create_chat_session
from backend.copilot.tools import edit_agent
from backend.data.db import prisma as db
from backend.data.execution import GraphExecutionEntry
from backend.data.model import APIKeyCredentials, OAuth2Credentials
from backend.executor import utils as execution_utils
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.util.json import loads

pytestmark = pytest.mark.asyncio(loop_scope="session")


class Scene(BaseModel):
    """Somebody on their own, with a workflow that lists issues and reads a sheet, each
    with a connection of theirs."""

    person: Account
    graph: dict[str, Any]
    key: str
    picker: str


@pytest.fixture(autouse=True)
def queue(mocker: MockerFixture, no_schedules: None) -> list[GraphExecutionEntry]:
    """The runs handed to the executor."""
    handed: list[GraphExecutionEntry] = []

    async def publish(*, message: str, **_: Any) -> None:
        handed.append(GraphExecutionEntry.model_validate_json(message))

    mocker.patch.object(
        execution_utils,
        "get_async_execution_queue",
        AsyncMock(return_value=MagicMock(publish_message=publish)),
    )
    # Also the blocks that need an OAuth app, which there is none of here.
    on = property(lambda _: False, lambda _, value: None)
    mocker.patch.object(Block, "disabled", on, create=True)
    mocker.patch.object(edit_agent, "require_guide_read", return_value=None)
    # Whether an edit asks first is another question.
    mocker.patch.object(gate, "gate_mode", AsyncMock(return_value="off"))
    return handed


@pytest_asyncio.fixture(loop_scope="session")
async def scene(api: httpx.AsyncClient, accounts: Accounts) -> AsyncIterator[Scene]:
    person = await accounts.personal()
    key = APIKeyCredentials(provider="github", title="Mine", api_key=SecretStr("k"))
    picker = OAuth2Credentials(
        provider="google",
        title="My Drive",
        access_token=SecretStr("t"),
        scopes=["https://www.googleapis.com/auth/drive.file"],
    )
    for credentials in (key, picker):
        await _store(person).create(person.user_id, credentials)
    issues = {
        "repo_url": "https://github.com/acme/site",
        "credentials": {
            "id": key.id,
            "provider": "github",
            "type": "api_key",
            "title": "Mine",
        },
    }
    sheet = {
        "spreadsheet": {
            "id": "sheet",
            "name": "Plan",
            "mimeType": "application/vnd.google-apps.spreadsheet",
            "_credentials_id": picker.id,
        },
        "range": "Plan!A1:B2",
    }
    made = await api.post(
        "/api/graphs",
        json={
            "graph": {
                "name": "Weekly issues",
                "description": "Lists them",
                "nodes": [
                    _node("issues", GithubListIssuesBlock().id, issues),
                    _node("sheet", GoogleSheetsReadBlock().id, sheet),
                    _node("topic", AgentInputBlock().id, {"name": "Topic"}),
                    _node("end", AgentOutputBlock().id, {"name": "Found"}),
                ],
                "links": [],
            },
            "source": "builder",
        },
        headers=person.headers(),
    )
    assert made.status_code == 200, made.text
    yield Scene(person=person, graph=made.json(), key=key.id, picker=picker.id)
    await db.agentgraphexecution.delete_many(where={"userId": person.user_id})
    await db.chatsession.delete_many(where={"userId": person.user_id})
    await db.libraryagent.delete_many(where={"userId": person.user_id})


async def test_a_step_keeps_its_connection_and_the_next_run_uses_it(
    api: httpx.AsyncClient, scene: Scene, queue: list[GraphExecutionEntry]
) -> None:
    written = _as_otto_reads_it(scene.graph)
    _step(written, "topic")["input_default"]["name"] = "Theme"

    said = await _edits(scene, written)

    assert said["type"] == "agent_builder_saved", said
    saved = await _reads(api, scene, 2)
    assert _step(saved, "topic")["input_default"]["name"] == "Theme"
    for name in ("issues", "sheet"):
        assert (
            _step(saved, name)["input_default"]
            == _step(scene.graph, name)["input_default"]
        )

    ran = await api.post(
        f"/api/graphs/{scene.graph['id']}/execute/2",
        json={"inputs": {}, "credentials_inputs": {}},
        headers=scene.person.headers(),
    )
    assert ran.status_code == 200, ran.text
    assert [run.graph_version for run in queue] == [2]
    # What its steps are handed: nobody chose a connection for this run.
    steps = await db.agentnodeexecution.find_many(
        where={"agentGraphExecutionId": ran.json()["id"]}, include={"Node": True}
    )
    handed = {step.Node.agentBlockId for step in steps if step.Node}
    assert {GithubListIssuesBlock().id, GoogleSheetsReadBlock().id} <= handed


async def test_the_users_change_to_a_step_leaves_its_connection(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    written = _as_otto_reads_it(scene.graph)
    _step(written, "issues")["input_default"]["repo_url"] = "https://github.com/acme/ui"
    _step(written, "sheet")["input_default"]["range"] = "Plan!C1:D2"
    # Written by Otto, and made up.
    _step(written, "issues")["input_default"]["credentials"] = {"id": "made-up"}

    said = await _edits(scene, written)

    assert said["type"] == "agent_builder_saved", said
    assert await _connections(api, scene) == {
        "issues": scene.key,
        "sheet": scene.picker,
    }


async def test_another_step_doesnt_get_it(api: httpx.AsyncClient, scene: Scene) -> None:
    """Neither a new one nor one that now is another block."""
    written = _as_otto_reads_it(scene.graph)
    new = deepcopy(_step(written, "issues")) | {"id": "new"}
    new["metadata"] = {"customized_name": "new"}
    written["nodes"].append(new)
    _step(written, "issues")["block_id"] = GithubListPullRequestsBlock().id

    said = await _edits(scene, written)

    assert said["type"] == "agent_builder_saved", said
    saved = await _reads(api, scene, 2)
    for name in ("new", "issues"):
        assert "credentials" not in _step(saved, name)["input_default"]
    assert await _connections(api, scene) == {"sheet": scene.picker}


async def test_one_that_was_disconnected_doesnt_come_back(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    for connection in (scene.key, scene.picker):
        await _store(scene.person).delete(scene.person.user_id, connection)

    said = await _edits(scene, _as_otto_reads_it(scene.graph))

    assert said["type"] == "agent_builder_saved", said
    assert await _connections(api, scene) == {}


@pytest.mark.parametrize("usable", [True, False])
async def test_a_file_that_is_sent_isnt_replaced(
    api: httpx.AsyncClient, scene: Scene, usable: bool
) -> None:
    """Also not one that the save takes out, as its connection is gone."""
    written = _as_otto_reads_it(scene.graph)
    picker = scene.picker if usable else "gone"
    another = {"id": "another", "name": "Budget", "_credentials_id": picker}
    _step(written, "sheet")["input_default"]["spreadsheet"] = another

    said = await _edits(scene, written)

    assert said["type"] == "agent_builder_saved", said
    sheet = _step(await _reads(api, scene, 2), "sheet")["input_default"]
    assert (sheet["spreadsheet"] or {}).get("id") == ("another" if usable else None)


def _node(name: str, block_id: str, values: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": name,
        "block_id": block_id,
        "input_default": values,
        "metadata": {"customized_name": name},
    }


def _step(graph: dict[str, Any], name: str) -> dict[str, Any]:
    """Steps get new ids with every save, and keep what they are called."""
    return next(
        node
        for node in graph["nodes"]
        if node["metadata"].get("customized_name") == name
    )


def _as_otto_reads_it(graph: dict[str, Any]) -> dict[str, Any]:
    """As an export has it (`Node.stripped_for_export`)."""
    written = {
        name: deepcopy(graph[name])
        for name in ("name", "description", "nodes", "links")
    }
    _step(written, "issues")["input_default"].pop("credentials")
    _step(written, "sheet")["input_default"]["spreadsheet"] = None
    return written


async def _edits(scene: Scene, written: dict[str, Any]) -> dict[str, Any]:
    person = scene.person
    chat = await create_chat_session(
        person.user_id,
        dry_run=False,
        organization_id=person.org_id,
        team_id=person.team_id,
    )
    asked = {"agent_id": scene.graph["id"], "agent_json": written}
    answered = await tools.execute_tool(
        "run_capability",
        {"id": "tool:edit_agent", "input": asked},
        person.user_id,
        chat,
        "call",
        disabled_groups=(),
        disabled_tools=(),
    )
    return loads(str(answered.output))


async def _connections(api: httpx.AsyncClient, scene: Scene) -> dict[str, str]:
    """Those that the steps of the version Otto saved name, by what a step is called."""
    named = {}
    for node in (await _reads(api, scene, 2))["nodes"]:
        values = node["input_default"]
        if each := values.get("credentials"):
            named[node["metadata"]["customized_name"]] = each["id"]
        if file := values.get("spreadsheet"):
            named[node["metadata"]["customized_name"]] = file["_credentials_id"]
    return named


async def _reads(api: httpx.AsyncClient, scene: Scene, version: int) -> dict[str, Any]:
    read = await api.get(
        f"/api/graphs/{scene.graph['id']}/versions/{version}",
        headers=scene.person.headers(),
    )
    assert read.status_code == 200, read.text
    return read.json()


def _store(person: Account) -> IntegrationCredentialsManager:
    return IntegrationCredentialsManager().scoped(person.org_id)
