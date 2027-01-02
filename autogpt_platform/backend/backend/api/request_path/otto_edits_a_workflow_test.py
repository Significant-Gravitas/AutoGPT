"""What a step keeps when Otto changes a workflow, by the real tool and Postgres. Otto
reads a workflow without its connections, so what it sends back names none."""

from collections.abc import AsyncIterator
from copy import deepcopy
from typing import Any
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio
from pydantic import BaseModel, SecretStr
from pytest_mock import MockerFixture

from backend.api.features.library import db as library_db
from backend.api.features.library.own_connections import own_connections_left_out
from backend.api.request_path.conftest import Account, Accounts
from backend.blocks._base import Block
from backend.blocks.agent import AgentExecutorBlock
from backend.blocks.anysearch.search import AnySearchBlock
from backend.blocks.basic import StoreValueBlock
from backend.blocks.email_block import SendEmailBlock
from backend.blocks.fal.ai_video_generator import AIVideoGeneratorBlock, FalModel
from backend.blocks.github.issues import GithubListIssuesBlock
from backend.blocks.github.pull_requests import GithubListPullRequestsBlock
from backend.blocks.google.sheets import GoogleSheetsReadBlock
from backend.blocks.http import SendAuthenticatedWebRequestBlock
from backend.blocks.io import AgentInputBlock, AgentOutputBlock
from backend.blocks.llm import DEFAULT_LLM_MODEL, AITextGeneratorBlock, LLMModel
from backend.blocks.mcp.block import MCPToolBlock
from backend.blocks.sql_query_block import SQLQueryBlock
from backend.blocks.text import FillTextTemplateBlock
from backend.copilot import gate, tools
from backend.copilot.model import create_chat_session
from backend.copilot.tools import edit_agent
from backend.data.db import prisma as db
from backend.data.execution import GraphExecutionEntry
from backend.data.graph import Graph, make_graph_model
from backend.data.llm_registry.llm_models import is_switched_off
from backend.data.model import (
    APIKeyCredentials,
    Credentials,
    HostScopedCredentials,
    OAuth2Credentials,
    UserPasswordCredentials,
)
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
    # Which ones its steps were handed: nobody chose a connection for this run.
    steps = await db.agentnodeexecution.find_many(
        where={"agentGraphExecutionId": ran.json()["id"]},
        include={"Node": True, "Input": True},
    )
    handed = {
        (step.Node.agentBlockId, each.name): each.data
        for step in steps
        if step.Node
        for each in step.Input or []
    }
    issues, sheet = GithubListIssuesBlock().id, GoogleSheetsReadBlock().id
    assert scene.key in str(handed[issues, "credentials"])
    assert scene.picker in str(handed[sheet, "spreadsheet"])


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


def _models(provider: str) -> list[str]:
    return [
        model.value
        for model in LLMModel
        if model.metadata.provider == provider and not is_switched_off(model)
    ]


OPENAI, OPENAI_TOO = _models("openai")[:2]
ANTHROPIC, OLLAMA = _models("anthropic")[0], _models("ollama")[0]
DEFAULTS_KEY = DEFAULT_LLM_MODEL.metadata.provider


@pytest.mark.parametrize(
    "stored, sent, stays",
    [
        (OPENAI, OPENAI, True),
        (OPENAI, OPENAI_TOO, True),
        (OPENAI, ANTHROPIC, False),
        # Left to the block: what it takes by default decides.
        (OPENAI, None, DEFAULTS_KEY == "openai"),
        (None, None, True),
        (None, OPENAI, True),
        (None, ANTHROPIC, False),
        # One that runs without a key.
        (OPENAI, OLLAMA, False),
    ],
)
async def test_a_key_stays_only_while_it_is_for_the_chosen_model(
    api: httpx.AsyncClient,
    scene: Scene,
    stored: str | None,
    sent: str | None,
    stays: bool,
) -> None:
    """An OpenAI key must not be sent to another service."""
    key = APIKeyCredentials(provider="openai", api_key=SecretStr("k"))
    graph = await _workflow(api, scene, AITextGeneratorBlock().id, _asks(stored), key)
    _step(graph, "work")["input_default"] = _asks(sent) | {"prompt": "Changed"}

    await _saves_as_otto(scene, graph)

    assert await _key_of_work(api, scene, graph) == (key.id if stays else None)


@pytest.mark.parametrize("auth", ["api_key", "anonymous"])
async def test_a_step_that_goes_on_without_a_key_has_none(
    api: httpx.AsyncClient, scene: Scene, auth: str
) -> None:
    key = APIKeyCredentials(provider="anysearch", api_key=SecretStr("k"))
    values = {"query": "News", "auth": "api_key"}
    graph = await _workflow(api, scene, AnySearchBlock().id, values, key)
    _step(graph, "work")["input_default"] = {"query": "More", "auth": auth}

    await _saves_as_otto(scene, graph)

    stays = auth == "api_key"
    assert await _key_of_work(api, scene, graph) == (key.id if stays else None)


async def test_a_model_that_there_is_none_of_leaves_the_key_out(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """Looking for the key doesn't refuse the save. What else does is another matter."""
    key = APIKeyCredentials(provider="openai", api_key=SecretStr("k"))
    graph = await _workflow(api, scene, AITextGeneratorBlock().id, _asks(OPENAI), key)
    _step(graph, "work")["input_default"] = _asks("no-such-model")
    model = make_graph_model(Graph.model_validate(graph), scene.person.user_id)
    same = {step.id: step.id for step in model.nodes}

    left_out = await own_connections_left_out(
        model, same, scene.person.user_id, scene.person.org_id
    )

    assert left_out == []


@pytest.mark.parametrize(
    "change, stays",
    [
        ("nothing", True),
        ("the step itself", True),
        ("a step it isn't from", True),
        ("the step it is from", False),
        ("the step before that", False),
        ("the first of them all", False),
        ("the workflow before it", False),
        ("the step it is from is another block", False),
        ("another step feeds the one it is from", False),
        ("nothing feeds the one it is from", False),
        ("another output", False),
        ("no link", False),
        ("a link now", False),
    ],
)
async def test_a_model_that_comes_over_a_link(
    api: httpx.AsyncClient, scene: Scene, change: str, stays: bool
) -> None:
    """Which one it will be is known only as it runs, so nothing that it comes from may
    have changed. "one" feeds the step, and "first" feeds "one", which feeds "first" in
    turn. That also takes something from "asked", which has a connection too, from
    "video", with a length that is filled in as it is read, and from a workflow."""
    key = APIKeyCredentials(provider="openai", api_key=SecretStr("k"))
    linked = change != "a link now"
    graph = await _workflow(
        api, scene, AITextGeneratorBlock().id, _asks(OPENAI), key, linked
    )
    for step in graph["nodes"]:
        step["input_default"].pop("credentials", None)
    links = {link["sink_name"]: link for link in graph["links"]}
    model = links.setdefault("model", _link(graph, "one", "work", "model"))
    feeds = links["values_#_word"]
    if change == "the step itself":
        _step(graph, "work")["input_default"]["prompt"] = "Changed"
    elif change == "a step it isn't from":
        _step(graph, "two")["input_default"]["format"] = "Changed"
    elif change == "the step it is from":
        _step(graph, "one")["input_default"]["format"] = ANTHROPIC
    elif change == "the step before that":
        _step(graph, "first")["input_default"]["format"] = ANTHROPIC
    elif change == "the first of them all":
        _step(graph, "asked")["input_default"]["prompt"] = "Changed"
    elif change == "the workflow before it":
        _step(graph, "runs")["input_default"]["inputs"] = {"Topic": "Sports"}
    elif change == "the step it is from is another block":
        _step(graph, "one")["block_id"] = StoreValueBlock().id
    elif change == "another step feeds the one it is from":
        feeds["source_id"] = _step(graph, "two")["id"]
    elif change == "another output":
        model["source_id"] = _step(graph, "two")["id"]
    gone = {"no link": model, "nothing feeds the one it is from": feeds}.get(change)
    graph["links"] = [link for link in links.values() if link is not gone]

    await _saves_as_otto(scene, graph)

    assert await _key_of_work(api, scene, graph) == (key.id if stays else None)


@pytest.mark.parametrize(
    "change, stays", [("nothing", True), ("the tool", True), ("the server", False)]
)
async def test_a_login_for_an_mcp_server_isnt_kept_for_another(
    api: httpx.AsyncClient, scene: Scene, change: str, stays: bool
) -> None:
    login = OAuth2Credentials(provider="mcp", access_token=SecretStr("t"), scopes=[])
    values = {"server_url": "https://a.example/v1"}
    graph = await _workflow(api, scene, MCPToolBlock().id, values, login)
    sent = _step(graph, "work")["input_default"]
    sent.pop("credentials")
    sent |= {
        "nothing": {},
        "the tool": {"selected_tool": "search"},
        "the server": {"server_url": "https://b.example/v1"},
    }[change]

    await _saves_as_otto(scene, graph)

    assert await _key_of_work(api, scene, graph) == (login.id if stays else None)


def _password(provider: str) -> Credentials:
    """Saved before a login said for which server it is."""
    return UserPasswordCredentials(
        provider=provider, username=SecretStr("me"), password=SecretStr("p")
    )


SMTP = {"smtp_server": "mail.example", "smtp_port": 587}
EMAIL = {"to_email": "a@b.example", "subject": "Hi", "body": "Ho", "config": SMTP}
DATABASE = {"query": "SELECT 1", "database_type": "postgres", "host": "db.example"}


@pytest.mark.parametrize(
    "block, login, values, changed",
    [
        (SendEmailBlock, _password("smtp"), EMAIL, {}),
        (
            SendEmailBlock,
            _password("smtp"),
            EMAIL,
            {"config": SMTP | {"smtp_server": "b.example"}},
        ),
        # Not worth telling apart from the server: the person is asked once more.
        (SendEmailBlock, _password("smtp"), EMAIL, {"subject": "Changed"}),
        (SQLQueryBlock, _password("database"), DATABASE, {}),
        (SQLQueryBlock, _password("database"), DATABASE, {"host": "b.example"}),
        (
            SendAuthenticatedWebRequestBlock,
            HostScopedCredentials(provider="http", host="a.example"),
            {"url": "https://a.example/v1"},
            {},
        ),
        (
            SendAuthenticatedWebRequestBlock,
            HostScopedCredentials(provider="http", host="a.example"),
            {"url": "https://a.example/v1"},
            {"url": "https://b.example/v1"},
        ),
        (
            SendAuthenticatedWebRequestBlock,
            HostScopedCredentials(provider="http", host="a.example"),
            {"url": "https://a.example/v1"},
            {"method": "POST"},
        ),
    ],
)
async def test_a_login_for_any_server_stays_in_an_untouched_step(
    api: httpx.AsyncClient,
    scene: Scene,
    block: type[Block],
    login: Credentials,
    values: dict[str, Any],
    changed: dict[str, Any],
) -> None:
    login = login.model_copy(update={"id": str(uuid4())})
    graph = await _workflow(api, scene, block().id, values, login)
    sent = _step(graph, "work")["input_default"]
    for unread in ("credentials", "host"):
        sent.pop(unread, None)
    sent |= changed

    await _saves_as_otto(scene, graph)

    assert await _key_of_work(api, scene, graph) == (None if changed else login.id)


@pytest.mark.parametrize("step", ["email", "request", "model over a link"])
async def test_an_untouched_step_keeps_its_login_through_the_tool(
    api: httpx.AsyncClient, scene: Scene, step: str
) -> None:
    """Otto's tool corrects what it wrote before it saves, which counts as a change."""
    block, values, login = {
        "email": (SendEmailBlock, EMAIL, _password("smtp")),
        "request": (
            SendAuthenticatedWebRequestBlock,
            {"url": "https://a.example/v1"},
            HostScopedCredentials(provider="http", host="a.example"),
        ),
        "model over a link": (
            AITextGeneratorBlock,
            _asks(OPENAI),
            APIKeyCredentials(provider="openai", api_key=SecretStr("k")),
        ),
    }[step]
    graph = await _workflow(
        api, scene, block().id, values, login, step == "model over a link"
    )
    written = {
        name: deepcopy(graph[name])
        for name in ("name", "description", "nodes", "links")
    }
    for node in written["nodes"]:
        node["input_default"].pop("credentials", None)
        if "user_id" in node["input_default"]:
            node["input_default"]["user_id"] = ""
    _step(written, "two")["input_default"]["format"] = "Changed"

    said = await _edits(scene, written, graph["id"])

    assert said["type"] == "agent_builder_saved", said
    assert await _key_of_work(api, scene, graph) == login.id


@pytest.mark.parametrize("changed", [False, True])
async def test_a_login_goes_with_what_its_step_is_fed(
    api: httpx.AsyncClient, scene: Scene, changed: bool
) -> None:
    login = _password("smtp")
    graph = await _workflow(api, scene, SendEmailBlock().id, EMAIL, login)
    graph["links"].append(_link(graph, "two", "work", "config_#_smtp_server"))
    made = await api.put(
        f"/api/graphs/{graph['id']}", json=graph, headers=scene.person.headers()
    )
    assert made.status_code == 200, made.text
    graph = made.json()["graph"]
    _step(graph, "work")["input_default"].pop("credentials")
    if changed:
        _step(graph, "two")["input_default"]["format"] = "b.example"

    await _saves_as_otto(scene, graph, version=3)

    named = await _key_of_work(api, scene, graph, version=3)
    assert named == (None if changed else login.id)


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


def _asks(model: str | None) -> dict[str, Any]:
    return {"prompt": "Hi"} | ({"model": model} if model else {})


async def _workflow(
    api: httpx.AsyncClient,
    scene: Scene,
    block_id: str,
    values: dict[str, Any],
    credentials: Credentials,
    model_linked: bool = False,
) -> dict[str, Any]:
    """One with the connection in its step "work", as it is stored."""
    person = scene.person
    await _store(person).create(person.user_id, credentials)
    meta = credentials.model_dump(include={"id", "provider", "type", "title"})
    text = FillTextTemplateBlock().id
    graph: dict[str, Any] = {
        "name": "One step",
        "description": "Works",
        "nodes": [
            _node("work", block_id, {**values, "credentials": meta}),
            _node("first", text, {"values": {}, "format": OPENAI}),
            _node("one", text, {"values": {}, "format": OPENAI}),
            _node("two", text, {"values": {}, "format": ANTHROPIC}),
            _node("topic", AgentInputBlock().id, {"name": "Topic"}),
            _node("end", AgentOutputBlock().id, {"name": "Found"}),
        ],
        "links": [],
    }
    graph["links"] = [
        _link(graph, "first", "one", "values_#_word"),
        _link(graph, "one", "first", "values_#_again"),
    ]
    if model_linked:
        asked = {"prompt": "Which one?", "model": OPENAI, "credentials": meta}
        video = {"prompt": "A dog", "model": FalModel.VEO3.value}
        runs = {
            "user_id": person.user_id,
            "graph_id": scene.graph["id"],
            "graph_version": scene.graph["version"],
            "inputs": {},
            "input_schema": scene.graph["input_schema"],
            "output_schema": scene.graph["output_schema"],
        }
        graph["nodes"] += [
            _node("asked", AITextGeneratorBlock().id, asked),
            _node("video", AIVideoGeneratorBlock().id, video),
            _node("runs", AgentExecutorBlock().id, runs),
        ]
        graph["links"] += [
            _link(graph, "one", "work", "model"),
            _link(graph, "asked", "first", "values_#_asked", "response"),
            _link(graph, "video", "first", "values_#_video", "video_url"),
            _link(graph, "runs", "first", "values_#_runs", "Found"),
            _link(graph, "topic", "runs", "Topic", "result"),
        ]
    made = await api.post(
        "/api/graphs",
        json={"graph": graph, "source": "builder"},
        headers=person.headers(),
    )
    assert made.status_code == 200, made.text
    read = await api.get(
        f"/api/graphs/{made.json()['id']}/versions/1", headers=person.headers()
    )
    assert read.status_code == 200, read.text
    return read.json()


def _link(
    graph: dict[str, Any], source: str, sink: str, name: str, output: str = "output"
) -> dict[str, Any]:
    return {
        "source_id": _step(graph, source)["id"],
        "source_name": output,
        "sink_id": _step(graph, sink)["id"],
        "sink_name": name,
    }


async def _saves_as_otto(scene: Scene, graph: dict[str, Any], version: int = 2) -> None:
    """What `edit_agent` calls once it has checked what Otto wrote, which could move a
    step to another model."""
    saved, _ = await library_db.update_graph_in_library(
        Graph.model_validate(graph),
        scene.person.user_id,
        organization_id=scene.person.org_id,
        team_id=scene.person.team_id,
    )
    assert saved.version == version


async def _key_of_work(
    api: httpx.AsyncClient, scene: Scene, graph: dict[str, Any], version: int = 2
) -> str | None:
    read = await api.get(
        f"/api/graphs/{graph['id']}/versions/{version}", headers=scene.person.headers()
    )
    assert read.status_code == 200, read.text
    named = _step(read.json(), "work")["input_default"].get("credentials")
    return named["id"] if named else None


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


async def _edits(
    scene: Scene, written: dict[str, Any], graph_id: str | None = None
) -> dict[str, Any]:
    person = scene.person
    chat = await create_chat_session(
        person.user_id,
        dry_run=False,
        organization_id=person.org_id,
        team_id=person.team_id,
    )
    asked = {"agent_id": graph_id or scene.graph["id"], "agent_json": written}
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
