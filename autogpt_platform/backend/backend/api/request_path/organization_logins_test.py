"""A person's own login, connected in a company organization, works in every way a
workflow there is saved and started: in the builder, through an API key, by Otto,
by hand, on a schedule and from a webhook.

Each person here also has a login in their personal organization, which must never
be the one that is found.
"""

import asyncio
import logging
import uuid
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from prisma.enums import APIKeyPermission
from pydantic import BaseModel, SecretStr
from pytest_mock import MockerFixture

from backend.api.features.account_deletion import connected_apps
from backend.api.features.anthropic_relay import routes as anthropic_relay
from backend.api.features.integrations.router import Disconnected
from backend.api.request_path.conftest import Account, Accounts
from backend.blocks import _base as blocks_base
from backend.blocks.claude_code import ClaudeCodeBlock
from backend.blocks.generic_webhook.triggers import GenericWebhookTriggerBlock
from backend.blocks.github.issues import GithubListIssuesBlock
from backend.blocks.google import sheets
from backend.blocks.io import AgentInputBlock, AgentOutputBlock
from backend.copilot import tools
from backend.copilot.model import create_chat_session
from backend.copilot.tools import create_agent, edit_agent, run_agent
from backend.data import graph as graph_db
from backend.data import tenancy
from backend.data.auth.api_key import create_api_key
from backend.data.db import prisma
from backend.data.execution import GraphExecutionEntry
from backend.data.model import (
    APIKeyCredentials,
    Credentials,
    CredentialsMetaInput,
    OAuth2Credentials,
)
from backend.executor import scheduler
from backend.executor import utils as execution_utils
from backend.integrations import credential_scope
from backend.integrations.claude_code_relay import RelayGrant
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.integrations.webhooks import _base as webhooks_base
from backend.integrations.webhooks import utils as webhook_utils
from backend.util.json import loads

pytestmark = pytest.mark.asyncio(loop_scope="session")


class Scene(BaseModel):
    """A member of a company organization, with a login there, and another one in
    their personal organization."""

    person: Account
    org_id: str
    team_id: str
    here: str
    elsewhere: str

    @property
    def headers(self) -> dict[str, str]:
        return self.person.headers(self.org_id, self.team_id)


@pytest.fixture(autouse=True)
def app_settings(monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "false")
    mocker.patch.object(run_agent, "_safe_link_to_chat_share", AsyncMock())
    for tool in (create_agent, edit_agent):
        mocker.patch.object(
            tool, "require_library_check", return_value=None, create=True
        )
    # These steps are off where Google, or the server's address, isn't configured.
    for module in (blocks_base, webhooks_base, webhook_utils):
        monkeypatch.setattr(module.app_config, "platform_base_url", "https://x.test")
    mocker.patch.object(sheets, "GOOGLE_SHEETS_DISABLED", False)
    mocker.patch.object(execution_utils, "_require_run_entitlement", AsyncMock())


@pytest.fixture(autouse=True)
def started(mocker: MockerFixture) -> list[GraphExecutionEntry]:
    """The runs handed to the executor."""
    entries: list[GraphExecutionEntry] = []

    async def publish(*, message: str, **_: Any) -> None:
        entries.append(GraphExecutionEntry.model_validate_json(message))

    mocker.patch.object(
        execution_utils,
        "get_async_execution_queue",
        AsyncMock(return_value=MagicMock(publish_message=publish)),
    )
    return entries


@pytest_asyncio.fixture(loop_scope="session")
async def scene(accounts: Accounts) -> AsyncIterator[Scene]:
    owner, person = await accounts.personal(), await accounts.personal()
    org_id, general = await accounts.team_org(owner)
    await accounts.join(person, org_id, general)
    here = await _connect(person, org_id, _key_of("github"))
    elsewhere = await _connect(person, person.org_id, _key_of("github"))
    try:
        yield Scene(
            person=person,
            org_id=org_id,
            team_id=general,
            here=here,
            elsewhere=elsewhere,
        )
    finally:
        # A trigger holds on to its workflow, and its webhook to the person.
        await prisma.agentpreset.delete_many(where={"organizationId": org_id})
        await prisma.integrationwebhook.delete_many(where={"userId": person.user_id})


# ------------------------------------------------------------------- saving it


@pytest.mark.parametrize("way", ["builder", "v1", "v2"])
async def test_a_step_keeps_its_login_when_the_workflow_is_made(
    api: httpx.AsyncClient, scene: Scene, way: str
) -> None:
    steps = [_github_step(scene.here), _github_step(scene.here, optional=True)]

    refused, graph_id = await _make(api, scene, way, *steps)

    assert refused is None
    assert await _logins(graph_id, 1) == [scene.here, scene.here]


@pytest.mark.parametrize("way", ["builder", "v2"])
async def test_a_step_keeps_its_login_when_a_new_version_is_saved(
    api: httpx.AsyncClient, scene: Scene, way: str
) -> None:
    _, graph_id = await _make(api, scene, "builder", _github_step(None))
    steps = [_github_step(scene.here), _github_step(scene.here, optional=True)]

    refused = await _save(api, scene, way, graph_id, *steps)

    assert refused is None
    assert await _logins(graph_id, 2) == [scene.here, scene.here]


async def test_a_draft_keeps_its_picked_file_and_a_version_can_be_turned_on(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    login = await _google_login(scene)
    _, graph_id = await _make(api, scene, "builder", _github_step(None))

    for version, active in ((2, False), (3, True)):
        body = _workflow(_sheet_step(login), _github_step(scene.here), is_active=active)
        saved = await api.put(
            f"/api/graphs/{graph_id}",
            json={**body, "id": graph_id, "version": version},
            headers=scene.headers,
        )
        assert saved.status_code == 200, saved.text
        assert await _picked_with(graph_id, version) == [login]

    turned_on = await api.put(
        f"/api/graphs/{graph_id}/versions/active",
        json={"active_graph_version": 2},
        headers=scene.headers,
    )
    assert turned_on.status_code == 200, turned_on.text


async def test_ottos_save_keeps_a_picked_file_and_a_login(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """Otto leaves out a login under the name "credentials", for the person to
    pick; other names, and picked files, are saved."""
    login = await _google_login(scene)
    keys = {
        f"{provider}_credentials": _named(
            await _connect(scene.person, scene.org_id, _key_of(provider)), provider
        )
        for provider in ("e2b", "anthropic")
    }
    code = graph_db.Node(
        block_id=ClaudeCodeBlock().id, input_default={"prompt": "Hi", **keys}
    )

    refused, graph_id = await _make(api, scene, "otto", _sheet_step(login), code)
    assert refused is None
    assert await _picked_with(graph_id, 1) == [login]
    refused = await _save(api, scene, "otto", graph_id, _sheet_step(login), code)
    assert refused is None
    assert await _picked_with(graph_id, 2) == [login]
    [stored] = [s for s in await _steps_of(graph_id, 2) if "prompt" in s]
    assert {name: stored[name]["id"] for name in keys} == {
        name: named["id"] for name, named in keys.items()
    }

    away = await _connect(scene.person, scene.person.org_id, _key_of("e2b"))
    code.input_default["e2b_credentials"] = _named(away, "e2b")
    refused, _ = await _make(api, scene, "otto", code)
    assert refused and "connected in another of your organizations" in refused


@pytest.mark.parametrize("way", ["builder", "v2"])
async def test_a_login_of_another_organization_is_refused_by_name(
    api: httpx.AsyncClient, scene: Scene, way: str
) -> None:
    refused, _ = await _make(api, scene, way, _github_step(scene.elsewhere))

    assert refused is not None
    assert "connected in another of your organizations" in refused
    assert not await prisma.agentgraph.count(where={"organizationId": scene.org_id})


async def test_the_personal_organization_goes_by_its_own_logins(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    at_home = scene.model_copy(
        update={"org_id": scene.person.org_id, "team_id": scene.person.team_id}
    )
    refused, graph_id = await _make(
        api, at_home, "builder", _github_step(scene.elsewhere)
    )
    assert refused is None
    assert await _logins(graph_id, 1) == [scene.elsewhere]
    refused, _ = await _make(api, at_home, "builder", _github_step(scene.here))
    assert refused and "connected in another of your organizations" in refused


# ----------------------------------------------------------------- starting it


@pytest.mark.parametrize("login", ["in the step", "with the run"])
@pytest.mark.parametrize("way", ["by hand", "schedule", "webhook", "otto"])
async def test_it_starts_with_the_login_connected_there(
    api: httpx.AsyncClient,
    scene: Scene,
    started: list[GraphExecutionEntry],
    way: str,
    login: str,
) -> None:
    in_step = login == "in the step"
    steps = [_github_step(scene.here if in_step else None)]
    if way == "webhook":
        steps.append(graph_db.Node(block_id=GenericWebhookTriggerBlock().id))
    refused, graph_id = await _make(api, scene, "builder", *steps)
    assert refused is None
    asked = {} if in_step else await _asked(scene, graph_id, scene.here)

    await _start(api, scene, way, graph_id, asked)

    [run] = started
    assert (run.graph_id, run.execution_context.organization_id) == (
        graph_id,
        scene.org_id,
    )


async def test_a_login_of_another_organization_starts_nothing_on_a_schedule(
    api: httpx.AsyncClient, scene: Scene, started: list[GraphExecutionEntry]
) -> None:
    _, graph_id = await _make(api, scene, "builder", _github_step(None))
    asked = await _asked(scene, graph_id, scene.elsewhere)

    await _tick(scene, graph_id, asked)

    assert started == []


async def test_a_step_otto_runs_itself_uses_the_login_connected_there(
    scene: Scene, mocker: MockerFixture
) -> None:
    used: list[Credentials] = []

    async def list_issues(credentials: Credentials, *_: Any, **__: Any) -> list[dict]:
        used.append(credentials)
        return [{"title": "One", "url": "https://github.com/acme/site/issues/1"}]

    mocker.patch.object(GithubListIssuesBlock, "list_issues", staticmethod(list_issues))

    answer = await _otto(
        scene,
        f"block:{GithubListIssuesBlock().id}",
        repo_url="https://github.com/acme/site",
    )

    assert [c.id for c in used] == [scene.here], answer


# -------------------------------------------------------------------- the rest


async def test_closing_the_account_disconnects_the_logins_of_every_organization(
    scene: Scene, mocker: MockerFixture
) -> None:
    revoked = mocker.patch.object(
        connected_apps,
        "delete_and_revoke_credentials",
        AsyncMock(return_value=Disconnected(revoked=None)),
    )

    await connected_apps.revoke_connected_apps(scene.person.user_id)

    asked = {call.args[1].id for call in revoked.await_args_list}
    assert asked == {scene.here, scene.elsewhere}


async def test_the_claude_code_relay_finds_the_key_where_the_run_is(
    scene: Scene,
) -> None:
    key = _key_of("anthropic")
    grant = RelayGrant(
        user_id=scene.person.user_id,
        credentials_id=await _connect(scene.person, scene.org_id, key),
        organization_id=scene.org_id,
    )

    found = await anthropic_relay._run_credential(grant)
    at_home = grant.model_copy(update={"organization_id": None})

    assert found is not None and found.id == key.id
    assert await anthropic_relay._run_credential(at_home) is None


async def test_a_read_that_names_no_organization_is_logged(
    scene: Scene, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(credential_scope, "_logged_places", set())
    store = IntegrationCredentialsManager().store
    user_id = scene.person.user_id

    with caplog.at_level(logging.ERROR):
        await store.scoped(None).get_all_creds(user_id)
        with credential_scope.credential_scope(None):
            await store.get_all_creds(user_id)
        assert not caplog.records
        for _ in range(2):
            await store.get_all_creds(user_id)

    [said] = [r.getMessage() for r in caplog.records]
    assert "no organization named, at organization_logins_test.py" in said


# --------------------------------------------------------------------- helpers


# The input and the output Otto must give every workflow.
_OTTOS_ENDS = [
    graph_db.Node(block_id=AgentInputBlock().id, input_default={"name": "topic"}),
    graph_db.Node(block_id=AgentOutputBlock().id, input_default={"name": "issues"}),
]


def _key_of(provider: str) -> APIKeyCredentials:
    return APIKeyCredentials(
        provider=provider, title="Mine", api_key=SecretStr(f"{provider}-key")
    )


async def _connect(
    person: Account, organization_id: str, login: APIKeyCredentials | OAuth2Credentials
) -> str:
    manager = IntegrationCredentialsManager().scoped(organization_id)
    await manager.create(person.user_id, login)
    return login.id


def _github_step(login: str | None, *, optional: bool = False) -> graph_db.Node:
    asked: dict[str, Any] = {"repo_url": "https://github.com/acme/site"}
    if login is not None:
        asked["credentials"] = _named(login)
    return graph_db.Node(
        block_id=GithubListIssuesBlock().id,
        input_default=asked,
        metadata={"credentials_optional": True} if optional else {},
    )


def _named(login: str, provider: str = "github") -> dict[str, str]:
    return {"id": login, "provider": provider, "type": "api_key", "title": "Mine"}


async def _google_login(scene: Scene) -> str:
    google = OAuth2Credentials(
        provider="google",
        title="Drive",
        access_token=SecretStr("token"),
        scopes=["https://www.googleapis.com/auth/drive.file"],
    )
    return await _connect(scene.person, scene.org_id, google)


def _sheet_step(login: str) -> graph_db.Node:
    """A step on a file picked with *login*."""
    file = {"id": "f1", "name": "Plan", "_credentials_id": login}
    return graph_db.Node(
        block_id=sheets.GoogleSheetsReadBlock().id,
        input_default={"spreadsheet": file, "range": "A1:B2"},
    )


async def _picked_with(graph_id: str, version: int) -> list[str | None]:
    steps = [s for s in await _steps_of(graph_id, version) if "range" in s]
    return [(step.get("spreadsheet") or {}).get("_credentials_id") for step in steps]


def _workflow(*steps: graph_db.Node, is_active: bool = True) -> dict[str, Any]:
    graph = graph_db.Graph(
        name="Issue digest", description="", nodes=list(steps), is_active=is_active
    )
    return graph.model_dump(mode="json")


async def _make(
    api: httpx.AsyncClient, scene: Scene, way: str, *steps: graph_db.Node
) -> tuple[str | None, str]:
    """What the refusal says, if it was refused, and the new workflow's id."""
    body = _workflow(*steps)
    if way == "otto":
        body = _workflow(*steps, *_OTTOS_ENDS)
        answer = await _otto(scene, "tool:create_agent", agent_json=body)
        return _refusal(answer), answer.get("agent_id", "")
    if way == "builder":
        made = await api.post(
            "/api/graphs",
            json={"graph": body, "source": "builder"},
            headers=scene.headers,
        )
    else:
        path = {"v1": "/external-api/v1/graphs", "v2": "/api/v2/graphs"}[way]
        made = await api.post(path, json=body, headers=await _key(scene))
    return None if made.is_success else made.text, made.json().get("id", "")


async def _save(
    api: httpx.AsyncClient,
    scene: Scene,
    way: str,
    graph_id: str,
    *steps: graph_db.Node,
) -> str | None:
    body = {**_workflow(*steps), "id": graph_id, "version": 2}
    if way == "otto":
        body = {**_workflow(*steps, *_OTTOS_ENDS), "id": graph_id, "version": 2}
        answer = await _otto(
            scene, "tool:edit_agent", agent_id=graph_id, agent_json=body
        )
        return _refusal(answer)
    path, headers = f"/api/graphs/{graph_id}", scene.headers
    if way == "v2":
        path, headers = f"/api/v2/graphs/{graph_id}", await _key(scene)
    saved = await api.put(path, json=body, headers=headers)
    return None if saved.is_success else saved.text


def _refusal(answer: dict[str, Any]) -> str | None:
    if answer["type"] == "error":
        return f"{answer['message']} {answer.get('details') or ''}"
    return None


async def _key(scene: Scene) -> dict[str, str]:
    _, plaintext = await create_api_key(
        name="logins",
        user_id=scene.person.user_id,
        permissions=list(APIKeyPermission),
        organization_id=scene.org_id,
        team_id_restriction=scene.team_id,
    )
    return {"X-API-Key": plaintext}


async def _otto(scene: Scene, capability: str, **asked: Any) -> dict[str, Any]:
    """*capability* as Otto runs it in a chat of the person's there."""
    chat = await create_chat_session(
        scene.person.user_id,
        dry_run=False,
        organization_id=scene.org_id,
        team_id=scene.team_id,
    )
    # As once it has read the guide and looked for one that exists.
    chat.guide_in_system_prompt = True
    answered = await tools.execute_tool(
        "run_capability",
        {"id": capability, "input": asked},
        scene.person.user_id,
        chat,
        "call",
        disabled_groups=(),
        disabled_tools=(),
    )
    return loads(str(answered.output))


async def _steps_of(graph_id: str, version: int) -> list[dict[str, Any]]:
    nodes = await prisma.agentnode.find_many(
        where={"agentGraphId": graph_id, "agentGraphVersion": version}
    )
    return [dict(node.constantInput) for node in nodes]


async def _logins(graph_id: str, version: int) -> list[str | None]:
    """The login stored in each GitHub step of the version."""
    steps = [s for s in await _steps_of(graph_id, version) if "repo_url" in s]
    return [step.get("credentials", {}).get("id") for step in steps]


async def _asked(scene: Scene, graph_id: str, login: str) -> dict[str, Any]:
    """The login as the run form sends it, for the step that asks for one."""
    graph = await graph_db.get_graph(
        graph_id,
        1,
        user_id=scene.person.user_id,
        organization_id=scene.org_id,
        team_id=scene.team_id,
    )
    assert graph is not None
    [field] = graph.aggregate_credentials_inputs()
    return {field: _named(login)}


async def _start(
    api: httpx.AsyncClient,
    scene: Scene,
    way: str,
    graph_id: str,
    asked: dict[str, Any],
) -> None:
    if way == "by hand":
        run = await api.post(
            f"/api/graphs/{graph_id}/execute/1",
            json={"inputs": {}, "credentials_inputs": asked},
            headers=scene.headers,
        )
        assert run.status_code == 200, run.text
    elif way == "schedule":
        await _create_schedule(scene, graph_id, asked)
        await _tick(scene, graph_id, asked)
    elif way == "webhook":
        await _deliver(api, scene, graph_id, asked)
    else:
        answer = await _otto(
            scene, "tool:run_agent", library_agent_id=graph_id, use_defaults=True
        )
        assert answer["type"] == "execution_started", answer


async def _create_schedule(scene: Scene, graph_id: str, asked: dict[str, Any]) -> None:
    """As the scheduler's own process does it: outside any request."""
    loop = asyncio.get_running_loop()
    jobs = MagicMock()
    jobs._replayed_graph_schedule.return_value = None

    def run_async(call: Any, *_: Any, **__: Any) -> Any:
        return asyncio.run_coroutine_threadsafe(call, loop).result(60)

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(scheduler, "run_async", run_async)
        patched.setattr(scheduler, "_resolve_timezone", lambda *_: "UTC")
        for after in (
            "_require_creator_may_run_it",
            "_record_graph_schedule_created",
            "GraphExecutionJobInfo",
        ):
            patched.setattr(scheduler, after, MagicMock())
        await asyncio.to_thread(
            scheduler.Scheduler.add_graph_execution_schedule,
            jobs,
            user_id=scene.person.user_id,
            graph_id=graph_id,
            graph_version=1,
            cron="0 9 * * *",
            input_data={},
            input_credentials={
                field: CredentialsMetaInput.model_validate(login)
                for field, login in asked.items()
            },
            name="Daily",
            organization_id=scene.org_id,
            team_id=scene.team_id,
        )
    jobs._persist_schedule.assert_called_once()


async def _tick(scene: Scene, graph_id: str, asked: dict[str, Any]) -> None:
    db = MagicMock(
        has_live_resource_access=tenancy.has_live_resource_access,
        increment_onboarding_runs=AsyncMock(),
    )
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(scheduler, "get_database_manager_async_client", lambda: db)
        for asks in ("_paused_for_an_ended_plan", "background_start_refusal"):
            patched.setattr(scheduler, asks, AsyncMock(return_value=None))
        patched.setattr(
            scheduler,
            "schedule_skips",
            MagicMock(note_run_started=AsyncMock(), skip_invalid_run=AsyncMock()),
        )
        await scheduler._execute_graph(
            schedule_id=str(uuid.uuid4()),
            user_id=scene.person.user_id,
            graph_id=graph_id,
            graph_version=1,
            agent_name="Daily",
            cron="0 9 * * *",
            input_data={},
            input_credentials=asked,
            organization_id=scene.org_id,
            team_id=scene.team_id,
        )


async def _deliver(
    api: httpx.AsyncClient, scene: Scene, graph_id: str, asked: dict[str, Any]
) -> None:
    """A trigger set up on the workflow's page, then an event, which arrives with
    nobody signed in."""
    made = await api.post(
        "/api/library/presets/setup-trigger",
        json={
            "name": "On event",
            "graph_id": graph_id,
            "graph_version": 1,
            "trigger_config": {"constants": {}},
            "agent_credentials": asked,
        },
        headers=scene.headers,
    )
    assert made.status_code == 200, made.text
    sent = await api.post(
        f"/api/integrations/generic_webhook/webhooks/{made.json()['webhook_id']}/ingress",
        json={"message": "hello"},
    )
    assert sent.is_success, sent.text
