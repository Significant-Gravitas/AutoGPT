"""A workflow shared with another team runs on the key of whoever runs it, never
its owner's (SECRT-3068).

The owner builds a workflow in their team on their own Anthropic key and
shares it with a second team. A member of that team runs it with their own
key. The share and the start go through the handlers the API uses, and an
executor pod runs the node, as in the other tests here; the model it reaches is
a fake on localhost that notes the key each call carries. A grant row stored as
OWNER, from before a share could lend its owner's credentials no more, runs the
same way: a teammate who brings no key of their own never reaches the owner's
key, whether the run is refused at its start or its step fails, and the model
is never called.
"""

from uuid import uuid4

import pytest
from aiohttp import web
from autogpt_libs.auth.models import RequestContext
from pydantic import BaseModel, SecretStr

from backend.api.features.orgs import db as orgs_db
from backend.api.features.orgs import grant_routes
from backend.api.features.orgs.grant_model import CreateGrantRequest
from backend.blocks.llm import AITextGeneratorBlock, LLMModel
from backend.data import graph as graph_model
from backend.data.db import prisma
from backend.data.execution import (
    ExecutionStatus,
    GraphExecutionEntry,
    get_graph_execution,
)
from backend.data.model import APIKeyCredentials, CredentialsMetaInput
from backend.data.org_credit import OrgCreditModel
from backend.data.user import get_or_create_user, set_user_credentials
from backend.executor import utils as executor_utils
from backend.integrations.credential_scope import credential_scope
from backend.util.exceptions import GraphValidationError
from backend.util.test import SpinTestServer

from .agent_run_billing_test import MODEL, _run_on_an_executor_pod
from .provider import FakeAnthropic

OWNERS_SECRET = "sk-ant-owner-shared-e2e"  # pragma: allowlist secret
TEAMMATES_SECRET = "sk-ant-teammate-shared-e2e"  # pragma: allowlist secret


@pytest.mark.asyncio(loop_scope="session")
async def test_a_teammate_runs_a_shared_workflow_on_their_own_key(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
):
    org = await _organization(monkeypatch)
    await _share(org)

    async with _KeyRecordingAnthropic() as model:
        run = await _start_run(org, monkeypatch, key=org.teammates_key)
        await _run_on_an_executor_pod(run, model.url)

    assert model.keys == [TEAMMATES_SECRET]
    assert await _step_outcome(org.teammate, run) == (
        ExecutionStatus.COMPLETED,
        {"response": ["Hello!"]},
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_grant_stored_as_owner_never_lends_the_owners_key(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
):
    org = await _organization(monkeypatch)
    await prisma.agentgraphgrant.create(
        data={
            "agentGraphId": org.graph.id,
            "agentGraphVersion": org.graph.version,
            "principalType": "TEAM",
            "principalId": org.teammates_team,
            "capability": "EXECUTE",
            "credentialMode": "OWNER",
            "organizationId": org.id,
            "createdByUserId": org.owner,
        }
    )

    # Bringing no key of their own, the teammate can't use the owner's key,
    # which the step names. Today the start queues the run (the field is
    # optional) and the step fails; a start that refused the run would be as
    # good. Either way the model is never called.
    async with _KeyRecordingAnthropic() as model:
        try:
            run = await _start_run(org, monkeypatch, key=None)
        except GraphValidationError:
            run = None
        else:
            await _run_on_an_executor_pod(run, model.url)

    assert model.keys == []
    if run is not None:
        assert await _step_outcome(org.teammate, run) == (
            ExecutionStatus.FAILED,
            {
                "error": [
                    f"Credentials #{org.owners_key.id} for user #{org.teammate} "
                    "not found"
                ]
            },
        )

    async with _KeyRecordingAnthropic() as model:
        run = await _start_run(org, monkeypatch, key=org.teammates_key)
        await _run_on_an_executor_pod(run, model.url)

    assert model.keys == [TEAMMATES_SECRET]
    assert await _step_outcome(org.teammate, run) == (
        ExecutionStatus.COMPLETED,
        {"response": ["Hello!"]},
    )


class _KeyRecordingAnthropic(FakeAnthropic):
    """The fake model, noting the API key each call carries."""

    def __init__(self) -> None:
        super().__init__(tool_calls=0, tool_calls_fail=False)
        self.keys: list[str | None] = []

    async def _messages(self, request: web.Request) -> web.Response:
        self.keys.append(request.headers.get("x-api-key"))
        return await super()._messages(request)


class _Org(BaseModel):
    """An organization whose owner keeps a workflow in their own team, with a
    teammate in a second team; each has an Anthropic key of their own."""

    id: str
    owner: str
    teammate: str
    teammates_team: str
    owners_key: APIKeyCredentials
    teammates_key: APIKeyCredentials
    graph: graph_model.GraphModel


async def _organization(monkeypatch: pytest.MonkeyPatch) -> _Org:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    owner, teammate = await _user("owner"), await _user("teammate")
    org = await orgs_db.create_org("Shared key org", f"shared-key-{_hex()}", owner)
    await orgs_db.add_org_member(org.id, teammate)
    # Runs in a team organization bill its wallet.
    await OrgCreditModel(org.id).grant_credits(owner, 10_000, "shared key e2e")
    owners_team = await _team(org.id, owner)
    teammates_team = await _team(org.id, teammate)
    owners_key = _key("Owner's Anthropic key", OWNERS_SECRET)
    teammates_key = _key("Teammate's Anthropic key", TEAMMATES_SECRET)
    await set_user_credentials(owner, [owners_key], org.id)
    await set_user_credentials(teammate, [teammates_key], org.id)
    graph = await graph_model.create_graph(
        _ai_workflow(owners_key), owner, organization_id=org.id, team_id=owners_team
    )
    return _Org(
        id=org.id,
        owner=owner,
        teammate=teammate,
        teammates_team=teammates_team,
        owners_key=owners_key,
        teammates_key=teammates_key,
        graph=graph,
    )


async def _share(org: _Org) -> None:
    """The owner shares the workflow with the teammate's team, as the share
    dialog does: it may run it, and the request names no credential mode."""
    owner = RequestContext(
        user_id=org.owner,
        org_id=org.id,
        team_id=None,
        is_org_owner=True,
        is_org_admin=False,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )
    grant = await grant_routes.create_grant(
        org.id,
        org.graph.id,
        CreateGrantRequest(principal_id=org.teammates_team, capability="EXECUTE"),
        owner,
    )
    assert grant.credential_mode == "CONSUMER"


async def _start_run(
    org: _Org, monkeypatch: pytest.MonkeyPatch, *, key: APIKeyCredentials | None
) -> str:
    """The teammate starts a run in their team, picking *key* for the
    workflow's credentials as the run dialog does, and gets back the queued
    message the executor would receive."""
    queued: list[str] = []

    class _Queue:
        async def publish_message(self, *, message: str, **_: object) -> None:
            queued.append(message)

    async def _execution_queue() -> _Queue:
        return _Queue()

    monkeypatch.setattr(executor_utils, "get_async_execution_queue", _execution_queue)
    credentials_inputs = (
        {
            name: CredentialsMetaInput(
                id=key.id, provider=key.provider, type=key.type, title=key.title
            )
            for name in org.graph.regular_credentials_inputs
        }
        if key is not None
        else None
    )
    with credential_scope(org.id):
        await executor_utils.add_graph_execution(
            graph_id=org.graph.id,
            user_id=org.teammate,
            graph_version=org.graph.version,
            graph_credentials_inputs=credentials_inputs,
            organization_id=org.id,
            team_id=org.teammates_team,
        )
    (message,) = queued
    return message


async def _step_outcome(
    user_id: str, run_entry: str
) -> tuple[ExecutionStatus, dict[str, list]]:
    """How the run's one step ended, and what it put out (its response, or the
    error a person sees on the run)."""
    run = await get_graph_execution(
        user_id,
        GraphExecutionEntry.model_validate_json(run_entry).graph_exec_id,
        include_node_executions=True,
    )
    assert run is not None
    (step,) = run.node_executions
    outputs = {
        name: values
        for name, values in step.output_data.items()
        if name in ("response", "error")
    }
    return step.status, outputs


def _ai_workflow(key: APIKeyCredentials, model: LLMModel = MODEL) -> graph_model.Graph:
    """One AI block on *model*, using the key its builder picked."""
    node = graph_model.Node(
        block_id=AITextGeneratorBlock().id,
        input_default={
            "model": model.value,
            "prompt": "Say hello.",
            "credentials": {
                "id": key.id,
                "provider": key.provider,
                "type": key.type,
                "title": key.title,
            },
        },
    )
    return graph_model.Graph(
        name="Shared AI workflow",
        description="Says hello on the key its runner brings.",
        nodes=[node],
        links=[],
    )


def _key(title: str, secret: str) -> APIKeyCredentials:
    return APIKeyCredentials(
        provider="anthropic", api_key=SecretStr(secret), title=title
    )


async def _user(role: str) -> str:
    user = await get_or_create_user(
        {"sub": str(uuid4()), "email": f"shared-key-{role}-{_hex()}@example.com"}
    )
    return user.id


async def _team(organization_id: str, member_id: str) -> str:
    team = await prisma.team.create(
        data={"name": f"Shared key team {_hex()}", "orgId": organization_id}
    )
    await prisma.teammember.create(data={"teamId": team.id, "userId": member_id})
    return team.id


def _hex() -> str:
    return uuid4().hex[:12]
