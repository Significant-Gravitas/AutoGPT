"""A connection the organization owns serves only its active members, end to
end on the real app and Postgres: a run the web app starts, a run a key of the
External API starts (v2, and the key check the MCP server makes), and the
credential read that a run's validation and each of its nodes make. An active
member's runs use it. Once the member is suspended or their membership has
ended, and for someone who never joined, each of those refuses and no run is
made.

The web app's request and the key refuse someone who isn't an active member
before a run looks for a connection, as the scheduler and the executor do
before a run starts. The connection's own check
(`ownership.shared_role_refusal`), which a run's validation and its executor's
credential read make every time they look for the connection, refuses on its
own as well: the last two checks ask it directly, as a run already under way
does at its next node.

Only the run queue is stubbed, so no executor picks a run up.
"""

from typing import Literal
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from autogpt_libs.auth.models import RequestContext
from prisma.enums import APIKeyPermission
from pydantic import BaseModel, SecretStr
from pytest_mock import MockerFixture

from backend.api.external.v2 import tenancy as v2_tenancy
from backend.api.external.v2.mcp_server import ExternalAPITokenVerifier
from backend.api.features.integrations import shared_credentials_routes as routes
from backend.api.request_path.conftest import Account, Accounts
from backend.blocks.tavily.search import TavilySearchBlock
from backend.data import graph as graph_db
from backend.data.auth import api_key
from backend.data.db import prisma
from backend.data.model import APIKeyCredentials, CredentialsMetaInput
from backend.data.user import set_user_credentials
from backend.executor import manager
from backend.executor import utils as execution_utils
from backend.executor.run_credentials import read_run_credentials
from backend.executor.utils import (
    CRED_ERR_UNKNOWN_PREFIX,
    _run_credentials,
    _validate_node_input_credentials,
)
from backend.integrations.credential_scope import credential_scope
from backend.integrations.creds_manager import IntegrationCredentialsManager

pytestmark = pytest.mark.asyncio(loop_scope="session")

SECRET = "tvly-org-secret-5678"
Standing = Literal["active", "suspended", "removed", "never joined"]


class _Workflow(BaseModel):
    graph_id: str
    version: int
    node_id: str
    library_agent_id: str


@pytest.mark.parametrize("standing", ["active", "suspended", "removed", "never joined"])
async def test_an_organizations_connection_serves_only_its_active_members(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    standing: Standing,
):
    """A member made a workflow whose node uses the organization's
    connection, and a key, while active; then *standing* is theirs, or the
    caller is someone who never joined."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    # The plan isn't what this is about.
    monkeypatch.setattr(v2_tenancy, "enforce_entitlement", AsyncMock())
    queue = MagicMock(publish_message=AsyncMock())
    mocker.patch.object(
        execution_utils, "get_async_execution_queue", AsyncMock(return_value=queue)
    )
    owner, member = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(member, org_id, team_id)
    key = await _the_organizations_connection(owner, org_id)
    workflow = await _workflow_using(member, org_id, team_id, key.id)
    plaintext = await _a_key(member, org_id, team_id)

    caller = member
    if standing == "never joined":
        caller = await accounts.personal()
    elif standing != "active":
        await prisma.orgmember.update_many(
            where={"orgId": org_id, "userId": member.user_id},
            data={"status": "SUSPENDED" if standing == "suspended" else "REMOVED"},
        )

    started = await api.post(
        f"/api/graphs/{workflow.graph_id}/execute/{workflow.version}",
        headers=caller.headers(org_id, team_id),
        json={"inputs": {}, "credentials_inputs": {}},
    )
    validated = await _validation_errors(workflow, caller.user_id, org_id, key.id)
    read = await _node_reads(caller.user_id, org_id, key)

    if standing == "active":
        assert started.status_code == 200, started.text
        assert validated == {}
        assert read == SECRET
    else:
        assert started.status_code == 403, started.text
        assert validated == {
            workflow.node_id: {"credentials": f"{CRED_ERR_UNKNOWN_PREFIX}{key.id}"}
        }
        assert read is None

    if standing != "never joined":
        ran = await api.post(
            f"/api/v2/library/agents/{workflow.library_agent_id}/runs",
            headers={"X-API-Key": plaintext},
            json={"inputs": {}},
        )
        verified = await ExternalAPITokenVerifier().verify_token(plaintext)
        if standing == "active":
            assert ran.status_code == 202, ran.text
            assert verified is not None
        else:
            assert ran.status_code == 403, ran.text
            assert verified is None

    runs = await prisma.agentgraphexecution.count(
        where={"agentGraphId": workflow.graph_id}
    )
    assert runs == (2 if standing == "active" else 0)
    assert queue.publish_message.await_count == runs


async def _the_organizations_connection(
    owner: Account, org_id: str
) -> APIKeyCredentials:
    """A Tavily key the owner added and gave to the organization's home."""
    key = APIKeyCredentials(
        provider="tavily", api_key=SecretStr(SECRET), title="Organization's Tavily"
    )
    await set_user_credentials(owner.user_id, [key], org_id)
    await routes.give_credential(
        RequestContext(
            user_id=owner.user_id,
            org_id=org_id,
            team_id=None,
            is_org_owner=True,
            is_org_admin=True,
            is_org_billing_manager=False,
            is_team_admin=False,
            is_team_billing_manager=False,
            seat_status="ACTIVE",
        ),
        key.id,
        routes.GiveCredentialRequest(team_id=None),
    )
    return key


async def _workflow_using(
    member: Account, org_id: str, team_id: str, credentials_id: str
) -> _Workflow:
    """A workflow *member* made in *team_id*, one search node naming the
    connection, with their library entry for it. The request path's cleanup
    removes both with the organization."""
    graph = await graph_db.create_graph(
        graph_db.make_graph_model(
            graph_db.Graph(
                name="Organization connection",
                description="",
                nodes=[
                    graph_db.Node(
                        block_id=TavilySearchBlock().id,
                        input_default={
                            "query": "membership",
                            "credentials": _meta(credentials_id).model_dump(),
                        },
                    )
                ],
            ),
            member.user_id,
        ),
        member.user_id,
        organization_id=org_id,
        team_id=team_id,
    )
    entry = await prisma.libraryagent.create(
        data={
            "userId": member.user_id,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "organizationId": org_id,
            "teamId": team_id,
        }
    )
    return _Workflow(
        graph_id=graph.id,
        version=graph.version,
        node_id=graph.nodes[0].id,
        library_agent_id=entry.id,
    )


async def _a_key(member: Account, org_id: str, team_id: str) -> str:
    """A key of *member*'s with every permission, acting in *team_id*."""
    _, plaintext = await api_key.create_api_key(
        name="organization connection",
        user_id=member.user_id,
        permissions=list(APIKeyPermission),
        organization_id=org_id,
        team_id_restriction=team_id,
    )
    return plaintext


async def _validation_errors(
    workflow: _Workflow, user_id: str, org_id: str, credentials_id: str
) -> dict[str, dict[str, str]]:
    """What a run of *user_id*'s in *org_id* finds wrong with the workflow's
    connection as it starts, as the web app, the External API and the
    scheduler each start one."""
    graph = await graph_db.get_graph(
        workflow.graph_id,
        workflow.version,
        user_id=None,
        skip_access_check=True,
    )
    assert graph is not None
    with credential_scope(org_id):
        errors, _ = await _validate_node_input_credentials(
            graph, user_id, user_credentials=_run_credentials(user_id, org_id)
        )
    return dict(errors)


async def _node_reads(user_id: str, org_id: str, key: APIKeyCredentials) -> str | None:
    """The secret a node of *user_id*'s run in *org_id* reads for the
    connection, as the executor reads it; None when it can't."""
    try:
        with credential_scope(org_id):
            (credentials, _), _ = await read_run_credentials(
                lambda creds_manager, store_key: manager._get_node_credentials(
                    creds_manager, store_key, _meta(key.id)
                ),
                IntegrationCredentialsManager(),
                user_id=user_id,
                organization_id=org_id,
                credentials_id=key.id,
            )
    except ValueError:
        return None
    assert isinstance(credentials, APIKeyCredentials)
    return credentials.api_key.get_secret_value()


def _meta(credentials_id: str) -> CredentialsMetaInput:
    return CredentialsMetaInput(id=credentials_id, provider="tavily", type="api_key")
