"""An event Stripe or Telegram sends again starts its workflow once, through the real
app, database and Redis. Only the provider's API and the run queue are stood in for."""

import hashlib
import hmac
import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any, Literal
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from pydantic import SecretStr
from pytest_mock import MockerFixture

from backend.api.request_path.conftest import Account, Accounts
from backend.blocks import _base as blocks_base
from backend.blocks._base import Block
from backend.blocks.stripe.triggers import StripeSubscriptionTriggerBlock
from backend.blocks.telegram.triggers import TelegramMessageTriggerBlock
from backend.data import graph as graph_db
from backend.data.db import prisma
from backend.data.execution import GraphExecutionEntry
from backend.data.model import APIKeyCredentials
from backend.executor import utils as execution_utils
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.integrations.webhooks import _base as webhooks_base
from backend.integrations.webhooks import utils as webhook_utils
from backend.integrations.webhooks.stripe import StripeWebhooksManager
from backend.integrations.webhooks.telegram import TelegramWebhooksManager
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")

Provider = Literal["stripe", "telegram"]
SIGNING_SECRET = "whsec_test"  # pragma: allowlist secret
_TRIGGERS: dict[Provider, tuple[type[Block], dict[str, bool]]] = {
    "stripe": (StripeSubscriptionTriggerBlock, {"created": True}),
    "telegram": (TelegramMessageTriggerBlock, {"text": True}),
}


class RunQueue:
    """The runs handed to the executor, by the organization each one is in."""

    def __init__(self) -> None:
        self.down = False
        self.runs: list[str | None] = []

    async def publish_message(self, *, message: str, **_: Any) -> None:
        if self.down:
            raise ConnectionError("queue down")
        entry = GraphExecutionEntry.model_validate_json(message)
        self.runs.append(entry.execution_context.organization_id)


@pytest.fixture(autouse=True)
def queue(monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture) -> RunQueue:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    # Trigger steps are off where the server's address isn't configured.
    monkeypatch.setenv("PLATFORM_BASE_URL", "https://x.test")
    for module in (blocks_base, webhooks_base, webhook_utils):
        monkeypatch.setattr(module.app_config, "platform_base_url", "https://x.test")
    mocker.patch.object(execution_utils, "_require_run_entitlement", AsyncMock())
    mocker.patch.object(
        StripeWebhooksManager,
        "_register_webhook",
        AsyncMock(return_value=("we_1", {"signing_secret": SIGNING_SECRET})),
    )
    mocker.patch.object(
        TelegramWebhooksManager, "_register_webhook", AsyncMock(return_value=("", {}))
    )
    queue = RunQueue()
    mocker.patch.object(
        execution_utils, "get_async_execution_queue", AsyncMock(return_value=queue)
    )
    return queue


@pytest_asyncio.fixture(loop_scope="session")
async def person(accounts: Accounts) -> AsyncIterator[Account]:
    person = await accounts.personal()
    try:
        yield person
    finally:
        # A trigger holds on to its workflow, and its webhook to the person.
        await prisma.agentpreset.delete_many(where={"userId": person.user_id})
        await prisma.agentnode.update_many(
            where={"AgentGraph": {"is": {"userId": person.user_id}}},
            data={"webhookId": None},
        )
        await prisma.integrationwebhook.delete_many(where={"userId": person.user_id})


@pytest.mark.parametrize("attached_to", ["preset", "node"])
@pytest.mark.parametrize("provider", ["stripe", "telegram"])
async def test_an_event_sent_again_runs_the_workflow_once(
    api: httpx.AsyncClient,
    person: Account,
    queue: RunQueue,
    provider: Provider,
    attached_to: str,
):
    preset = await _trigger(api, person, person.headers(), provider)
    if attached_to == "node":
        await _attach_to_node(preset, provider)

    assert await _deliver(api, preset, provider, event=1) == 200
    assert await _deliver(api, preset, provider, event=1) == 200
    assert queue.runs == [person.org_id]

    assert await _deliver(api, preset, provider, event=2) == 200
    assert len(queue.runs) == 2


@pytest.mark.parametrize("provider", ["stripe", "telegram"])
async def test_an_event_that_reaches_two_workspaces_runs_once_in_each(
    api: httpx.AsyncClient,
    accounts: Accounts,
    person: Account,
    queue: RunQueue,
    provider: Provider,
):
    """One Stripe account or bot, connected in both."""
    org_id, team_id = await accounts.team_org(person)
    company = person.headers(org_id, team_id)
    presets = [
        await _trigger(api, person, headers, provider)
        for headers in (person.headers(), company)
    ]

    for _ in range(2):
        for preset in presets:
            assert await _deliver(api, preset, provider, event=1) == 200

    assert queue.runs == [person.org_id, org_id]


async def test_an_event_that_ran_nothing_runs_when_it_is_sent_again(
    api: httpx.AsyncClient, person: Account, queue: RunQueue
):
    """The trigger was off, and then the queue was down."""
    preset = await _trigger(api, person, person.headers(), "stripe")

    await _switch(api, person, preset, on=False)
    await _deliver(api, preset, "stripe", event=1)
    await _switch(api, person, preset, on=True)
    queue.down = True
    await _deliver(api, preset, "stripe", event=1)
    assert queue.runs == []

    queue.down = False
    assert await _deliver(api, preset, "stripe", event=1) == 200
    assert queue.runs == [person.org_id]


async def _trigger(
    api: httpx.AsyncClient,
    person: Account,
    headers: dict[str, str],
    provider: Provider,
) -> dict[str, Any]:
    """A workflow that starts on the provider's events, set up as its page does."""
    org_id, team_id = headers["X-Org-Id"], headers["X-Team-Id"]
    login = APIKeyCredentials(
        provider=provider, title="Mine", api_key=SecretStr(uuid.uuid4().hex)
    )
    await IntegrationCredentialsManager().scoped(org_id).create(person.user_id, login)
    block, events = _TRIGGERS[provider]
    graph = await graph_db.create_graph(
        graph_db.make_graph_model(
            graph_db.Graph(
                name="On event",
                description="",
                nodes=[graph_db.Node(block_id=block().id, input_default={})],
            ),
            person.user_id,
        ),
        person.user_id,
        organization_id=org_id,
        team_id=team_id,
    )
    await prisma.libraryagent.create(
        data={
            "userId": person.user_id,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "organizationId": org_id,
            "teamId": team_id,
        }
    )
    [login_field] = graph.credentials_input_schema["properties"]
    named = {"id": login.id, "provider": provider, "type": "api_key", "title": "Mine"}
    made = await api.post(
        "/api/library/presets/setup-trigger",
        json={
            "name": "On event",
            "graph_id": graph.id,
            "graph_version": graph.version,
            "trigger_config": {"events": events},
            "agent_credentials": {login_field: named},
        },
        headers=headers,
    )
    assert made.status_code == 200, made.text
    return made.json()


async def _attach_to_node(preset: dict[str, Any], provider: Provider) -> None:
    """As triggers were kept before presets had them, which some still are."""
    node = await prisma.agentnode.find_first_or_raise(
        where={"agentGraphId": preset["graph_id"]}
    )
    [login] = preset["credentials"].values()
    await prisma.agentnode.update(
        where={"id": node.id},
        data={
            "webhookId": preset["webhook_id"],
            "constantInput": SafeJson(
                {"events": _TRIGGERS[provider][1], "credentials": login}
            ),
        },
    )
    await prisma.agentpreset.delete(where={"id": preset["id"]})


async def _switch(
    api: httpx.AsyncClient, person: Account, preset: dict[str, Any], *, on: bool
) -> None:
    switched = await api.patch(
        f"/api/library/presets/{preset['id']}",
        json={"is_active": on},
        headers=person.headers(),
    )
    assert switched.status_code == 200, switched.text


async def _deliver(
    api: httpx.AsyncClient, preset: dict[str, Any], provider: Provider, *, event: int
) -> int:
    """Send the event as the provider would. The status it is answered with."""
    webhook = await prisma.integrationwebhook.find_unique_or_raise(
        where={"id": preset["webhook_id"]}
    )
    if provider == "stripe":
        body = json.dumps(
            {"id": f"evt_{event}", "type": "customer.subscription.created"}
        )
        sent_at = int(time.time())
        signature = hmac.new(
            SIGNING_SECRET.encode(), f"{sent_at}.{body}".encode(), hashlib.sha256
        ).hexdigest()
        headers = {"Stripe-Signature": f"t={sent_at},v1={signature}"}
    else:
        body = json.dumps({"update_id": event, "message": {"text": "hello"}})
        headers = {"X-Telegram-Bot-Api-Secret-Token": webhook.secret}
    answer = await api.post(
        f"/api/integrations/{provider}/webhooks/{webhook.id}/ingress",
        content=body,
        headers=headers,
    )
    return answer.status_code
