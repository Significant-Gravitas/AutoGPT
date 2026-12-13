"""A barrier call that isn't a checked write keeps the bounds it has always
had (`backend.data.checked_calls`), against Postgres: a provider that answers
a webhook registration late doesn't expire the barrier its call holds.

Setting up a webhook trigger registers the webhook with its provider while it
holds the scope's and the workflow's barrier. A checked write's transaction
outside a request is bounded at 30 s (shortened here to keep the test
short). If that bound applied to this call, a provider answering after it
would expire the transaction while the call went on: the webhook and the
preset would be written through other connections, and the call would then
fail at the commit, an error for a setup that happened. This call isn't a
checked write, so its transaction keeps its 31 minutes and it ends as it
always has.
"""

import asyncio
from collections.abc import AsyncIterator
from datetime import timedelta
from typing import Any

import pytest
import pytest_asyncio

from backend.api.features.library import triggers
from backend.api.request_path.conftest import Account, Accounts
from backend.blocks import _base as block_base
from backend.blocks.generic_webhook.triggers import GenericWebhookTriggerBlock
from backend.data import graph as graph_db
from backend.data import tenancy
from backend.data.db import prisma
from backend.integrations.webhooks import _base as webhooks_base

pytestmark = pytest.mark.asyncio(loop_scope="session")

# The bound outside a request, shortened, and a provider answering well after
# it: three times as long.
BOUND = timedelta(seconds=1)
PROVIDER_ANSWERS_AFTER_SECONDS = 3


class _Triggers(Accounts):
    """Accounts, and workflows a manual webhook starts; the presets and
    webhooks set up for them go first when the test ends."""

    def __init__(self) -> None:
        super().__init__()
        self.owners: list[str] = []

    async def webhook_workflow(
        self, account: Account, org_id: str, team_id: str
    ) -> str:
        """A workflow *account* made in the team, which a manual webhook
        starts, in their library."""
        graph = await graph_db.create_graph(
            graph_db.make_graph_model(
                graph_db.Graph(
                    name="Inbound webhook",
                    description="",
                    nodes=[graph_db.Node(block_id=GenericWebhookTriggerBlock().id)],
                    links=[],
                ),
                account.user_id,
            ),
            account.user_id,
            organization_id=org_id,
            team_id=team_id,
        )
        await prisma.libraryagent.create(
            data={
                "userId": account.user_id,
                "agentGraphId": graph.id,
                "agentGraphVersion": graph.version,
                "organizationId": org_id,
                "teamId": team_id,
            }
        )
        self.owners.append(account.user_id)
        return graph.id

    async def clean_up(self) -> None:
        await prisma.agentpreset.delete_many(where={"userId": {"in": self.owners}})
        await prisma.integrationwebhook.delete_many(
            where={"userId": {"in": self.owners}}
        )
        await super().clean_up()


@pytest_asyncio.fixture(loop_scope="session")
async def accounts() -> AsyncIterator[_Triggers]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    block = GenericWebhookTriggerBlock()
    await prisma.agentblock.upsert(
        where={"id": block.id},
        data={
            "create": {
                "id": block.id,
                "name": block.name,
                "inputSchema": "{}",
                "outputSchema": "{}",
            },
            "update": {},
        },
    )
    made = _Triggers()
    try:
        yield made
    finally:
        try:
            await made.clean_up()
        finally:
            if connected_here:
                await prisma.disconnect()


@pytest.fixture(autouse=True)
def webhooks_enabled(monkeypatch: pytest.MonkeyPatch) -> None:
    # Trigger blocks and webhooks need a platform URL, which CI doesn't set.
    for config in (block_base.app_config, webhooks_base.app_config):
        monkeypatch.setattr(config, "platform_base_url", "https://example.com")


@pytest.mark.parametrize("who", ["personal owner", "team org member"])
async def test_a_provider_answering_after_the_bound_doesnt_expire_the_barrier(
    accounts: _Triggers, monkeypatch: pytest.MonkeyPatch, who: str
):
    """Called as it is today, outside a request and not as a checked write,
    the setup holds the scope's and the workflow's barrier, for a personal
    owner as for a team member; either way the slow registration ends in a
    stored preset, and the call returns it."""
    monkeypatch.setattr(tenancy, "TRANSACTION_TIMEOUT", BOUND)
    register = triggers.setup_webhook_for_block

    async def slow_provider(**kwargs: Any):
        await asyncio.sleep(PROVIDER_ANSWERS_AFTER_SECONDS)
        return await register(**kwargs)

    monkeypatch.setattr(triggers, "setup_webhook_for_block", slow_provider)
    me = await accounts.personal()
    org_id, team_id = me.org_id, me.team_id
    if who == "team org member":
        owner = await accounts.personal()
        org_id, team_id = await accounts.team_org(owner)
        await accounts.join(me, org_id, team_id)
    graph_id = await accounts.webhook_workflow(me, org_id, team_id)

    preset = await triggers.setup_triggered_preset(
        user_id=me.user_id,
        graph_id=graph_id,
        graph_version=1,
        name="Inbound webhook",
        description="",
        trigger_config={"constants": {"source": "sales"}},
        agent_credentials={},
        organization_id=org_id,
        team_id=team_id,
    )

    stored = await prisma.agentpreset.find_unique_or_raise(where={"id": preset.id})
    assert stored.webhookId is not None
    assert (stored.organizationId, stored.teamId) == (org_id, team_id)
