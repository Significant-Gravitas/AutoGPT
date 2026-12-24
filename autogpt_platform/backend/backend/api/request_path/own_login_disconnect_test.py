"""A person can always disconnect their own login, whatever their role where a
trigger uses it, from Settings and by closing their account.
"""

import hashlib
import hmac
import logging
import uuid
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from pydantic import BaseModel, ConfigDict, SecretStr
from pytest_mock import MockerFixture

from backend.api.features.account_deletion import connected_apps
from backend.api.features.integrations import router
from backend.api.features.orgs import team_db
from backend.api.request_path.conftest import Account, Accounts
from backend.data import graph as graph_db
from backend.data.db import prisma
from backend.data.model import APIKeyCredentials
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.integrations.webhooks.github import GithubWebhooksManager
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")


class Provider(BaseModel):
    """What GitHub was asked to end."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    revoke: AsyncMock
    deregister: AsyncMock

    def revoked(self) -> list[str]:
        return [call.args[1].id for call in self.revoke.await_args_list]

    def deregistered(self) -> list[str]:
        return [call.args[0].id for call in self.deregister.await_args_list]


class Scene(BaseModel):
    """An ordinary member of a team, whose trigger there uses their own login."""

    owner: Account
    person: Account
    org_id: str
    general: str
    squad: str
    login: str
    webhook: str
    trigger: str

    @property
    def headers(self) -> dict[str, str]:
        return self.person.headers(self.org_id, self.general)


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch, no_schedules: None) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest.fixture(autouse=True)
def provider(mocker: MockerFixture) -> Provider:
    revoke = mocker.patch.object(
        router, "revoke_provider_tokens", AsyncMock(return_value=True)
    )
    deregister = mocker.patch.object(
        GithubWebhooksManager, "_deregister_webhook", AsyncMock()
    )
    return Provider(revoke=revoke, deregister=deregister)


@pytest_asyncio.fixture(loop_scope="session")
async def scene(accounts: Accounts) -> AsyncIterator[Scene]:
    owner, person = await accounts.personal(), await accounts.personal()
    org_id, general = await accounts.team_org(owner)
    await accounts.join(person, org_id, general)
    squad = await accounts.team(org_id, owner)
    await prisma.teammember.create(data={"teamId": squad, "userId": person.user_id})
    login = APIKeyCredentials(
        provider="github", title="Mine", api_key=SecretStr("mine")
    )
    manager = IntegrationCredentialsManager().scoped(org_id)
    await manager.create(person.user_id, login)
    graph = await graph_db.create_graph(
        graph_db.make_graph_model(
            graph_db.Graph(name="On push", description=""), person.user_id
        ),
        person.user_id,
        organization_id=org_id,
        team_id=squad,
    )
    webhook = await prisma.integrationwebhook.create(
        data={
            "userId": person.user_id,
            "provider": "github",
            "credentialsId": login.id,
            "webhookType": "repo",
            "resource": "acme/site",
            "events": ["push"],
            "config": SafeJson({}),
            "secret": "secret",
            "providerWebhookId": "1",
            "organizationId": org_id,
            "teamId": squad,
        }
    )
    trigger = await prisma.agentpreset.create(
        data={
            "id": str(uuid.uuid4()),
            "name": "On push",
            "description": "",
            "userId": person.user_id,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "webhookId": webhook.id,
            "organizationId": org_id,
            "teamId": squad,
        }
    )
    try:
        yield Scene(
            owner=owner,
            person=person,
            org_id=org_id,
            general=general,
            squad=squad,
            login=login.id,
            webhook=webhook.id,
            trigger=trigger.id,
        )
    finally:
        await prisma.agentpreset.delete_many(where={"organizationId": org_id})
        await prisma.integrationwebhook.delete_many(where={"organizationId": org_id})


@pytest.mark.parametrize("how", ["settings", "closing the account"])
@pytest.mark.parametrize("place", ["member", "admin", "not in the team", "archived"])
async def test_their_own_login_is_disconnected_whatever_their_place(
    api: httpx.AsyncClient, scene: Scene, provider: Provider, place: str, how: str
) -> None:
    mine = {"teamId": scene.squad, "userId": scene.person.user_id}
    if place == "admin":
        await prisma.teammember.update_many(where=mine, data={"isAdmin": True})
    elif place == "not in the team":
        await prisma.teammember.delete_many(where=mine)
    elif place == "archived":
        await team_db.delete_team(scene.squad, org_id=scene.org_id)

    if how == "settings":
        asked = await _disconnect(api, scene)
        assert asked.json()["need_confirmation"] is True, asked.text
        assert provider.revoked() == [] and await _connected(scene)
        done = await _disconnect(api, scene, force=True)
        assert done.status_code == 200, done.text
        assert done.json() == {
            "deleted": True,
            "revoked": True,
            "webhooks_left": False,
        }
    else:
        await connected_apps.revoke_connected_apps(scene.person.user_id)

    assert provider.revoked() == [scene.login]
    assert provider.deregistered() == [scene.webhook]
    assert not await _connected(scene)
    # What used it stops. It is still there, for them to give it another login.
    trigger = await prisma.agentpreset.find_unique_or_raise(where={"id": scene.trigger})
    assert (trigger.webhookId, trigger.isDeleted) == (None, False)


async def test_a_webhook_its_provider_wont_remove_doesnt_hold_the_login(
    api: httpx.AsyncClient,
    scene: Scene,
    provider: Provider,
    mocker: MockerFixture,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """They lost their admin rights on the repository, say. GitHub goes on sending
    events to the webhook that is left: each is acknowledged, and starts and says
    nothing."""
    provider.deregister.side_effect = ValueError("Must have admin rights")

    done = await _disconnect(api, scene, force=True)

    assert done.status_code == 200, done.text
    assert done.json()["webhooks_left"] is True
    assert provider.revoked() == [scene.login] and not await _connected(scene)
    trigger = await prisma.agentpreset.find_unique_or_raise(where={"id": scene.trigger})
    assert trigger.webhookId is None

    published = mocker.patch.object(router, "publish_webhook_event", AsyncMock())
    body = b'{"ref": "refs/heads/main"}'
    signed = hmac.new(b"secret", body, hashlib.sha256).hexdigest()
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="backend"):
        sent = await api.post(
            f"/api/integrations/github/webhooks/{scene.webhook}/ingress",
            content=body,
            headers={
                "X-Hub-Signature-256": f"sha256={signed}",
                "X-GitHub-Event": "push",
                "Content-Type": "application/json",
            },
        )
    assert sent.status_code == 200, sent.text
    assert [
        r.getMessage() for r in caplog.records if r.name.startswith("backend")
    ] == []
    published.assert_not_awaited()


async def test_nobody_else_disconnects_it(
    api: httpx.AsyncClient, scene: Scene, provider: Provider
) -> None:
    refused = await api.delete(
        f"/api/integrations/github/credentials/{scene.login}?force=true",
        headers=scene.owner.headers(scene.org_id, scene.general),
    )
    assert refused.status_code == 404, refused.text
    assert provider.revoked() == [] and await _connected(scene)


async def _disconnect(
    api: httpx.AsyncClient, scene: Scene, *, force: bool = False
) -> httpx.Response:
    return await api.delete(
        f"/api/integrations/github/credentials/{scene.login}",
        params={"force": force},
        headers=scene.headers,
    )


async def _connected(scene: Scene) -> bool:
    return bool(
        await prisma.integrationcredential.count(
            where={"id": scene.login, "status": "active"}
        )
    )
