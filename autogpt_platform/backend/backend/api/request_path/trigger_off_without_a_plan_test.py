"""Switching a trigger off, end to end through the real app: it needs no plan, as
stopping work never does. Any other change of it needs one."""

import uuid
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
import pytest_asyncio
from pydantic import BaseModel

from backend.api.request_path.conftest import Account, Accounts
from backend.data import graph as graph_db
from backend.data.db import prisma
from backend.data.org_plan import forget_org_plan
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")


class Scene(BaseModel):
    owner: Account
    org_id: str
    general: str
    trigger: str
    webhook: str


@pytest.fixture(autouse=True)
def plans_count(
    monkeypatch: pytest.MonkeyPatch,
    no_schedules: None,
    real_entitlement: None,
    set_platform_payment: Callable[[bool], None],
) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    set_platform_payment(True)


@pytest_asyncio.fixture(loop_scope="session")
async def scene(accounts: Accounts) -> AsyncIterator[Scene]:
    """An organization whose plan has ended, and its owner's trigger, which is on."""
    owner = await accounts.personal()
    org_id, general = await accounts.team_org(owner)
    graph = await graph_db.create_graph(
        graph_db.make_graph_model(
            graph_db.Graph(name="On push", description=""), owner.user_id
        ),
        owner.user_id,
        organization_id=org_id,
        team_id=general,
    )
    webhook = await prisma.integrationwebhook.create(
        data={
            "userId": owner.user_id,
            "provider": "github",
            "credentialsId": str(uuid.uuid4()),
            "webhookType": "repo",
            "resource": "acme/site",
            "events": ["push"],
            "config": SafeJson({}),
            "secret": "secret",
            "providerWebhookId": "1",
            "organizationId": org_id,
            "teamId": general,
        }
    )
    trigger = await prisma.agentpreset.create(
        data={
            "name": "On push",
            "description": "",
            "userId": owner.user_id,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "webhookId": webhook.id,
            "organizationId": org_id,
            "teamId": general,
        }
    )
    await _plan(org_id, days=-1)
    try:
        yield Scene(
            owner=owner,
            org_id=org_id,
            general=general,
            trigger=trigger.id,
            webhook=webhook.id,
        )
    finally:
        await prisma.agentpreset.delete_many(where={"organizationId": org_id})
        await prisma.integrationwebhook.delete_many(where={"organizationId": org_id})
        await _plan(org_id, days=None)


@pytest.mark.parametrize("days", [-1, None], ids=["ended", "never had one"])
async def test_switching_it_off_needs_no_plan(
    api: httpx.AsyncClient, scene: Scene, days: int | None
) -> None:
    await _plan(scene.org_id, days=days)

    # A field that is sent empty changes nothing.
    answer = await _change(api, scene, {"is_active": False, "name": None})

    assert answer.status_code == 200, answer.text
    assert answer.json()["is_active"] is False
    # It stays set up, so it can be switched on again once there is a plan.
    assert await _stored(scene) == ("On push", False, scene.webhook)
    refused = await _change(api, scene, {"is_active": True})
    assert refused.status_code == 402, refused.text
    await _plan(scene.org_id, days=30)
    assert (await _change(api, scene, {"is_active": True})).status_code == 200
    assert await _stored(scene) == ("On push", True, scene.webhook)


@pytest.mark.parametrize(
    "change",
    [
        {"is_active": False, "name": "Orders"},
        {"is_active": False, "description": ""},
        {"is_active": False, "inputs": {}, "credentials": {}},
        {"is_active": True},
        {"name": "Orders"},
        {},
    ],
)
async def test_any_other_change_needs_a_plan_and_does_nothing(
    api: httpx.AsyncClient, scene: Scene, change: dict[str, Any]
) -> None:
    answer = await _change(api, scene, change)

    assert answer.status_code == 402, answer.text
    assert "plan has ended" in answer.json()["detail"]
    assert await _stored(scene) == ("On push", True, scene.webhook)


async def test_only_ones_own_is_switched_off(
    api: httpx.AsyncClient, accounts: Accounts, scene: Scene
) -> None:
    colleague = await accounts.personal()
    await accounts.join(colleague, scene.org_id, scene.general)

    answer = await _change(api, scene, {"is_active": False}, colleague)

    assert answer.status_code == 404, answer.text
    assert await _stored(scene) == ("On push", True, scene.webhook)


async def _change(
    api: httpx.AsyncClient,
    scene: Scene,
    change: dict[str, Any],
    person: Account | None = None,
) -> httpx.Response:
    return await api.patch(
        f"/api/library/presets/{scene.trigger}",
        json=change,
        headers=(person or scene.owner).headers(scene.org_id, scene.general),
    )


async def _stored(scene: Scene) -> tuple[str, bool, str | None]:
    row = await prisma.agentpreset.find_unique_or_raise(where={"id": scene.trigger})
    return row.name, row.isActive, row.webhookId


async def _plan(org_id: str, *, days: int | None) -> None:
    """Let the organization's plan end in *days*, or take it away."""
    await prisma.organizationsubscription.delete_many(where={"organizationId": org_id})
    if days is not None:
        await prisma.organizationsubscription.create(
            data={
                "organizationId": org_id,
                "planTier": "BUSINESS",
                "status": "active",
                "seats": 6,
                "endsAt": datetime.now(UTC) + timedelta(days=days),
            }
        )
    forget_org_plan(org_id)
