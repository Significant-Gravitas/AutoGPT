"""What a team was given first stays known while its share changes, through the app's own
routes and the database."""

from collections.abc import AsyncIterator

import httpx
import pytest
import pytest_asyncio
from prisma.models import AuditLog
from pydantic import BaseModel

from backend.api.request_path.conftest import Account, Accounts
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")


class Shared(BaseModel):
    owner: Account
    org_id: str
    general: str
    design: str
    graph_id: str

    def path(self) -> str:
        return f"/api/orgs/{self.org_id}/graphs/{self.graph_id}/grants"

    def headers(self) -> dict[str, str]:
        return self.owner.headers(self.org_id, self.general)


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest_asyncio.fixture(loop_scope="session")
async def shared(api: httpx.AsyncClient, accounts: Accounts) -> AsyncIterator[Shared]:
    """A workflow with three versions, and a team to share it with."""
    owner = await accounts.personal()
    org_id, general = await accounts.team_org(owner)
    design = await accounts.team(org_id, owner)
    headers = owner.headers(org_id, general)
    made = await api.post(
        "/api/graphs",
        json={
            "graph": {"name": "Brief", "description": "", "nodes": [], "links": []},
            "source": "builder",
        },
        headers=headers,
    )
    assert made.status_code == 200, made.text
    path = f"/api/graphs/{made.json()['id']}"
    for _ in range(2):
        graph = (await api.get(path, headers=headers)).json()
        saved = await api.put(path, json=graph, headers=headers)
        assert saved.status_code == 200, saved.text
    yield Shared(
        owner=owner,
        org_id=org_id,
        general=general,
        design=design,
        graph_id=made.json()["id"],
    )
    # A workflow can't be deleted while a share names it.
    await prisma.agentgraphgrant.delete_many(where={"organizationId": org_id})


async def test_the_first_version_stays_while_the_share_changes(
    api: httpx.AsyncClient, shared: Shared
):
    """Made on an older version than the newest one, which the dates of the versions
    can't tell."""
    made = await _share(api, shared, version=2)
    await _share(api, shared, version=3)
    await _share(api, shared, version=1)
    every_change = await _share(api, shared, every_change=True)

    assert [made["first_version"], every_change["first_version"]] == [2, 2]
    [listed] = await _listed(api, shared)
    assert (listed["id"], listed["first_version"]) == (made["id"], 2)

    stopped = await api.delete(
        f"{shared.path()}/{made['id']}", headers=shared.headers()
    )
    assert stopped.status_code == 204, stopped.text
    # Another share, which begins where it is made.
    assert (await _share(api, shared, version=3))["first_version"] == 3
    history = await AuditLog.prisma().find_many(
        where={"entityType": "AgentGraphGrant", "entityId": made["id"]},
        order={"createdAt": "asc"},
    )
    assert [entry.action for entry in history] == [
        "GRAPH_SHARED_WITH_TEAM",
        *["GRAPH_SHARE_CHANGED"] * 3,
        "GRAPH_SHARE_REMOVED",
    ]
    given = [entry.afterJson for entry in history]
    assert [each and each["version"] for each in given] == [2, 3, 1, 3, None]
    assert [each and each["followLatest"] for each in given] == [
        *[False] * 3,
        True,
        None,
    ]
    assert {entry.actorUserId for entry in history} == {shared.owner.user_id}
    assert {entry.teamId for entry in history} == {shared.design}


@pytest.mark.parametrize("was_changed", [False, True])
async def test_one_made_before_the_history_was_kept(
    api: httpx.AsyncClient, shared: Shared, was_changed: bool
):
    """Known as long as it wasn't changed until then, and from then on."""
    made = await _share(api, shared, version=1)
    if was_changed:
        await prisma.agentgraphgrant.update(
            where={"id": made["id"]}, data={"agentGraphVersion": 2}
        )
        await prisma.execute_raw(
            'UPDATE "AgentGraphGrant" SET "createdAt" = "createdAt" - INTERVAL \'1 day\' '
            'WHERE "id" = $1',
            made["id"],
        )
    await AuditLog.prisma().delete_many(where={"entityId": made["id"]})
    first = None if was_changed else 1

    [listed] = await _listed(api, shared)
    assert listed["first_version"] == first
    await prisma.execute_raw(
        'UPDATE "AgentGraphGrant" SET "createdAt" = "createdAt" - INTERVAL \'1 day\', '
        '"updatedAt" = "updatedAt" - INTERVAL \'1 day\' WHERE "id" = $1',
        made["id"],
    )
    assert (await _share(api, shared, version=3))["first_version"] == first


async def _share(
    api: httpx.AsyncClient,
    shared: Shared,
    *,
    version: int | None = None,
    every_change: bool = False,
) -> dict:
    answer = await api.post(
        shared.path(),
        json={
            "principal_id": shared.design,
            "graph_version": version,
            "follow_latest": every_change,
        },
        headers=shared.headers(),
    )
    assert answer.is_success, answer.text
    return answer.json()


async def _listed(api: httpx.AsyncClient, shared: Shared) -> list[dict]:
    answer = await api.get(shared.path(), headers=shared.headers())
    assert answer.status_code == 200, answer.text
    return answer.json()["grants"]
