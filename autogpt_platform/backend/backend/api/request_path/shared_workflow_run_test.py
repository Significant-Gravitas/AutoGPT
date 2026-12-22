"""What someone a workflow is shared with can do with it, end to end through
the real app, as the app does it from the "Shared with your teams" card: it
reads what the team was given (``/grants/received``), opens the workflow there
and runs it.

"Can run" runs it, in the team it was shared with and as the person running
it; "Can view" only opens it. Neither copies it: a share gives the workflow to
look at or to run, not to take. Someone in another organization, or outside
the team, gets "not found", and so does everyone once the share is revoked.
"""

from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from prisma.enums import OwnerType
from pydantic import BaseModel
from pytest_mock import MockerFixture

from backend.api.request_path.conftest import Account, Accounts
from backend.blocks.io import AgentInputBlock
from backend.data import graph as graph_db
from backend.data.db import prisma
from backend.data.org_credit import OrgCreditModel
from backend.executor import utils as execution_utils

pytestmark = pytest.mark.asyncio(loop_scope="session")


class Shared(BaseModel):
    """A workflow Alpha owns, which its admin may share; the teammate is in
    Design, not in Alpha."""

    owner: Account
    teammate: Account
    bystander: Account
    org_id: str
    alpha: str
    design: str
    graph_id: str
    library_agent_id: str

    def in_design(self, person: Account) -> dict[str, str]:
        """What the app sends once the share's card opened the workflow."""
        return person.headers(self.org_id, self.design)


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    queue = MagicMock(publish_message=AsyncMock())
    mocker.patch.object(
        execution_utils, "get_async_execution_queue", AsyncMock(return_value=queue)
    )
    # The balance isn't what this is about.
    mocker.patch.object(OrgCreditModel, "get_credits", AsyncMock(return_value=1000))


@pytest_asyncio.fixture(loop_scope="session")
async def shared(accounts: Accounts) -> AsyncIterator[Shared]:
    owner, teammate, bystander = [await accounts.personal() for _ in range(3)]
    org_id, general = await accounts.team_org(owner)
    for person in (teammate, bystander):
        await accounts.join(person, org_id, general)
    alpha = await accounts.team(org_id, owner)
    design = await accounts.team(org_id, teammate)
    await prisma.teammember.update_many(
        where={"teamId": alpha, "userId": owner.user_id}, data={"isAdmin": True}
    )
    graph = await graph_db.create_graph(
        graph_db.make_graph_model(
            graph_db.Graph(
                name="Weekly brief",
                description="",
                nodes=[
                    graph_db.Node(
                        block_id=AgentInputBlock().id,
                        input_default={"name": "brief", "value": "This week"},
                    )
                ],
            ),
            owner.user_id,
        ),
        owner.user_id,
        organization_id=org_id,
        team_id=alpha,
    )
    entry = await prisma.libraryagent.create(
        data={
            "ownerType": OwnerType.TEAM,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "organizationId": org_id,
            "teamId": alpha,
        }
    )
    try:
        yield Shared(
            owner=owner,
            teammate=teammate,
            bystander=bystander,
            org_id=org_id,
            alpha=alpha,
            design=design,
            graph_id=graph.id,
            library_agent_id=entry.id,
        )
    finally:
        # A workflow can't be deleted while a grant names it.
        await prisma.agentgraphgrant.delete_many(where={"organizationId": org_id})


async def test_can_run_runs_it_as_oneself_in_the_team_it_was_shared_with(
    api: httpx.AsyncClient, shared: Shared
):
    await _share(api, shared, "EXECUTE")
    headers = shared.in_design(shared.teammate)

    assert await _received(api, shared, shared.teammate) == [
        (shared.graph_id, shared.design, "EXECUTE")
    ]
    opened = await api.get(f"/api/graphs/{shared.graph_id}", headers=headers)
    # A shared copy, which the app shows read-only.
    assert (opened.status_code, opened.json()["organization_id"]) == (200, None)
    run = await _run(api, shared, headers)

    assert run.status_code == 200, run.text
    stored = await prisma.agentgraphexecution.find_unique_or_raise(
        where={"id": run.json()["id"]}
    )
    assert (stored.userId, stored.organizationId, stored.teamId) == (
        shared.teammate.user_id,
        shared.org_id,
        shared.design,
    )
    seen = await api.get(
        f"/api/graphs/{shared.graph_id}/executions/{stored.id}", headers=headers
    )
    assert seen.status_code == 200, seen.text


async def test_a_pinned_share_still_runs_after_its_owner_saves_a_new_version(
    api: httpx.AsyncClient, shared: Shared
):
    await _share(api, shared, "EXECUTE")
    in_alpha = shared.owner.headers(shared.org_id, shared.alpha)
    current = await api.get(f"/api/graphs/{shared.graph_id}", headers=in_alpha)
    saved = await api.put(
        f"/api/graphs/{shared.graph_id}", json=current.json(), headers=in_alpha
    )
    assert saved.json()["graph"]["version"] == 2, saved.text
    headers = shared.in_design(shared.teammate)

    assert await _received(api, shared, shared.teammate) == [
        (shared.graph_id, shared.design, "EXECUTE")
    ]
    assert (await _run(api, shared, headers, version=1)).status_code == 200
    assert (await _run(api, shared, headers, version=2)).status_code == 404


async def test_can_view_opens_it_and_does_not_run_it(
    api: httpx.AsyncClient, shared: Shared
):
    await _share(api, shared, "VIEW")
    headers = shared.in_design(shared.teammate)

    assert await _received(api, shared, shared.teammate) == [
        (shared.graph_id, shared.design, "VIEW")
    ]
    opened = await api.get(f"/api/graphs/{shared.graph_id}", headers=headers)
    run = await _run(api, shared, headers)

    assert (opened.status_code, run.status_code) == (200, 404)
    await _assert_nothing_ran(shared)


@pytest.mark.parametrize("capability", ["VIEW", "EXECUTE"])
async def test_a_share_does_not_let_anyone_copy_it(
    api: httpx.AsyncClient, shared: Shared, capability: str
):
    await _share(api, shared, capability)

    copied = await api.post(
        f"/api/library/agents/{shared.library_agent_id}/fork",
        headers=shared.in_design(shared.teammate),
    )

    assert copied.status_code == 404, copied.text
    assert not await prisma.agentgraph.count(where={"forkedFromId": shared.graph_id})


async def test_only_the_team_it_was_shared_with_can_run_it(
    api: httpx.AsyncClient, accounts: Accounts, shared: Shared
):
    await _share(api, shared, "EXECUTE")
    outsider = await accounts.personal()

    answers = {
        "in the organization, naming the team": await _run(
            api, shared, shared.in_design(shared.bystander)
        ),
        "in the organization, naming none": await _run(
            api,
            shared,
            {**shared.bystander.signed_in(), "X-Org-Id": shared.org_id},
        ),
        "in another organization, naming this one": await _run(
            api, shared, shared.in_design(outsider)
        ),
        "in another organization": await _run(api, shared, outsider.headers()),
        "in the team, from their own workspace": await _run(
            api, shared, shared.teammate.headers()
        ),
    }

    assert {who: answer.status_code for who, answer in answers.items()} == {
        "in the organization, naming the team": 403,
        "in the organization, naming none": 404,
        "in another organization, naming this one": 403,
        "in another organization": 404,
        "in the team, from their own workspace": 404,
    }
    assert await _received(api, shared, shared.bystander) == []
    opened = await api.get(
        f"/api/graphs/{shared.graph_id}",
        headers={**shared.bystander.signed_in(), "X-Org-Id": shared.org_id},
    )
    assert opened.status_code == 404, opened.text
    await _assert_nothing_ran(shared)


async def test_a_revoked_share_neither_opens_nor_runs(
    api: httpx.AsyncClient, shared: Shared
):
    grant_id = await _share(api, shared, "EXECUTE")
    headers = shared.in_design(shared.teammate)
    assert (await _run(api, shared, headers)).status_code == 200

    revoked = await api.delete(
        f"/api/orgs/{shared.org_id}/graphs/{shared.graph_id}/grants/{grant_id}",
        headers=shared.owner.headers(shared.org_id, shared.alpha),
    )

    assert revoked.is_success, revoked.text
    assert await _received(api, shared, shared.teammate) == []
    opened = await api.get(f"/api/graphs/{shared.graph_id}", headers=headers)
    run = await _run(api, shared, headers)
    assert (opened.status_code, run.status_code) == (404, 404)


async def _share(api: httpx.AsyncClient, shared: Shared, capability: str) -> str:
    """Alpha's admin shares the workflow with Design; the grant's id."""
    answer = await api.post(
        f"/api/orgs/{shared.org_id}/graphs/{shared.graph_id}/grants",
        json={"principal_id": shared.design, "capability": capability},
        headers=shared.owner.headers(shared.org_id, shared.alpha),
    )
    assert answer.is_success, answer.text
    return answer.json()["id"]


async def _received(
    api: httpx.AsyncClient, shared: Shared, person: Account
) -> list[tuple[str, str, str]]:
    """(workflow, team, what it allows) of each share *person* received."""
    answer = await api.get(
        f"/api/orgs/{shared.org_id}/grants/received",
        headers={**person.signed_in(), "X-Org-Id": shared.org_id},
    )
    assert answer.status_code == 200, answer.text
    return [
        (grant["agent_graph_id"], grant["principal_id"], grant["capability"])
        for grant in answer.json()
    ]


async def _run(
    api: httpx.AsyncClient, shared: Shared, headers: dict[str, str], version: int = 1
) -> httpx.Response:
    return await api.post(
        f"/api/graphs/{shared.graph_id}/execute/{version}",
        json={"inputs": {}, "credentials_inputs": {}, "source": "builder"},
        headers=headers,
    )


async def _assert_nothing_ran(shared: Shared) -> None:
    assert not await prisma.agentgraphexecution.count(
        where={"agentGraphId": shared.graph_id}
    )
