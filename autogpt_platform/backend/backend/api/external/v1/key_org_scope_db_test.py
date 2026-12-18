"""A v1 key reads and starts runs only of workflows in the organization it names.

Against Postgres, through the real External API app: real keys, organizations,
workflows, runs and a marketplace submission. Only the rate limiter's counter,
the paywall and the executor's queue are stubbed.
"""

import uuid
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from prisma.enums import AgentExecutionStatus, APIKeyPermission, SubmissionStatus
from prisma.models import (
    AgentGraph,
    AgentGraphExecution,
    APIKey,
    LibraryAgent,
    Organization,
    OrgMember,
    Profile,
    StoreListing,
    StoreListingVersion,
    Team,
    TeamMember,
    User,
)
from prisma.types import AgentGraphExecutionCreateInput, LibraryAgentCreateInput
from pydantic import BaseModel

from backend.api.external import middleware
from backend.api.external.fastapi_app import external_api
from backend.api.external.v1 import routes as v1_routes
from backend.data import db
from backend.data import graph as graph_db
from backend.data.auth import api_key


class Setup(BaseModel):
    """A user in two organizations. In ``home`` they keep a workflow, one they
    submitted to the marketplace (so also in their library), and a run of each, of
    a workflow from before organizations, which has none, and of another creator's
    marketplace workflow they keep in their library; one run of their ``home``
    workflow was recorded in ``elsewhere``. In ``elsewhere`` they keep a workflow
    and a run of it too, and a teammate keeps a workflow and a run, visible to all
    its members."""

    user: str
    home: str
    elsewhere: str
    runs: dict[str, tuple[str, str]]
    keys: dict[str, str]


@pytest_asyncio.fixture(loop_scope="session")
async def setup() -> AsyncIterator[Setup]:
    owned_connection = not db.is_connected()
    if owned_connection:
        await db.connect()
    user, teammate, creator = (f"key-org-scope-{uuid.uuid4()}" for _ in range(3))
    for user_id in (user, teammate, creator):
        await User.prisma().create(
            data={"id": user_id, "email": f"{user_id}@example.com"}
        )
    home = await _org("Home", user, personal=True)
    elsewhere = await _org("Elsewhere", user)
    creators_org = await _org("Creator", creator, personal=True)
    await OrgMember.prisma().create(
        data={"orgId": elsewhere, "userId": teammate, "status": "ACTIVE"}
    )
    elsewhere_team = await Team.prisma().find_first(
        where={"orgId": elsewhere, "isDefault": True}
    )
    assert elsewhere_team is not None
    await TeamMember.prisma().create(
        data={"teamId": elsewhere_team.id, "userId": teammate, "status": "ACTIVE"}
    )
    runs = {
        "workflow": await _workflow_with_run(user, home, home),
        "untagged workflow": await _workflow_with_run(user, None, home),
        "library workflow": await _library_workflow_with_run(
            user, creator, creators_org, home
        ),
        "submitted workflow": await _workflow_with_run(user, home, home),
        "run recorded elsewhere": await _workflow_with_run(user, home, elsewhere),
        "workflow elsewhere": await _workflow_with_run(user, elsewhere, elsewhere),
        "teammate's workflow": await _workflow_with_run(teammate, elsewhere, elsewhere),
    }
    await _submit_to_marketplace(user, runs["submitted workflow"][0], home)
    keys = {
        "home": await _key(user, home),
        "elsewhere": await _key(user, elsewhere),
        "no organization": await _key(user, None),
    }
    try:
        yield Setup(user=user, home=home, elsewhere=elsewhere, runs=runs, keys=keys)
    finally:
        users = {"in": [user, teammate, creator]}
        await StoreListing.prisma().delete_many(where={"owningUserId": users})
        await LibraryAgent.prisma().delete_many(where={"userId": users})
        await User.prisma().delete_many(where={"id": users})
        await Organization.prisma().delete_many(
            where={"id": {"in": [home, elsewhere, creators_org]}}
        )
        if owned_connection:
            await db.disconnect()


@pytest.fixture(autouse=True)
def fresh_membership_answers():
    middleware.holds_membership.cache_clear()
    yield
    middleware.holds_membership.cache_clear()


@pytest.fixture
def queue(mocker) -> AsyncMock:
    mocker.patch.object(v1_routes, "enforce_entitlement", AsyncMock())
    return mocker.patch.object(
        v1_routes, "add_graph_execution", AsyncMock(return_value=MagicMock(id="run"))
    )


@pytest_asyncio.fixture(loop_scope="session")
async def client(v1_counter) -> AsyncIterator[AsyncClient]:
    async with AsyncClient(
        transport=ASGITransport(app=external_api), base_url="http://test"
    ) as client:
        yield client


KEYS_AND_STATUSES = [("home", 200), ("elsewhere", 404), ("no organization", 200)]
# A key that names no organization acts in its owner's personal one, ``home``.
ELSEWHERE_KEYS_AND_STATUSES = [
    ("home", 404),
    ("elsewhere", 200),
    ("no organization", 404),
]


@pytest.mark.parametrize("key, status", KEYS_AND_STATUSES)
@pytest.mark.parametrize(
    "workflow", ["workflow", "untagged workflow", "library workflow"]
)
async def test_run_results_are_found_only_through_a_key_for_their_organization(
    setup: Setup, client: AsyncClient, workflow: str, key: str, status: int
):
    graph_id, run_id = setup.runs[workflow]
    response = await client.get(
        f"/v1/graphs/{graph_id}/executions/{run_id}/results",
        headers={"X-API-Key": setup.keys[key]},
    )

    expected = 404 if workflow == "untagged workflow" and status == 200 else status
    assert response.status_code == expected, response.text
    if expected == 200:
        assert response.json()["execution_id"] == run_id


@pytest.mark.parametrize("key, status", ELSEWHERE_KEYS_AND_STATUSES)
async def test_a_workflow_in_another_organization_is_reached_only_through_its_key(
    setup: Setup, client: AsyncClient, queue: AsyncMock, key: str, status: int
):
    graph_id, run_id = setup.runs["workflow elsewhere"]
    headers = {"X-API-Key": setup.keys[key]}

    results = await client.get(
        f"/v1/graphs/{graph_id}/executions/{run_id}/results", headers=headers
    )
    started = await client.post(
        f"/v1/graphs/{graph_id}/execute/1", headers=headers, json={"node_input": {}}
    )

    assert (results.status_code, started.status_code) == (status, status)
    assert queue.await_count == (1 if status == 200 else 0)


async def test_run_results_are_not_found_under_another_workflow_id(
    setup: Setup, client: AsyncClient
):
    _, run_id = setup.runs["workflow"]
    response = await client.get(
        f"/v1/graphs/{uuid.uuid4()}/executions/{run_id}/results",
        headers={"X-API-Key": setup.keys["home"]},
    )

    assert response.status_code == 404


async def test_a_run_is_not_read_in_its_organization_if_its_workflow_is_elsewhere(
    setup: Setup, client: AsyncClient
):
    graph_id, run_id = setup.runs["run recorded elsewhere"]
    response = await client.get(
        f"/v1/graphs/{graph_id}/executions/{run_id}/results",
        headers={"X-API-Key": setup.keys["elsewhere"]},
    )

    assert response.status_code == 404


async def test_a_key_does_not_read_a_teammates_run_in_its_organization(
    setup: Setup, client: AsyncClient
):
    graph_id, run_id = setup.runs["teammate's workflow"]
    response = await client.get(
        f"/v1/graphs/{graph_id}/executions/{run_id}/results",
        headers={"X-API-Key": setup.keys["elsewhere"]},
    )

    assert response.status_code == 404


@pytest.mark.parametrize("key, status", KEYS_AND_STATUSES)
@pytest.mark.parametrize("workflow", ["workflow", "submitted workflow"])
async def test_a_workflow_is_run_only_through_a_key_for_its_organization(
    setup: Setup,
    client: AsyncClient,
    queue: AsyncMock,
    workflow: str,
    key: str,
    status: int,
):
    graph_id, _ = setup.runs[workflow]
    response = await client.post(
        f"/v1/graphs/{graph_id}/execute/1",
        headers={"X-API-Key": setup.keys[key]},
        json={"node_input": {}},
    )

    assert response.status_code == status, response.text
    assert queue.await_count == (1 if status == 200 else 0)


async def _workflow_with_run(
    user_id: str, graph_org: str | None, run_org: str
) -> tuple[str, str]:
    graph_team = await _personal_team(graph_org) if graph_org else None
    graph = await graph_db.create_graph(
        graph_db.Graph(name="Weekly report", description=""),
        user_id,
        organization_id=graph_org,
        team_id=graph_team,
    )
    if graph_org is None:
        # Stands in for a workflow from before organizations, which has none.
        # Its team goes too: a team without its organization is refused.
        await AgentGraph.prisma().update_many(
            where={"id": graph.id}, data={"organizationId": None, "teamId": None}
        )
    else:
        library_entry: LibraryAgentCreateInput = {
            "userId": user_id,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "organizationId": graph_org,
        }
        if graph_team:
            library_entry["teamId"] = graph_team
        await LibraryAgent.prisma().create(data=library_entry)
    return graph.id, await _run(user_id, graph, run_org)


async def _library_workflow_with_run(
    user_id: str, creator_id: str, creators_org: str, run_org: str
) -> tuple[str, str]:
    """Another creator's approved marketplace workflow, in the user's library."""
    creators_team = await _personal_team(creators_org)
    graph = await graph_db.create_graph(
        graph_db.Graph(name="Daily digest", description=""),
        creator_id,
        organization_id=creators_org,
        team_id=creators_team,
    )
    await _profile(creator_id)
    listing = await StoreListing.prisma().create(
        data={
            "slug": f"daily-digest-{uuid.uuid4().hex[:8]}",
            "agentGraphId": graph.id,
            "owningUserId": creator_id,
            "owningOrgId": creators_org,
        }
    )
    await StoreListingVersion.prisma().create(
        data={
            "storeListingId": listing.id,
            "organizationId": creators_org,
            "teamId": creators_team,
            "version": 1,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "name": "Daily digest",
            "subHeading": "",
            "description": "",
            "imageUrls": [],
            "categories": [],
            "submissionStatus": SubmissionStatus.APPROVED,
        }
    )
    library_entry: LibraryAgentCreateInput = {
        "userId": user_id,
        "agentGraphId": graph.id,
        "agentGraphVersion": graph.version,
        "organizationId": run_org,
    }
    if run_team := await _personal_team(run_org):
        library_entry["teamId"] = run_team
    await LibraryAgent.prisma().create(data=library_entry)
    return graph.id, await _run(user_id, graph, run_org)


async def _run(user_id: str, graph: graph_db.GraphModel, organization_id: str) -> str:
    run: AgentGraphExecutionCreateInput = {
        "agentGraphId": graph.id,
        "agentGraphVersion": graph.version,
        "userId": user_id,
        "organizationId": organization_id,
        "executionStatus": AgentExecutionStatus.COMPLETED,
    }
    if run_team := await _personal_team(organization_id):
        run["teamId"] = run_team
    created = await AgentGraphExecution.prisma().create(data=run)
    return created.id


async def _personal_team(org_id: str) -> str | None:
    """Where an org's rows live: a personal org's in its default team (as this
    fork keeps them), a shared org's at its home, as upstream's test has them."""
    org = await Organization.prisma().find_unique(where={"id": org_id})
    if org is None or not org.isPersonal:
        return None
    team = await Team.prisma().find_first(where={"orgId": org_id, "isDefault": True})
    return team.id if team else None


async def _submit_to_marketplace(user_id: str, graph_id: str, org_id: str) -> None:
    """A pending submission, and the library entry its creator keeps."""
    team = await Team.prisma().find_first(where={"orgId": org_id, "isDefault": True})
    assert team is not None
    await _profile(user_id)
    listing = await StoreListing.prisma().create(
        data={
            "slug": f"weekly-report-{uuid.uuid4().hex[:8]}",
            "agentGraphId": graph_id,
            "owningUserId": user_id,
            "owningOrgId": org_id,
        }
    )
    await StoreListingVersion.prisma().create(
        data={
            "storeListingId": listing.id,
            "organizationId": org_id,
            "teamId": team.id,
            "version": 1,
            "agentGraphId": graph_id,
            "agentGraphVersion": 1,
            "name": "Weekly report",
            "subHeading": "",
            "description": "",
            "imageUrls": [],
            "categories": [],
            "submissionStatus": SubmissionStatus.PENDING,
        }
    )


async def _profile(user_id: str) -> None:
    await Profile.prisma().create(
        data={
            "userId": user_id,
            "name": "Creator",
            "username": f"creator-{uuid.uuid4().hex[:8]}",
            "description": "",
            "links": [],
        }
    )


async def _org(name: str, owner: str, *, personal: bool = False) -> str:
    org = await Organization.prisma().create(
        data={
            "name": name,
            "slug": f"key-org-scope-{uuid.uuid4().hex[:8]}",
            "isPersonal": personal,
        }
    )
    home = await Team.prisma().create(
        data={"name": "General", "orgId": org.id, "isDefault": True}
    )
    await OrgMember.prisma().create(
        data={
            "orgId": org.id,
            "userId": owner,
            "isOwner": True,
            "isAdmin": True,
            "status": "ACTIVE",
        }
    )
    await TeamMember.prisma().create(
        data={"teamId": home.id, "userId": owner, "isAdmin": True, "status": "ACTIVE"}
    )
    return org.id


async def _key(user_id: str, organization_id: str | None) -> str:
    info, plaintext = await api_key.create_api_key(
        name="org scope",
        user_id=user_id,
        permissions=[APIKeyPermission.READ_GRAPH, APIKeyPermission.EXECUTE_GRAPH],
        organization_id=organization_id,
    )
    if organization_id is None:
        # Stands in for a key from before organizations, which has none.
        # Its team goes too: a team without its organization is refused.
        await APIKey.prisma().update(
            where={"id": info.id},
            data={"organizationId": None, "teamId": None, "teamIdRestriction": None},
        )
    return plaintext
