"""DB-backed: the IDs of a user's runs in an org or one of its teams, filtered
by status."""

import uuid
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone

import prisma.models
import pytest
import pytest_asyncio

from backend.data.execution import ExecutionStatus, get_graph_execution_ids
from backend.util.testing import join_test_org

UNFINISHED = [ExecutionStatus.QUEUED, ExecutionStatus.RUNNING]
START = datetime(2026, 1, 1, tzinfo=timezone.utc)


@pytest.mark.asyncio(loop_scope="session")
async def test_ids_of_a_users_runs_by_org_and_status(
    server, users: list[str], orgs: list[str]
):
    user_id, graph_id = await _user_with_graph(users)
    other_user_id, other_graph_id = await _user_with_graph(users)
    # A run is stored only in an org, and a team, its user is a member of.
    org_id = await _org(orgs, user_id, other_user_id)
    other_org_id = await _org(orgs, user_id)
    team_id = await _team(org_id, user_id)

    queued = await _run(user_id, graph_id, org_id, ExecutionStatus.QUEUED, 1)
    running = await _run(user_id, graph_id, org_id, ExecutionStatus.RUNNING, 2)
    hidden = await _run(
        user_id, graph_id, org_id, ExecutionStatus.RUNNING, 3, deleted=True
    )
    await _run(user_id, graph_id, org_id, ExecutionStatus.COMPLETED, 4)
    elsewhere = await _run(user_id, graph_id, other_org_id, ExecutionStatus.QUEUED, 5)
    await _run(other_user_id, other_graph_id, org_id, ExecutionStatus.QUEUED, 6)
    in_team = await _run(
        user_id, graph_id, org_id, ExecutionStatus.QUEUED, 7, team_id=team_id
    )

    visible = await get_graph_execution_ids(
        user_id=user_id, organization_id=org_id, statuses=UNFINISHED
    )
    in_the_team = await get_graph_execution_ids(
        user_id=user_id, organization_id=org_id, team_id=team_id, statuses=UNFINISHED
    )
    deleted = await get_graph_execution_ids(
        user_id=user_id, organization_id=org_id, statuses=UNFINISHED, deleted=True
    )
    everywhere = await get_graph_execution_ids(user_id=user_id, statuses=UNFINISHED)
    in_no_org = await get_graph_execution_ids(
        user_id=user_id, organization_id="", statuses=UNFINISHED
    )

    # Newest first, as `get_graph_executions` lists them.
    assert visible == [in_team, running, queued]
    assert in_the_team == [in_team]
    assert deleted == [hidden]
    assert everywhere == [in_team, elsewhere, running, queued]
    # An empty org is an org no run is stored in, never "every org".
    assert in_no_org == []


@pytest_asyncio.fixture(loop_scope="session")
async def users() -> AsyncIterator[list[str]]:
    """Ids of the users a test makes; deleting one takes its graphs and runs too."""
    made: list[str] = []
    try:
        yield made
    finally:
        await prisma.models.User.prisma().delete_many(where={"id": {"in": made}})


@pytest_asyncio.fixture(loop_scope="session")
async def orgs() -> AsyncIterator[list[str]]:
    """Ids of the orgs a test makes, deleted with the runs stored in them, as a
    run keeps its team from being deleted."""
    made: list[str] = []
    try:
        yield made
    finally:
        await prisma.models.AgentGraphExecution.prisma().delete_many(
            where={"organizationId": {"in": made}}
        )
        await prisma.models.Organization.prisma().delete_many(
            where={"id": {"in": made}}
        )


async def _org(orgs: list[str], owner: str, *members: str) -> str:
    """An org of *owner*'s, with *members* active in it too."""
    org = await prisma.models.Organization.prisma().create(
        data={"name": "execution-ids", "slug": f"execution-ids-{uuid.uuid4()}"}
    )
    orgs.append(org.id)
    for user_id in (owner, *members):
        await prisma.models.OrgMember.prisma().create(
            data={"orgId": org.id, "userId": user_id, "isOwner": user_id == owner}
        )
    return org.id


async def _team(org_id: str, member: str) -> str:
    team = await prisma.models.Team.prisma().create(
        data={"name": f"execution-ids-{uuid.uuid4()}", "orgId": org_id}
    )
    await prisma.models.TeamMember.prisma().create(
        data={"teamId": team.id, "userId": member}
    )
    return team.id


async def _user_with_graph(users: list[str]) -> tuple[str, str]:
    user_id = str(uuid.uuid4())
    graph_id = str(uuid.uuid4())
    await prisma.models.User.prisma().create(
        data={"id": user_id, "email": f"execution-ids-{user_id}@example.com"}
    )
    users.append(user_id)
    await join_test_org(user_id)
    await prisma.models.AgentGraph.prisma().create(
        data={
            "organizationId": "org-test",
            "id": graph_id,
            "version": 1,
            "name": "execution-ids",
            "userId": user_id,
        }
    )
    return user_id, graph_id


async def _run(
    user_id: str,
    graph_id: str,
    org_id: str,
    status: ExecutionStatus,
    minute: int,
    deleted: bool = False,
    team_id: str | None = None,
) -> str:
    run = await prisma.models.AgentGraphExecution.prisma().create(
        data={
            "agentGraphId": graph_id,
            "agentGraphVersion": 1,
            "userId": user_id,
            "organizationId": org_id,
            "teamId": team_id,
            "executionStatus": status,
            "isDeleted": deleted,
            "createdAt": START + timedelta(minutes=minute),
        }
    )
    return run.id
