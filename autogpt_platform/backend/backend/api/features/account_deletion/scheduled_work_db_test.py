"""Account deletion's run stops against Postgres: a run paused for a review is
ended like any other unfinished run."""

import uuid
from collections.abc import AsyncIterator

import prisma.models
import pytest
import pytest_asyncio

from backend.api.features.account_deletion.scheduled_work import stop_user_work
from backend.data.execution import ExecutionStatus
from backend.data.user import get_or_create_user, get_user_personal_organization_id
from backend.util.json import SafeJson
from backend.util.test import SpinTestServer

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def test_a_closed_accounts_run_waiting_for_review_is_ended(
    server: SpinTestServer, users: list[str]
):
    user_id = str(uuid.uuid4())
    await get_or_create_user(
        {"sub": user_id, "email": f"account-deletion-{user_id}@example.com"}
    )
    users.append(user_id)
    org_id = await get_user_personal_organization_id(user_id)
    graph = await prisma.models.AgentGraph.prisma().create(
        data={
            "id": str(uuid.uuid4()),
            "version": 1,
            "name": "account-deletion",
            "userId": user_id,
            "organizationId": org_id,
        }
    )
    run = await prisma.models.AgentGraphExecution.prisma().create(
        data={
            "agentGraphId": graph.id,
            "agentGraphVersion": 1,
            "userId": user_id,
            "organizationId": org_id,
            "executionStatus": ExecutionStatus.REVIEW,
            "inputs": SafeJson({}),
        }
    )

    await stop_user_work(user_id)

    ended = await prisma.models.AgentGraphExecution.prisma().find_unique(
        where={"id": run.id}
    )
    assert ended and ended.executionStatus == ExecutionStatus.TERMINATED


@pytest_asyncio.fixture(loop_scope="session")
async def users() -> AsyncIterator[list[str]]:
    """IDs of the users a test makes; deleting one takes its graphs and runs too."""
    made: list[str] = []
    try:
        yield made
    finally:
        await prisma.models.User.prisma().delete_many(where={"id": {"in": made}})
