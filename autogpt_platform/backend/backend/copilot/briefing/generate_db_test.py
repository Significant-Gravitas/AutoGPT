"""The briefing's own queries against a real Postgres. The other tests mock
them, so a filter the schema refuses passes there."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
import pytest_asyncio
from prisma.enums import AgentExecutionStatus
from prisma.models import AgentGraph, AgentGraphExecution, LibraryAgent
from pytest_mock import MockerFixture

from backend.api.features.orgs.db import create_org, get_user_default_team
from backend.data import db
from backend.data.user import get_or_create_user

from . import generate


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    owned_connection = not db.is_connected()
    if owned_connection:
        await db.connect()
    user = await get_or_create_user(
        {"sub": str(uuid4()), "email": f"briefing-{uuid4().hex[:8]}@example.com"}
    )
    try:
        yield user.id
    finally:
        if owned_connection:
            await db.disconnect()


@pytest.mark.asyncio(loop_scope="session")
async def test_briefing_lists_the_personal_runs_only(
    user_id: str, mocker: MockerFixture
):
    mocker.patch.object(generate, "compose_narrative", AsyncMock(return_value=None))
    personal_org, _ = await get_user_default_team(user_id)
    assert personal_org
    team_org = await create_org("Briefing", f"briefing-{uuid4().hex[:8]}", user_id)
    entry_id = await _workflow_with_a_run(user_id, personal_org, "Daily digest")
    await _workflow_with_a_run(user_id, team_org.id, "Team report")

    content = await generate._compose_fresh_briefing(user_id, datetime.now(UTC), "UTC")

    assert content is not None
    assert content.completed_total == 1
    [run] = content.run_items
    assert run.agent_name == "Daily digest"
    assert run.link and entry_id in run.link


async def _workflow_with_a_run(user_id: str, organization_id: str, name: str) -> str:
    graph = await AgentGraph.prisma().create(
        data={"name": name, "userId": user_id, "organizationId": organization_id}
    )
    entry = await LibraryAgent.prisma().create(
        data={
            "name": name,
            "userId": user_id,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "organizationId": organization_id,
        }
    )
    await AgentGraphExecution.prisma().create(
        data={
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "userId": user_id,
            "organizationId": organization_id,
            "executionStatus": AgentExecutionStatus.COMPLETED,
        }
    )
    return entry.id
