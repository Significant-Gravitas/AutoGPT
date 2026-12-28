"""A workflow transferred out of someone's personal organization into a
company's and back: the second transfer completes, and their own entry for it
is live again in the personal organization's default team, where the database
keeps a personal organization's rows. Against the real database: the clash
this guards against is between the entry the transfer looks for and the one
the database keeps."""

from uuid import uuid4

import pytest
from prisma.models import AgentGraph, LibraryAgent, TransferRequest

from backend.api.features.orgs.db import create_org, get_user_default_team
from backend.api.features.transfers import db as transfers_db
from backend.data import graph as graph_db
from backend.data.db import prisma
from backend.data.user import get_or_create_user
from backend.usecases.sample import create_test_graph
from backend.util.test import SpinTestServer


async def _person() -> str:
    user = await get_or_create_user(
        {"sub": str(uuid4()), "email": f"round-trip-{uuid4().hex[:8]}@example.com"}
    )
    return user.id


async def _transfer(
    graph_id: str, source: tuple[str, str], target: tuple[str, str]
) -> None:
    """Move *graph_id* from *source* to *target*, each (org, its admin)."""
    (source_org, source_admin), (target_org, target_admin) = source, target
    request = await transfers_db.create_transfer(
        source_org_id=source_org,
        target_org_id=target_org,
        resource_type="AgentGraph",
        resource_id=graph_id,
        user_id=source_admin,
    )
    await transfers_db.approve_transfer(request.id, source_admin, source_org)
    await transfers_db.approve_transfer(request.id, target_admin, target_org)
    await transfers_db.execute_transfer(request.id, source_admin, source_org)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_workflow_goes_out_of_a_personal_organization_and_back(
    server: SpinTestServer,
):
    person, colleague = await _person(), await _person()
    personal, default_team = await get_user_default_team(person)
    assert personal is not None and default_team is not None
    company = await create_org("Round trip", f"round-trip-{uuid4()}", colleague)
    orgs = [personal, company.id]
    try:
        graph = await graph_db.create_graph(
            graph_db.make_graph_model(create_test_graph(), person),
            person,
            organization_id=personal,
            team_id=default_team,
        )
        await LibraryAgent.prisma().create(
            data={
                "userId": person,
                "agentGraphId": graph.id,
                "agentGraphVersion": graph.version,
                "isCreatedByUser": True,
                "organizationId": personal,
                "teamId": default_team,
            }
        )

        await _transfer(graph.id, (personal, person), (company.id, colleague))
        await _transfer(graph.id, (company.id, colleague), (personal, person))

        rows = await AgentGraph.prisma().find_many(where={"id": graph.id})
        assert {(row.organizationId, row.teamId) for row in rows} == {
            (personal, default_team)
        }
        entries = await LibraryAgent.prisma().find_many(
            where={"agentGraphId": graph.id, "userId": person}
        )
        assert [(e.organizationId, e.teamId, e.isDeleted) for e in entries] == [
            (personal, default_team, False)
        ]
    finally:
        await TransferRequest.prisma().delete_many(
            where={
                "OR": [
                    {"sourceOrganizationId": {"in": orgs}},
                    {"targetOrganizationId": {"in": orgs}},
                ]
            }
        )
        await prisma.user.delete_many(where={"id": {"in": [person, colleague]}})
        await prisma.organization.delete_many(where={"id": {"in": orgs}})
