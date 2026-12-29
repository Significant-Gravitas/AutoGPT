"""What becomes of an expert's workflow when the library entry it was installed
from goes away, against a real database: it goes with a permanent delete, and
moves to the entry that stays when two entries end up on one version. In a
person's own organization and in a company, and for every member's experts."""

import uuid
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

import prisma.models
import pytest
from prisma.enums import OwnerType

from backend.api.features.experts import experts_db
from backend.api.features.library import db as library_db
from backend.api.features.library._add_to_library import library_scope_key
from backend.api.features.orgs import db as orgs_db
from backend.data.graph import (
    delete_graph_permanently,
    delete_shared_graph_permanently,
)
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.mark.parametrize("company", [False, True])
async def test_a_permanent_delete_takes_the_workflow_off_the_expert(
    server: SpinTestServer, company: bool
):
    user_id = await _user()
    place = await _company(user_id) if company else await _personal(user_id)
    elsewhere = await _company(user_id)
    expert_id = await _expert(user_id, place)
    deleted, kept = [await _entry(user_id, place) for _ in range(2)]
    # A version of the deleted workflow saved in another organization stays.
    await _version(deleted.agentGraphId, 2, user_id, elsewhere)
    other_expert_id = await _expert(user_id, elsewhere)
    other = await _entry(user_id, elsewhere, deleted.agentGraphId, version=2)
    await _install(expert_id, deleted)
    kept_row = await _install(expert_id, kept)
    other_row = await _install(other_expert_id, other)

    assert await delete_graph_permanently(deleted.agentGraphId, user_id, place) == 1

    assert await _rows(expert_id) == {kept_row: kept.id}
    assert await _shown(user_id, expert_id) == [kept_row]
    assert await _rows(other_expert_id) == {other_row: other.id}


@pytest.mark.parametrize("company", [False, True])
async def test_removing_an_entry_for_good_takes_its_workflow_off_the_expert(
    server: SpinTestServer, company: bool
):
    user_id = await _user()
    place = await _company(user_id) if company else await _personal(user_id)
    expert_id = await _expert(user_id, place)
    removed, kept = [await _entry(user_id, place) for _ in range(2)]
    await _install(expert_id, removed)
    kept_row = await _install(expert_id, kept)
    # The same workflow, on an expert in another organization.
    elsewhere = await _company(user_id)
    await _version(removed.agentGraphId, 2, user_id, elsewhere)
    other = await _entry(user_id, elsewhere, removed.agentGraphId, version=2)
    other_expert_id = await _expert(user_id, elsewhere)
    other_row = await _install(other_expert_id, other)

    # No schedule here, and the scheduler service may still be starting.
    with patch.object(library_db, "_cleanup_schedules_for_graph", new=AsyncMock()):
        await library_db.delete_library_agent(
            removed.id, user_id, soft_delete=False, organization_id=place
        )

    assert await _rows(expert_id) == {kept_row: kept.id}
    assert await _rows(other_expert_id) == {other_row: other.id}


async def test_deleting_an_organizations_workflow_clears_each_members_experts(
    server: SpinTestServer,
):
    owner, member = await _user(), await _user()
    place = await _company(owner)
    await orgs_db.add_org_member(place, member)
    graph_id = await _graph(None, place, versions=1)
    rows = {}
    for user_id in (owner, member):
        expert_id = await _expert(user_id, place)
        own = await _entry(user_id, place)
        await _install(expert_id, await _entry(user_id, place, graph_id))
        rows[expert_id] = {await _install(expert_id, own): own.id}

    assert await delete_shared_graph_permanently(graph_id, place, None) == 1

    for expert_id, expected in rows.items():
        assert await _rows(expert_id) == expected


@pytest.mark.parametrize("company", [False, True])
async def test_a_version_switch_keeps_the_workflow_on_each_expert(
    server: SpinTestServer, company: bool
):
    user_id = await _user()
    place = await _company(user_id) if company else await _personal(user_id)
    graph_id = await _graph(user_id, place, versions=2)
    stays = await _entry(user_id, place, graph_id, version=1)
    gives_way = await _entry(user_id, place, graph_id, version=2)
    # The same workflow, on the version switched to, in another organization.
    elsewhere = await _company(user_id)
    other = await _entry(user_id, elsewhere, graph_id, version=2)
    other_expert_id = await _expert(user_id, elsewhere)
    other_row = await _install(other_expert_id, other)

    only_there, has_both, both_scheduled = [
        await _expert(user_id, place) for _ in range(3)
    ]
    moved = await _install(only_there, gives_way, schedule_id="sched-moved")
    await _install(has_both, stays)
    scheduled = await _install(has_both, gives_way, schedule_id="sched-kept")
    first = await _install(both_scheduled, stays, schedule_id="sched-1")
    second = await _install(both_scheduled, gives_way, schedule_id="sched-2")

    await _switch(user_id, graph_id, place, stays)

    assert await _rows(only_there) == {moved: stays.id}
    # A row with a schedule is never dropped: nothing could stop it afterwards.
    assert await _rows(has_both) == {scheduled: stays.id}
    assert await _rows(both_scheduled) == {first: stays.id, second: stays.id}
    assert await _rows(other_expert_id) == {other_row: other.id}
    assert (
        await prisma.models.LibraryAgent.prisma().find_unique(
            where={"id": gives_way.id}
        )
        is None
    )


async def test_a_version_switch_leaves_one_unscheduled_row(server: SpinTestServer):
    user_id = await _user()
    place = await _personal(user_id)
    graph_id = await _graph(user_id, place, versions=2)
    stays = await _entry(user_id, place, graph_id, version=1)
    gives_way = await _entry(user_id, place, graph_id, version=2)
    expert_id = await _expert(user_id, place)
    # The oldest row is kept, so which one that is can't be left to the clock.
    now = datetime.now(timezone.utc)
    first = await _install(expert_id, stays, created_at=now - timedelta(minutes=1))
    await _install(expert_id, gives_way, created_at=now)

    await _switch(user_id, graph_id, place, stays)

    assert await _rows(expert_id) == {first: stays.id}


async def test_a_version_switch_does_not_bring_back_a_deleted_workflow(
    server: SpinTestServer,
):
    user_id = await _user()
    place = await _personal(user_id)
    graph_id = await _graph(user_id, place, versions=2)
    stays = await _entry(user_id, place, graph_id, version=1)
    deleted = await _entry(user_id, place, graph_id, version=2)
    expert_id = await _expert(user_id, place)
    await _install(expert_id, deleted)
    await prisma.models.LibraryAgent.prisma().update(
        where={"id": deleted.id}, data={"isDeleted": True}
    )

    await _switch(user_id, graph_id, place, stays)

    assert await _rows(expert_id) == {}


async def _switch(
    user_id: str,
    graph_id: str,
    organization_id: str,
    entry: prisma.models.LibraryAgent,
) -> None:
    with (
        patch.object(library_db, "schedule_library_agent_embedding"),
        patch.object(library_db, "_fetch_schedule_info", return_value={}),
    ):
        await library_db.update_agent_version_in_library(
            user_id,
            graph_id,
            2,
            organization_id=organization_id,
            library_agent_id=entry.id,
            organization_ids=frozenset({organization_id}),
        )


async def _rows(expert_id: str) -> dict[str, str | None]:
    rows = await prisma.models.ExpertWorkflow.prisma().find_many(
        where={"expertId": expert_id}
    )
    return {row.id: row.libraryAgentId for row in rows}


async def _shown(user_id: str, expert_id: str) -> list[str]:
    expert = await experts_db.get_expert(user_id, expert_id)
    assert expert is not None
    return [workflow.id for workflow in expert.workflows]


async def _user() -> str:
    user = await get_or_create_user(
        {"sub": str(uuid.uuid4()), "email": f"entry-{uuid.uuid4().hex}@example.com"}
    )
    return user.id


async def _personal(user_id: str) -> str:
    organization_id, _ = await orgs_db.get_user_default_team(user_id)
    assert organization_id is not None
    return organization_id


async def _company(user_id: str) -> str:
    return (await orgs_db.create_org("Entry org", f"entry-{uuid.uuid4()}", user_id)).id


async def _expert(user_id: str, organization_id: str) -> str:
    expert = await prisma.models.Expert.prisma().create(
        data={
            "ownerUserId": user_id,
            "organizationId": organization_id,
            "name": "Scout",
            "role": "Research",
            "identity": "You are Scout.",
        }
    )
    return expert.id


async def _graph(user_id: str | None, organization_id: str, *, versions: int) -> str:
    """A person's workflow, or the organization's own without a *user_id*."""
    graph_id = str(uuid.uuid4())
    for version in range(1, versions + 1):
        await _version(graph_id, version, user_id, organization_id)
    return graph_id


async def _version(
    graph_id: str, version: int, user_id: str | None, organization_id: str
) -> None:
    await prisma.models.AgentGraph.prisma().create(
        data={
            "id": graph_id,
            "version": version,
            "name": "Sort",
            "organizationId": organization_id,
            **({"userId": user_id} if user_id else {"ownerType": OwnerType.ORG}),
        }
    )


async def _entry(
    user_id: str, organization_id: str, graph_id: str | None = None, version: int = 1
) -> prisma.models.LibraryAgent:
    graph_id = graph_id or await _graph(user_id, organization_id, versions=1)
    return await prisma.models.LibraryAgent.prisma().create(
        data={
            "userId": user_id,
            "agentGraphId": graph_id,
            "agentGraphVersion": version,
            "organizationId": organization_id,
            "scopeKey": library_scope_key(organization_id, None),
        }
    )


async def _install(
    expert_id: str,
    entry: prisma.models.LibraryAgent,
    schedule_id: str | None = None,
    created_at: datetime | None = None,
) -> str:
    row = await prisma.models.ExpertWorkflow.prisma().create(
        data={
            "expertId": expert_id,
            "libraryAgentId": entry.id,
            "scheduleId": schedule_id,
            "createdAt": created_at or datetime.now(timezone.utc),
        }
    )
    return row.id
