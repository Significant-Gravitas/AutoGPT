"""Real-database coverage for the id-only library lookup by graph.

``get_library_agent_id_by_graph_id`` tells whether the user's library holds a
graph without loading the entry. With ``organization_id`` only an entry in that
organization or an untagged one counts, as ``in_tenant`` reads them, so an
External API call's graph filter never reaches another organization's entry.
"""

import uuid

import pytest
from prisma.models import AgentGraph, LibraryAgent, User

from backend.util.test import SpinTestServer

from .db import get_library_agent_id_by_graph_id

_seeded_user_ids: list[str] = []


@pytest.fixture(autouse=True)
async def _clean_seeded_rows():
    """Delete what each test made; every row belongs to a user from ``_user``."""
    yield
    user_ids = list(_seeded_user_ids)
    _seeded_user_ids.clear()
    if not user_ids:
        return
    # An entry blocks the delete of its graph, so entries go first.
    await LibraryAgent.prisma().delete_many(where={"userId": {"in": user_ids}})
    await AgentGraph.prisma().delete_many(where={"userId": {"in": user_ids}})
    await User.prisma().delete_many(where={"id": {"in": user_ids}})


async def _user() -> str:
    """A user made directly: signing one up would also make a personal
    organization, which the cleanup doesn't delete."""
    user_id = str(uuid.uuid4())
    await User.prisma().create(
        data={"id": user_id, "email": f"lib-lookup-{user_id[:8]}@example.com"}
    )
    _seeded_user_ids.append(user_id)
    return user_id


async def _entries_of_one_graph(
    user_id: str, organizations: list[str | None]
) -> list[LibraryAgent]:
    """One library entry per version of a new graph, tagged in turn."""
    graph_id = str(uuid.uuid4())
    entries = []
    for version, organization_id in enumerate(organizations, start=1):
        await AgentGraph.prisma().create(
            data={
                "id": graph_id,
                "version": version,
                "name": "Graph Lookup Test",
                "userId": user_id,
            }
        )
        entries.append(
            await LibraryAgent.prisma().create(
                data={
                    "userId": user_id,
                    "agentGraphId": graph_id,
                    "agentGraphVersion": version,
                    "organizationId": organization_id,
                }
            )
        )
    return entries


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "organizations, tenant, found",
    [
        (["org-a"], "org-a", 0),
        ([None], "org-a", 0),
        (["org-b"], "org-a", None),
        (["org-b", "org-a"], "org-a", 1),
        (["org-b", None], "org-a", 1),
        (["org-b"], None, 0),
    ],
    ids=[
        "own organization",
        "untagged",
        "another organization only",
        "own beside another",
        "untagged beside another",
        "no organization asked",
    ],
)
async def test_an_organization_finds_only_its_own_and_untagged_entries(
    server: SpinTestServer,
    organizations: list[str | None],
    tenant: str | None,
    found: int | None,
):
    user = await _user()
    entries = await _entries_of_one_graph(user, organizations)

    entry_id = await get_library_agent_id_by_graph_id(
        user, entries[0].agentGraphId, organization_id=tenant
    )

    assert entry_id == (None if found is None else entries[found].id)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "flags, counts", [({"isArchived": True}, True), ({"isDeleted": True}, False)]
)
async def test_an_archived_entry_counts_and_a_deleted_one_does_not(
    server: SpinTestServer, flags: dict[str, bool], counts: bool
):
    """Archiving keeps a workflow's schedules and presets; deleting removes it."""
    user = await _user()
    (entry,) = await _entries_of_one_graph(user, ["org-a"])
    await LibraryAgent.prisma().update(where={"id": entry.id}, data=flags)

    entry_id = await get_library_agent_id_by_graph_id(
        user, entry.agentGraphId, organization_id="org-a"
    )

    assert entry_id == (entry.id if counts else None)
