"""Real-database coverage for the id-only library lookup by graph.

``get_library_agent_id_in_tenant`` tells whether the user's library holds a
graph without loading the entry. With ``organization_id`` only an entry in that
organization or an untagged one counts, as ``in_tenant`` reads them, so an
External API call's graph filter never reaches another organization's entry.
"""

import uuid

import pytest
from prisma.models import AgentGraph, LibraryAgent, Organization, OrgMember, User

from backend.util.test import SpinTestServer

from .db import get_library_agent_id_in_tenant

_seeded_user_ids: list[str] = []
_seeded_org_ids: list[str] = []


@pytest.fixture(autouse=True)
async def _clean_seeded_rows():
    """Delete what each test made; every row belongs to a user from ``_user``."""
    yield
    user_ids = list(_seeded_user_ids)
    org_ids = list(_seeded_org_ids)
    _seeded_user_ids.clear()
    _seeded_org_ids.clear()
    if not user_ids:
        return
    # An entry blocks the delete of its graph, so entries go first.
    await LibraryAgent.prisma().delete_many(where={"userId": {"in": user_ids}})
    await AgentGraph.prisma().delete_many(where={"userId": {"in": user_ids}})
    await User.prisma().delete_many(where={"id": {"in": user_ids}})
    await Organization.prisma().delete_many(where={"id": {"in": org_ids}})


async def _user() -> str:
    """A user made directly: signing one up would also make a personal
    organization, which the cleanup doesn't delete."""
    user_id = str(uuid.uuid4())
    await User.prisma().create(
        data={"id": user_id, "email": f"lib-lookup-{user_id[:8]}@example.com"}
    )
    _seeded_user_ids.append(user_id)
    return user_id


async def _org(user_id: str, label: str | None) -> str | None:
    """The user's organization named *label* in this test, made on first use
    with the user in it: an entry is tagged only with an organization its
    owner belongs to."""
    if label is None:
        return None
    org_id = f"{label}-{user_id[:8]}"
    if org_id not in _seeded_org_ids:
        await Organization.prisma().create(
            data={"id": org_id, "name": org_id, "slug": org_id}
        )
        await OrgMember.prisma().create(data={"orgId": org_id, "userId": user_id})
        _seeded_org_ids.append(org_id)
    return org_id


async def _entries_of_one_graph(
    user_id: str, organizations: list[str | None]
) -> list[LibraryAgent]:
    """One library entry per version of a new graph, tagged in turn with the
    user's organization of that label."""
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
                    "organizationId": await _org(user_id, organization_id),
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

    entry_id = await get_library_agent_id_in_tenant(
        user, entries[0].agentGraphId, organization_id=await _org(user, tenant)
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

    entry_id = await get_library_agent_id_in_tenant(
        user, entry.agentGraphId, organization_id=await _org(user, "org-a")
    )

    assert entry_id == (entry.id if counts else None)
