"""Library reads that don't need each other's answers run side by side: each
stand-in below answers only once all of them are being awaited."""

import asyncio
from types import SimpleNamespace
from typing import cast
from unittest.mock import AsyncMock, MagicMock, patch

import prisma.models
import pytest
from prisma.enums import OwnerType

from backend.api.features.library import _get_many
from backend.api.features.library import db as library_db
from backend.api.features.library import model as library_model
from backend.api.features.library import shared_entries
from backend.data import graph as graph_db
from backend.data import ownership
from backend.util.testing import Rendezvous

USER_ID = "user-1"


@pytest.mark.asyncio
async def test_a_library_page_counts_its_runs_while_its_schedules_are_read() -> None:
    """The page, its total and the schedules meet; the run counts then start
    from the page alone, so a scheduler still answering doesn't hold them."""
    meeting = Rendezvous(3)
    counts_started = asyncio.Event()

    async def read_schedules(*_args: object, **_kwargs: object) -> dict[str, str]:
        await meeting.arrive()
        async with asyncio.timeout(10):
            await counts_started.wait()
        return {"g1": "soon"}

    async def count_runs(*_args: object, **_kwargs: object) -> dict[str, int]:
        counts_started.set()
        return {}

    agents = MagicMock()
    agents.find_many = meeting.returning([])
    agents.count = meeting.returning(61)
    execution_counts = AsyncMock(side_effect=count_runs)
    with (
        patch.object(prisma.models.LibraryAgent, "prisma", return_value=agents),
        patch.object(library_db, "_fetch_schedule_info", read_schedules),
        patch.object(library_db, "_fetch_execution_counts", execution_counts),
    ):
        response = await library_db.list_library_agents(USER_ID, page=2, page_size=30)

    assert response.agents == []
    assert (response.pagination.total_items, response.pagination.total_pages) == (
        61,
        3,
    )
    execution_counts.assert_awaited_once_with(USER_ID, [])


@pytest.mark.asyncio
async def test_a_library_page_gives_each_entry_its_workflows_run_count() -> None:
    row = SimpleNamespace(
        id="ua1",
        userId=USER_ID,
        agentGraphId="g1",
        agentGraphVersion=2,
        organizationId="org-1",
        teamId="team-1",
    )
    agents = MagicMock()
    agents.find_many = AsyncMock(return_value=[row])
    agents.count = AsyncMock(return_value=1)
    # Runs count per graph version and scope, so another scope's runs of the
    # same workflow don't reach this entry.
    execution_counts = AsyncMock(
        return_value={("g1", 2, "org-1", "team-1"): 7, ("g1", 2, "org-1", None): 3}
    )
    entry = library_model.LibraryAgent.model_construct(id="ua1")
    from_db = MagicMock(return_value=entry)
    with (
        patch.object(prisma.models.LibraryAgent, "prisma", return_value=agents),
        patch.object(library_db, "_fetch_schedule_info", AsyncMock(return_value={})),
        patch.object(library_db, "_fetch_execution_counts", execution_counts),
        patch.object(
            library_db,
            "_fetch_matching_store_version_ids",
            AsyncMock(return_value={("g1", 2): "listing-version-1"}),
        ),
        patch.object(
            shared_entries, "deletable_entries", AsyncMock(return_value={"ua1": True})
        ),
        patch.object(library_model.LibraryAgent, "from_db", from_db),
    ):
        response = await library_db.list_library_agents(USER_ID)

    assert response.agents == [entry]
    execution_counts.assert_awaited_once_with(USER_ID, [row])
    from_db.assert_called_once_with(
        row,
        execution_count_override=7,
        schedule_info={},
        store_listing_version_id="listing-version-1",
        can_delete=True,
    )


@pytest.mark.asyncio
async def test_a_library_agents_sub_graphs_and_schedule_are_read_side_by_side() -> None:
    meeting = Rendezvous(2)
    row = SimpleNamespace(
        id="ua1",
        userId=USER_ID,
        ownerType=OwnerType.USER,
        agentGraphId="g1",
        agentGraphVersion=1,
        isArchived=False,
        organizationId=None,
        teamId=None,
        AgentGraph=SimpleNamespace(id="g1"),
    )
    agents = MagicMock()
    agents.find_many = AsyncMock(return_value=[row])
    agents.find_first = AsyncMock(return_value=row)
    from_db = MagicMock(return_value="library agent")
    with (
        patch.object(prisma.models.LibraryAgent, "prisma", return_value=agents),
        patch.object(graph_db, "get_sub_graphs", meeting.returning(["sub"])),
        patch.object(
            library_db, "_fetch_schedule_info", meeting.returning({"g1": "soon"})
        ),
        patch.object(library_model.LibraryAgent, "from_db", from_db),
    ):
        agent = await library_db.get_library_agent_by_graph_id(USER_ID, "g1")

    assert agent == "library agent"
    from_db.assert_called_once_with(
        row, sub_graphs=["sub"], schedule_info={"g1": "soon"}, can_update=None
    )


@pytest.mark.asyncio
async def test_a_presets_page_and_its_total_are_read_side_by_side() -> None:
    meeting = Rendezvous(2)
    presets = MagicMock()
    presets.find_many = meeting.returning([])
    presets.count = meeting.returning(4)
    with patch.object(prisma.models.AgentPreset, "prisma", return_value=presets):
        response = await library_db.list_presets(USER_ID, page=1, page_size=3)

    assert response.presets == []
    assert (response.pagination.total_items, response.pagination.total_pages) == (
        4,
        2,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("read", ["listed", "by ids", "one"])
async def test_a_failed_role_read_leaves_can_delete_unchecked_not_the_read_failed(
    read: str, caplog: pytest.LogCaptureFixture
) -> None:
    def entry(entry_id: str, team_id: str | None) -> SimpleNamespace:
        return SimpleNamespace(
            id=entry_id,
            userId=USER_ID,
            ownerType=OwnerType.USER,
            agentGraphId="g1",
            agentGraphVersion=2,
            organizationId="org-1",
            teamId=team_id,
            isArchived=False,
            AgentGraph=SimpleNamespace(id="g1"),
        )

    # Only the one in a team needs the person's role there.
    rows = [entry("mine", None), entry("in-a-team", "team-1")]
    agents = MagicMock()
    agents.find_many = AsyncMock(return_value=rows)
    agents.count = AsyncMock(return_value=2)
    agents.find_first = AsyncMock(side_effect=rows)

    def from_db(
        row: SimpleNamespace, can_delete: bool | None, **_: object
    ) -> library_model.LibraryAgent:
        return library_model.LibraryAgent.model_construct(
            id=row.id, can_delete=can_delete
        )

    with (
        patch.object(prisma.models.LibraryAgent, "prisma", return_value=agents),
        patch.object(library_db, "_fetch_schedule_info", AsyncMock(return_value={})),
        patch.object(_get_many, "_fetch_schedule_info", AsyncMock(return_value={})),
        patch.object(library_db, "_fetch_execution_counts", AsyncMock(return_value={})),
        patch.object(_get_many, "_fetch_execution_counts", AsyncMock(return_value={})),
        patch.object(
            library_db, "_fetch_matching_store_version_ids", AsyncMock(return_value={})
        ),
        patch.object(library_db, "_fetch_store_listing", AsyncMock(return_value=None)),
        patch.object(_get_many, "_fetch_store_listing", AsyncMock(return_value=None)),
        patch.object(
            _get_many,
            "places_open_to",
            AsyncMock(return_value={("org-1", None), ("org-1", "team-1")}),
        ),
        patch.object(graph_db, "get_sub_graphs", AsyncMock(return_value=[])),
        patch.object(graph_db, "graph_model_reusing_sub_graph_models"),
        patch.object(
            _get_many,
            "_AgentDetails",
            lambda **details: SimpleNamespace(**details),
        ),
        patch.object(library_model.LibraryAgent, "from_db", from_db),
        patch.object(
            ownership, "deletable_places", AsyncMock(side_effect=RuntimeError("db"))
        ),
    ):
        if read == "listed":
            found = (await library_db.list_library_agents(USER_ID)).agents
        elif read == "by ids":
            found = await _get_many.get_library_agents_by_ids(
                ["mine", "in-a-team"], USER_ID
            )
        else:
            found = [
                (await library_db._get_checked_library_agent(row, USER_ID))({})
                for row in cast(list[prisma.models.LibraryAgent], rows)
            ]

    assert [(agent.id, agent.can_delete) for agent in found] == [
        ("mine", True),
        ("in-a-team", None),
    ]
    assert "Could not check whether user" in caplog.text


@pytest.mark.parametrize(
    "library_name, graph_name, expected",
    [
        (None, "Builder workflow", "Builder workflow"),
        ("Published name", "Original name", "Published name"),
        ("", "Original name", ""),
        (None, None, ""),
    ],
)
async def test_run_reference_uses_the_library_display_name(
    library_name: str | None, graph_name: str | None, expected: str
) -> None:
    row = SimpleNamespace(
        id="library-id",
        userId=USER_ID,
        ownerType=OwnerType.USER,
        agentGraphId="graph-id",
        agentGraphVersion=1,
        organizationId=None,
        teamId=None,
        isArchived=False,
        name=library_name,
        AgentGraph=SimpleNamespace(name=graph_name),
        imageUrl=None,
        isDeleted=False,
    )
    agents = MagicMock()
    agents.find_many = AsyncMock(return_value=[row])
    with patch.object(prisma.models.LibraryAgent, "prisma", return_value=agents):
        refs = await library_db.get_library_agent_refs_by_graph_ids(
            USER_ID, ["graph-id"]
        )

    assert [ref.name for ref in refs] == [expected]


@pytest.mark.asyncio
async def test_a_failed_read_leaves_can_update_unchecked(
    caplog: pytest.LogCaptureFixture,
) -> None:
    shared = prisma.models.LibraryAgent.model_construct(
        id="ua1", ownerType=OwnerType.TEAM, organizationId="org-1", teamId="team-1"
    )
    workflows = MagicMock()
    workflows.find_many = AsyncMock(side_effect=ConnectionError("no answer"))
    with patch.object(prisma.models.ExpertWorkflow, "prisma", return_value=workflows):
        told = await shared_entries.updatable_entries([shared], USER_ID)

    assert told == {}
    assert "Could not check" in caplog.text
