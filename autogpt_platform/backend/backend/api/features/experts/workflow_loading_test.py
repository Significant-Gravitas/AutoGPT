from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import prisma.models
import pytest

from backend.api.features.experts import experts_db
from backend.api.features.experts.models import Expert


@pytest.mark.asyncio
@pytest.mark.parametrize("with_metrics", [True, False])
async def test_roster_skips_nodes_but_detail_loads_workflow_chain(with_metrics):
    graph = prisma.models.AgentGraph.model_construct(
        name="My workflow",
        description="Created in the library",
        Nodes=None,
        organizationId="org-1",
    )
    workflow = prisma.models.ExpertWorkflow.model_construct(
        id="workflow-1",
        storeListingVersionId=None,
        libraryAgentId="library-1",
        LibraryAgent=prisma.models.LibraryAgent.model_construct(
            agentGraphId="graph-1",
            name=None,
            description=None,
            AgentGraph=graph,
            organizationId="org-1",
        ),
        StoreListingVersion=None,
    )
    # Hired into the owner's organization, which they may still view.
    row = prisma.models.Expert.model_construct(
        id="expert-1", organizationId="org-1", Workflows=[workflow]
    )
    client = SimpleNamespace(
        find_many=AsyncMock(return_value=[row]), find_first=AsyncMock(return_value=row)
    )

    def convert(expert, *_args, **_kwargs):
        return Expert.model_construct(
            id=expert.id,
            workflows=[experts_db._to_workflow_ref(w) for w in expert.Workflows],
        )

    with (
        patch.object(prisma.models.Expert, "prisma", return_value=client),
        patch.object(
            experts_db, "has_live_resource_access", new=AsyncMock(return_value=True)
        ),
        patch.object(experts_db, "_latest_runs", new=AsyncMock(return_value={})),
        patch.object(experts_db, "_weekly_spends", new=AsyncMock(return_value={})),
        patch.object(experts_db, "get_weekly_spend", new=AsyncMock(return_value=0)),
        patch.object(
            experts_db, "expert_credential_providers", new=AsyncMock(return_value={})
        ),
        patch.object(experts_db, "to_model", side_effect=convert),
    ):
        roster = await experts_db.list_experts(
            "owner-1", with_metrics=with_metrics, organization_id="org-1"
        )
        graph.Nodes = [
            prisma.models.AgentNode.model_construct(
                agentBlockId="c0a8e994-ebf1-4a9c-a4d8-89d09c86741b",
                constantInput="{}",
            )
        ]
        detail = await experts_db.get_expert("owner-1", row.id)

    roster_graph = client.find_many.await_args.kwargs["include"]["Workflows"][
        "include"
    ]["LibraryAgent"]["include"]["AgentGraph"]
    detail_graph = client.find_first.await_args.kwargs["include"]["Workflows"][
        "include"
    ]["LibraryAgent"]["include"]["AgentGraph"]
    assert roster_graph is True
    assert detail_graph["include"]["Nodes"] is True
    assert roster[0].workflows[0].name == "My workflow"
    assert roster[0].workflows[0].description == "Created in the library"
    assert roster[0].workflows[0].chain == []
    assert detail is not None
    assert [item.kind for item in detail.workflows[0].chain] == ["input"]


@pytest.mark.parametrize(
    "stored_name, from_listing, name, name_is_graph_title",
    [
        # A builder entry keeps no name, so it shows the graph's title.
        (None, False, "Q3 Acme pricing", True),
        ("Lead Finder", False, "Lead Finder", False),
        (None, True, "Published name", False),
    ],
)
def test_workflow_ref_says_when_its_name_is_the_graph_title(
    stored_name: str | None, from_listing: bool, name: str, name_is_graph_title: bool
):
    library_agent = prisma.models.LibraryAgent.model_construct(
        agentGraphId="graph-1",
        name=stored_name,
        description=None,
        AgentGraph=prisma.models.AgentGraph.model_construct(
            name="Q3 Acme pricing", description=None, Nodes=None
        ),
    )
    listing = (
        prisma.models.StoreListingVersion.model_construct(
            name="Published name", description="", AgentGraph=None
        )
        if from_listing
        else None
    )
    row = prisma.models.ExpertWorkflow.model_construct(
        id="workflow-1",
        storeListingVersionId="listing-1" if from_listing else None,
        libraryAgentId="library-1",
        LibraryAgent=library_agent,
        StoreListingVersion=listing,
    )

    ref = experts_db._to_workflow_ref(row)

    assert (ref.name, ref.name_is_graph_title) == (name, name_is_graph_title)
