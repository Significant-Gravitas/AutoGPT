import datetime
import json

import prisma.enums
import prisma.models
import pytest

from backend.api.features.library.triggers import setup_triggered_preset
from backend.blocks.io import AgentGoogleDriveFileInputBlock
from backend.data import graph as graph_db
from backend.util.service import _build_return_adapter

from . import model as library_model


def _make_library_agent(
    *,
    graph_id: str = "g1",
    executions: list | None = None,
    name: str | None = None,
    description: str | None = None,
    organization_id: str | None = None,
    team_id: str | None = None,
    graph_owner_id: str = "u1",
    nodes: list | None = None,
) -> prisma.models.LibraryAgent:
    return prisma.models.LibraryAgent(
        id="la1",
        scopeKey="__scope__",
        userId="u1",
        ownerType="USER",
        agentGraphId=graph_id,
        settings="{}",  # type: ignore
        agentGraphVersion=1,
        isCreatedByUser=True,
        isDeleted=False,
        isArchived=False,
        isHidden=False,
        name=name,
        description=description,
        createdAt=datetime.datetime.now(),
        updatedAt=datetime.datetime.now(),
        isFavorite=False,
        useGraphIsActiveVersion=True,
        organizationId=organization_id,
        teamId=team_id,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        AgentGraph=prisma.models.AgentGraph(
            id=graph_id,
            version=1,
            name="Agent",
            description="Desc",
            userId=graph_owner_id,
            ownerType="USER",
            isActive=True,
            createdAt=datetime.datetime.now(),
            visibility=prisma.enums.ResourceVisibility.PRIVATE,
            Executions=executions,
            Nodes=nodes,
            organizationId="org-1",
        ),
    )


@pytest.mark.parametrize(
    "graph_id, version",
    [("another-graph", 1), ("g1", 2)],
)
def test_from_db_refuses_a_graph_that_is_not_the_agents(graph_id: str, version: int):
    # Every field of the card is read off the graph it is given, so one built
    # for another workflow, or another version of this one, would describe that
    # workflow under this agent's name.
    agent = _make_library_agent()
    other = graph_db.GraphModel.from_db(
        _make_library_agent(graph_id=graph_id).AgentGraph
    )
    other.version = version

    with pytest.raises(ValueError, match="not this library agent's graph"):
        library_model.LibraryAgent.from_db(agent, graph=other)


def test_from_db_prefers_marketplace_name_and_description():
    """Snapshotted marketplace title/description override the graph's own."""
    agent = _make_library_agent(
        name="Published Title",
        description="Published description",
    )

    result = library_model.LibraryAgent.from_db(agent)

    assert result.name == "Published Title"
    assert result.description == "Published description"


def test_from_db_falls_back_to_graph_name_and_description():
    """User-created agents (no snapshot) fall back to the graph's values."""
    agent = _make_library_agent(name=None, description=None)

    result = library_model.LibraryAgent.from_db(agent)

    assert result.name == "Agent"
    assert result.description == "Desc"


def test_from_db_preserves_empty_marketplace_description():
    """An intentionally-empty published value is kept, not replaced by the graph.

    Only a missing snapshot (None) falls back; an empty string is a real value.
    """
    agent = _make_library_agent(name="Published Title", description="")

    result = library_model.LibraryAgent.from_db(agent)

    assert result.name == "Published Title"
    assert result.description == ""


def _store_listing(
    *, is_deleted: bool = False, with_active_version: bool = True
) -> prisma.models.StoreListing:
    now = datetime.datetime.now(datetime.timezone.utc)
    version = prisma.models.StoreListingVersion(
        id="slv1",
        version=3,
        createdAt=now,
        updatedAt=now,
        agentGraphId="g1",
        agentGraphVersion=3,
        name="Listed name",
        subHeading="",
        imageUrls=[],
        description="",
        categories=[],
        isFeatured=False,
        isDeleted=False,
        isAvailable=True,
        submissionStatus=prisma.enums.SubmissionStatus.APPROVED,
        storeListingId="sl1",
        organizationId="org-1",
    )
    profile = prisma.models.Profile(
        id="p1",
        createdAt=now,
        updatedAt=now,
        userId="creator",
        name="Creator",
        username="creator-slug",
        description="",
        links=[],
        avatarUrl=None,
        isFeatured=False,
    )
    return prisma.models.StoreListing(
        id="sl1",
        createdAt=now,
        updatedAt=now,
        isDeleted=is_deleted,
        hasApprovedVersion=True,
        slug="listed-agent",
        useForOnboarding=False,
        activeVersionId="slv1",
        agentGraphId="g1",
        owningUserId="creator",
        ActiveVersion=version if with_active_version else None,
        CreatorProfile=profile,
        owningOrgId="org-1",
    )


def test_from_db_shows_the_store_listing_it_is_given():
    """The library agent page reads `marketplace_listing` for the update
    banner, the changelog and the creator byline; it must come through even
    when the library agent runs an older version than the listing."""
    agent = _make_library_agent()

    result = library_model.LibraryAgent.from_db(agent, store_listing=_store_listing())

    assert result.marketplace_listing == library_model.MarketplaceListing(
        id="sl1",
        name="Listed name",
        slug="listed-agent",
        creator=library_model.MarketplaceListingCreator(
            name="Creator", id="p1", slug="creator-slug"
        ),
    )


@pytest.mark.parametrize(
    "listing",
    [
        None,
        _store_listing(is_deleted=True),
        _store_listing(with_active_version=False),
    ],
    ids=["no listing", "deleted listing", "no active version"],
)
def test_from_db_shows_no_listing_unless_it_is_live(listing):
    result = library_model.LibraryAgent.from_db(
        _make_library_agent(), store_listing=listing
    )

    assert result.marketplace_listing is None


def _file_input_node(graph_id: str) -> prisma.models.AgentNode:
    """An agent-level Google Drive file input whose default file was picked
    with the owner's credentials."""
    picked = {"_credentials_id": "owner-cred", "id": "sheet-1", "name": "Budget"}
    return prisma.models.AgentNode(
        id="file-input",
        agentBlockId=AgentGoogleDriveFileInputBlock().id,
        agentGraphId=graph_id,
        agentGraphVersion=1,
        constantInput=json.dumps({"name": "file", "value": picked}),
        metadata="{}",
    )


def test_from_db_hides_the_publishers_picked_file_from_other_libraries():
    """[SECRT-1772] A marketplace agent in another user's library: its input
    schema mustn't offer the publisher's picked file, and the credentials
    embedded in it, as a default. The runner picks their own file."""
    agent = _make_library_agent(
        graph_owner_id="publisher", nodes=[_file_input_node("g1")]
    )

    result = library_model.LibraryAgent.from_db(agent)

    assert "default" not in result.input_schema["properties"]["file"]
    assert "file" in result.input_schema["required"]


@pytest.mark.parametrize(
    "schedule_info, scheduled, unavailable",
    [
        (None, False, False),
        (library_model.ScheduleInfo(), False, False),
        (library_model.ScheduleInfo(next_runs={"g1": "2030-01-01T09:00"}), True, False),
        (library_model.ScheduleInfo(available=False), False, True),
    ],
)
def test_from_db_says_when_the_schedule_is_unknown(
    schedule_info: library_model.ScheduleInfo | None,
    scheduled: bool,
    unavailable: bool,
):
    result = library_model.LibraryAgent.from_db(
        _make_library_agent(graph_id="g1"), schedule_info=schedule_info
    )

    assert result.is_scheduled is scheduled
    assert result.next_scheduled_run == ("2030-01-01T09:00" if scheduled else None)
    assert result.schedule_info_unavailable is unavailable


def test_from_db_execution_count_override_covers_success_rate():
    """Covers execution_count_override is not None branch and executions/count > 0 block."""
    now = datetime.datetime.now(datetime.timezone.utc)
    exec1 = prisma.models.AgentGraphExecution(
        id="exec-1",
        agentGraphId="g1",
        agentGraphVersion=1,
        userId="u1",
        executionStatus=prisma.enums.AgentExecutionStatus.COMPLETED,
        createdAt=now,
        updatedAt=now,
        isDeleted=False,
        isShared=False,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        organizationId="org-1",
    )
    agent = _make_library_agent(executions=[exec1])

    result = library_model.LibraryAgent.from_db(agent, execution_count_override=1)

    assert result.execution_count == 1
    assert result.success_rate is not None
    assert result.success_rate == 100.0


def test_library_agent_from_db_surfaces_team_tenancy():
    """team_id/organization_id are surfaced from the row for list badges."""
    agent = _make_library_agent(organization_id="org-1", team_id="team-7")

    result = library_model.LibraryAgent.from_db(agent)

    assert result.organization_id == "org-1"
    assert result.team_id == "team-7"


def test_library_folder_from_db_surfaces_team_tenancy():
    """LibraryFolder.from_db carries the row's team tenancy for badges."""
    now = datetime.datetime.now()
    folder = prisma.models.LibraryFolder(
        id="f1",
        userId="u1",
        name="My Folder",
        createdAt=now,
        updatedAt=now,
        isDeleted=False,
        organizationId="org-1",
        teamId="team-7",
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
    )

    result = library_model.LibraryFolder.from_db(folder)

    assert result.organization_id == "org-1"
    assert result.team_id == "team-7"


def test_from_db_success_rate_uses_the_included_runs_not_the_full_count():
    """The override reports every run, but only the latest few are loaded;
    dividing their successes by the full count made 100 good runs read 1%."""
    now = datetime.datetime.now(datetime.timezone.utc)
    completed = prisma.models.AgentGraphExecution(
        id="exec-1",
        agentGraphId="g1",
        agentGraphVersion=1,
        userId="u1",
        executionStatus=prisma.enums.AgentExecutionStatus.COMPLETED,
        createdAt=now,
        updatedAt=now,
        isDeleted=False,
        isShared=False,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        organizationId="org-1",
    )
    failed = completed.model_copy(
        update={
            "id": "exec-2",
            "executionStatus": prisma.enums.AgentExecutionStatus.FAILED,
        }
    )
    agent = _make_library_agent(executions=[completed, failed])

    result = library_model.LibraryAgent.from_db(agent, execution_count_override=100)

    assert result.execution_count == 100
    assert result.success_rate == 50.0


@pytest.mark.asyncio
async def test_agent_preset_from_db(test_user_id: str):
    # Create mock DB agent
    db_agent = prisma.models.AgentPreset(
        deactivatedByExpertArchive=False,
        id="test-agent-123",
        createdAt=datetime.datetime.now(),
        updatedAt=datetime.datetime.now(),
        agentGraphId="agent-123",
        agentGraphVersion=1,
        name="Test Agent",
        description="Test agent description",
        isActive=True,
        userId=test_user_id,
        isDeleted=False,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        InputPresets=[
            prisma.models.AgentNodeExecutionInputOutput.model_validate(
                {
                    "id": "input-123",
                    "time": datetime.datetime.now(),
                    "name": "input1",
                    "data": '{"type": "string", "value": "test value"}',
                }
            )
        ],
        organizationId="org-1",
    )

    # Convert to LibraryAgentPreset
    agent = library_model.LibraryAgentPreset.from_db(db_agent)

    assert agent.id == "test-agent-123"
    assert agent.graph_version == 1
    assert agent.is_active is True
    assert agent.name == "Test Agent"
    assert agent.description == "Test agent description"
    assert agent.inputs == {"input1": {"type": "string", "value": "test value"}}


def _preset_row_with_webhook() -> prisma.models.AgentPreset:
    """A trigger preset as the library loads it: webhook row included, signing
    material and all."""
    return prisma.models.AgentPreset(
        deactivatedByExpertArchive=False,
        id="preset-1",
        createdAt=datetime.datetime.now(),
        updatedAt=datetime.datetime.now(),
        agentGraphId="g1",
        agentGraphVersion=1,
        name="p",
        description="",
        isActive=True,
        userId="u1",
        isDeleted=False,
        visibility=prisma.enums.ResourceVisibility.PRIVATE,
        InputPresets=[],
        webhookId="wh-1",
        Webhook=prisma.models.IntegrationWebhook.model_validate(
            {
                "id": "wh-1",
                "createdAt": datetime.datetime.now(),
                "userId": "u1",
                "organizationId": "org-1",
                "provider": "github",
                "credentialsId": "cred-1",
                "webhookType": "repo",
                "resource": "owner/repo",
                "events": ["pull_request"],
                "config": "{}",
                "secret": "super-secret-signing-key",
                "providerWebhookId": "gh-provider-123",
                "visibility": prisma.enums.ResourceVisibility.PRIVATE,
            }
        ),
        organizationId="org-1",
    )


def test_preset_serialization_redacts_webhook_signing_material():
    """A serialized preset must never leak the webhook's signing secret or
    provider webhook id (GHSA-4m2w-qfr5-9f3v), while still exposing the ingress
    URL and non-sensitive metadata the frontend needs."""
    preset = library_model.LibraryAgentPreset.from_db(_preset_row_with_webhook())

    dumped = preset.model_dump(mode="json")
    assert dumped["webhook"] is not None
    assert "secret" not in dumped["webhook"]
    assert "provider_webhook_id" not in dumped["webhook"]
    # Non-sensitive fields callers rely on are preserved.
    assert dumped["webhook"]["id"] == "wh-1"
    assert dumped["webhook"]["url"]

    # The secret must not leak through JSON string serialization either.
    serialized = preset.model_dump_json()
    assert "super-secret-signing-key" not in serialized
    assert "gh-provider-123" not in serialized


def test_preset_with_webhook_survives_the_rpc_round_trip():
    """The copilot executor gets presets from the database manager as JSON and
    rebuilds them with the RPC client's validator. A preset whose webhook cannot
    make that trip reaches the copilot tools as a dict, and every read of
    ``.webhook`` on it fails."""
    preset = library_model.LibraryAgentPreset.from_db(_preset_row_with_webhook())
    assert preset.webhook is not None
    adapter = _build_return_adapter(
        setup_triggered_preset,
        library_model.LibraryAgentPreset,
        "setup_triggered_preset",
    )
    assert adapter is not None

    delivered = adapter.validate_python(json.loads(preset.model_dump_json()))

    assert isinstance(delivered, library_model.LibraryAgentPreset)
    assert delivered.webhook is not None
    assert delivered.webhook.url == preset.webhook.url
    assert delivered.webhook.provider == preset.webhook.provider
