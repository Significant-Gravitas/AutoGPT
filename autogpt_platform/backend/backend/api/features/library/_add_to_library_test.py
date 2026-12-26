from unittest.mock import AsyncMock, MagicMock, patch

import prisma.errors
import pytest
import pytest_asyncio

from backend.util.text_limits import MAX_GRAPH_NAME_LENGTH

from ._add_to_library import add_graph_to_library, marketplace_metadata


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def server():
    yield None


@pytest_asyncio.fixture(scope="session", loop_scope="session", autouse=True)
async def graph_cleanup():
    yield


def _make_slv(
    *,
    name: str = "Marketplace Title",
    description: str = "Marketplace description",
    image_urls: list[str] | None = None,
) -> MagicMock:
    slv = MagicMock(
        id="slv-id",
        description=description,
        imageUrls=(
            ["https://cdn.example.com/agent.png"] if image_urls is None else image_urls
        ),
    )
    slv.name = name  # `name` is reserved in the MagicMock ctor
    return slv


@pytest.mark.asyncio
async def test_add_graph_to_library_create_new_agent() -> None:
    """When no matching LibraryAgent exists, create inserts a new one, tagged
    with the org and team the add is made in."""
    graph_model = MagicMock(id="graph-id", version=2, nodes=[])
    created_agent = MagicMock(name="CreatedLibraryAgent")
    converted_agent = MagicMock(name="ConvertedLibraryAgent")

    with (
        patch(
            "backend.api.features.library._add_to_library.prisma.models.LibraryAgent.prisma"
        ) as mock_prisma,
        patch(
            "backend.api.features.library._add_to_library.library_model.LibraryAgent.from_db",
            return_value=converted_agent,
        ) as mock_from_db,
        patch(
            "backend.api.features.library._add_to_library._fetch_schedule_info",
            new=AsyncMock(return_value={}),
        ),
        patch(
            "backend.api.features.library._add_to_library.tenancy_for_new_row",
            new=AsyncMock(return_value=("org-lib", "team-lib")),
        ),
    ):
        mock_prisma.return_value.create = AsyncMock(return_value=created_agent)

        result = await add_graph_to_library(graph_model, "user-id", _make_slv())

    assert result is converted_agent
    mock_from_db.assert_called_once_with(
        created_agent,
        schedule_info={},
    )
    # Verify create was called with correct data
    create_call = mock_prisma.return_value.create.call_args
    create_data = create_call.kwargs["data"]
    assert create_data["User"] == {"connect": {"id": "user-id"}}
    assert create_data["AgentGraph"] == {
        "connect": {"graphVersionId": {"id": "graph-id", "version": 2}}
    }
    assert create_data["isCreatedByUser"] is False
    assert create_data["useGraphIsActiveVersion"] is False
    # Marketplace metadata is snapshotted onto the new LibraryAgent
    assert create_data["name"] == "Marketplace Title"
    assert create_data["description"] == "Marketplace description"
    assert create_data["imageUrl"] == "https://cdn.example.com/agent.png"
    assert create_data["organizationId"] == "org-lib"
    assert create_data["Team"] == {"connect": {"id": "team-lib"}}


@pytest.mark.asyncio
async def test_add_graph_to_library_uses_explicit_tenancy() -> None:
    graph_model = MagicMock(id="graph-id", version=2, nodes=[])
    created_agent = MagicMock(name="CreatedLibraryAgent")

    with (
        patch(
            "backend.api.features.library._add_to_library.prisma.models.LibraryAgent.prisma"
        ) as mock_prisma,
        patch(
            "backend.api.features.library._add_to_library.library_model.LibraryAgent.from_db",
            return_value=MagicMock(),
        ),
        patch(
            "backend.api.features.library._add_to_library._fetch_schedule_info",
            new=AsyncMock(return_value={}),
        ),
    ):
        mock_prisma.return_value.create = AsyncMock(return_value=created_agent)

        await add_graph_to_library(
            graph_model,
            "user-id",
            _make_slv(),
            organization_id="org-selected",
            team_id="team-selected",
        )

    create_data = mock_prisma.return_value.create.call_args.kwargs["data"]
    assert create_data["organizationId"] == "org-selected"
    assert create_data["Team"] == {"connect": {"id": "team-selected"}}


@pytest.mark.asyncio
async def test_add_graph_to_library_unique_violation_updates_existing() -> None:
    """UniqueViolationError on create falls back to update."""
    graph_model = MagicMock(id="graph-id", version=2, nodes=[])
    updated_agent = MagicMock(name="UpdatedLibraryAgent")
    converted_agent = MagicMock(name="ConvertedLibraryAgent")

    with (
        patch(
            "backend.api.features.library._add_to_library.prisma.models.LibraryAgent.prisma"
        ) as mock_prisma,
        patch(
            "backend.api.features.library._add_to_library.library_model.LibraryAgent.from_db",
            return_value=converted_agent,
        ) as mock_from_db,
        patch(
            "backend.api.features.library._add_to_library._fetch_schedule_info",
            new=AsyncMock(return_value={}),
        ),
        patch(
            "backend.api.features.library._add_to_library.tenancy_for_new_row",
            new=AsyncMock(return_value=("org-lib", "team-lib")),
        ),
    ):
        mock_prisma.return_value.create = AsyncMock(
            side_effect=prisma.errors.UniqueViolationError(
                MagicMock(), message="unique constraint"
            )
        )
        mock_prisma.return_value.update = AsyncMock(return_value=updated_agent)

        result = await add_graph_to_library(graph_model, "user-id", _make_slv())

    assert result is converted_agent
    mock_from_db.assert_called_once_with(
        updated_agent,
        schedule_info={},
    )
    # Verify update was called with correct where and data
    update_call = mock_prisma.return_value.update.call_args
    assert update_call.kwargs["where"] == {
        "userId_agentGraphId_agentGraphVersion_scopeKey": {
            "userId": "user-id",
            "agentGraphId": "graph-id",
            "agentGraphVersion": 2,
            "scopeKey": "org-lib:team-lib",
        }
    }
    update_data = update_call.kwargs["data"]
    assert update_data["isDeleted"] is False
    assert update_data["isArchived"] is False
    assert "settings" not in update_data
    # Restoring a soft-deleted agent refreshes the marketplace snapshot too
    assert update_data["name"] == "Marketplace Title"
    assert update_data["description"] == "Marketplace description"
    assert update_data["imageUrl"] == "https://cdn.example.com/agent.png"
    # Re-add must NOT touch tenancy — the existing row keeps its org/team.
    assert "organizationId" not in update_data
    assert "Team" not in update_data


@pytest.mark.asyncio
async def test_explicit_readd_moves_existing_agent_to_org_home() -> None:
    graph_model = MagicMock(id="graph-id", version=2, nodes=[])
    updated_agent = MagicMock(name="UpdatedLibraryAgent")

    with (
        patch(
            "backend.api.features.library._add_to_library.prisma.models.LibraryAgent.prisma"
        ) as mock_prisma,
        patch(
            "backend.api.features.library._add_to_library.library_model.LibraryAgent.from_db",
            return_value=MagicMock(),
        ),
        patch(
            "backend.api.features.library._add_to_library._fetch_schedule_info",
            new=AsyncMock(return_value={}),
        ),
    ):
        mock_prisma.return_value.create = AsyncMock(
            side_effect=prisma.errors.UniqueViolationError(
                MagicMock(), message="unique constraint"
            )
        )
        mock_prisma.return_value.update = AsyncMock(return_value=updated_agent)

        await add_graph_to_library(
            graph_model,
            "user-id",
            _make_slv(),
            organization_id="org-selected",
            team_id=None,
        )

    update_data = mock_prisma.return_value.update.call_args.kwargs["data"]
    assert update_data["organizationId"] == "org-selected"
    assert update_data["teamId"] is None


@pytest.mark.asyncio
async def test_a_transactional_add_without_an_org_is_refused_before_any_write() -> None:
    """Inside a transaction the org can't be looked up, since its queries would
    leave the transaction's client, so a caller naming none is refused rather
    than given no org, and nothing is written."""
    with (
        patch(
            "backend.api.features.library._add_to_library.tenancy_for_new_row",
            new_callable=AsyncMock,
        ) as tenancy,
        patch(
            "backend.api.features.library._add_to_library._upsert_library_agent",
            new_callable=AsyncMock,
        ) as upsert,
    ):
        with pytest.raises(ValueError, match="resolved before the transaction"):
            await add_graph_to_library(
                MagicMock(id="graph-id", version=2, nodes=[]),
                "user-id",
                _make_slv(),
                tx=MagicMock(),
            )

    tenancy.assert_not_awaited()
    upsert.assert_not_awaited()


def test_marketplace_metadata_returns_first_image() -> None:
    """Pulls name/description and the first image URL from the listing version."""
    slv = _make_slv(
        image_urls=[
            "https://cdn.example.com/a.png",
            "https://cdn.example.com/b.png",
        ]
    )

    assert marketplace_metadata(slv) == {
        "name": "Marketplace Title",
        "description": "Marketplace description",
        "imageUrl": "https://cdn.example.com/a.png",
    }


def test_marketplace_metadata_without_images_yields_null_image() -> None:
    """A listing with no images snapshots a null imageUrl (graph image wins)."""
    slv = _make_slv(image_urls=[])

    assert marketplace_metadata(slv) == {
        "name": "Marketplace Title",
        "description": "Marketplace description",
        "imageUrl": None,
    }


@pytest.mark.parametrize(
    ("custom_name", "expected_name"),
    [
        ("  Custom Title  ", "Custom Title"),
        ("  " + "x" * MAX_GRAPH_NAME_LENGTH + "  ", "x" * MAX_GRAPH_NAME_LENGTH),
    ],
    ids=["trimmed", "maximum-length-after-trimming"],
)
def test_marketplace_metadata_uses_custom_name_when_provided(
    custom_name: str, expected_name: str
) -> None:
    slv = _make_slv()

    assert marketplace_metadata(slv, custom_name=custom_name) == {
        "name": expected_name,
        "description": "Marketplace description",
        "imageUrl": "https://cdn.example.com/agent.png",
    }


def test_marketplace_metadata_ignores_blank_custom_name() -> None:
    slv = _make_slv()

    assert marketplace_metadata(slv, custom_name="   ") == {
        "name": "Marketplace Title",
        "description": "Marketplace description",
        "imageUrl": "https://cdn.example.com/agent.png",
    }


@pytest.mark.parametrize(
    "bad_name",
    ["bad\x00name", "x" * (MAX_GRAPH_NAME_LENGTH + 1)],
    ids=["nul-byte", "too-long"],
)
def test_marketplace_metadata_rejects_invalid_custom_name(bad_name: str) -> None:
    slv = _make_slv()

    with pytest.raises(ValueError):
        marketplace_metadata(slv, custom_name=bad_name)


@pytest.mark.asyncio
async def test_add_graph_to_library_persists_custom_name() -> None:
    """Custom name overrides the marketplace snapshot on create."""
    graph_model = MagicMock(id="graph-id", version=2, nodes=[])
    created_agent = MagicMock(name="CreatedLibraryAgent")
    converted_agent = MagicMock(name="ConvertedLibraryAgent")

    with (
        patch(
            "backend.api.features.library._add_to_library.prisma.models.LibraryAgent.prisma"
        ) as mock_prisma,
        patch(
            "backend.api.features.library._add_to_library.library_model.LibraryAgent.from_db",
            return_value=converted_agent,
        ),
        patch(
            "backend.api.features.library._add_to_library._fetch_schedule_info",
            new=AsyncMock(return_value={}),
        ),
        patch(
            "backend.api.features.library._add_to_library.tenancy_for_new_row",
            new=AsyncMock(return_value=("org-lib", "team-lib")),
        ),
    ):
        mock_prisma.return_value.create = AsyncMock(return_value=created_agent)

        result = await add_graph_to_library(
            graph_model,
            "user-id",
            _make_slv(),
            custom_name="  My Custom Title  ",
        )

    assert result is converted_agent
    create_data = mock_prisma.return_value.create.call_args.kwargs["data"]
    assert create_data["name"] == "My Custom Title"
