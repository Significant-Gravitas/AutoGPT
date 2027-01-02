"""
Unit tests for migrate_webhook_presets_to_new_version.
Mocks prisma to avoid needing a running database.
"""

import logging
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from autogpt_libs.auth.models import RequestContext

from backend.api.features.library import model as library_model
from backend.api.features.library.db import migrate_webhook_presets_to_new_version


def _make_test_ctx(user_id: str = "user-1") -> RequestContext:
    """Minimal RequestContext for v1 route tests that now require ctx."""
    return RequestContext(
        user_id=user_id,
        org_id="test-org",
        team_id=None,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=True,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


# Patch prisma.models.AgentPreset.prisma per the project-wide convention used
# in backend/api/features/library/db_test.py and the rest of the suite.
_PRISMA_PATCH_TARGET = "prisma.models.AgentPreset.prisma"


def _patch_library_write_barriers(mocker, library_db) -> None:
    @asynccontextmanager
    async def allow_live_scope(*_args, **_kwargs):
        yield True

    @asynccontextmanager
    async def allow_graph_attachment(*_args, **_kwargs):
        yield

    mocker.patch.object(library_db, "live_resource_access_barrier", allow_live_scope)
    mocker.patch.object(
        library_db, "agent_graph_attachment_barrier", allow_graph_attachment
    )
    # No database here to read what the stored steps have.
    mocker.patch.object(
        library_db, "own_connections_left_out", AsyncMock(return_value=[])
    )


@pytest.fixture(autouse=True)
def caller_owns_every_graph_id(mocker):
    mocker.patch(
        "backend.data.graph.is_others_graph", new=AsyncMock(return_value=False)
    )


@pytest.fixture
def mock_prisma():
    with patch(_PRISMA_PATCH_TARGET) as mock:
        mock_client = AsyncMock()
        mock.return_value = mock_client
        yield mock_client


@pytest.fixture(autouse=True)
def mock_input_output_prisma():
    """migrate_webhook_presets_to_new_version re-keys the trigger mask via
    AgentNodeExecutionInputOutput.update_many; mock it so these DB-less tests
    don't hit a real (unconnected) client. Re-key assertions live in
    db_test.py::test_migrate_webhook_presets_rekeys_input_mask."""
    with patch("prisma.models.AgentNodeExecutionInputOutput.prisma") as mock:
        io_client = AsyncMock()
        io_client.update_many = AsyncMock(return_value=0)
        mock.return_value = io_client
        yield io_client


def _make_graph(
    *,
    block_id: str = "trigger-block-a",
    has_trigger: bool = True,
    has_config: bool = True,
    graph_id: str = "graph-abc",
    version: int = 5,
):
    """Stand-in for a GraphModel whose trigger node has a block_id + config."""
    graph = MagicMock()
    graph.id = graph_id
    graph.version = version
    graph.organization_id = "test-org"
    graph.team_id = None
    if not has_trigger:
        graph.webhook_input_node = None
    elif not has_config:
        # Trigger node present but without a webhook_config (defensive branch).
        graph.webhook_input_node.block.webhook_config = None
    else:
        node = MagicMock()
        node.block_id = block_id
        node.block.webhook_config = MagicMock()  # truthy
        graph.webhook_input_node = node
    return graph


def _make_preset(preset_id: str, *, version: int = 1, name: str | None = None):
    """Stand-in for a prisma AgentPreset row."""
    preset = MagicMock()
    preset.id = preset_id
    preset.agentGraphVersion = version
    # `.name` must be a real string: the migration builds a SkippedWebhookPreset
    # from it, and a bare MagicMock would fail pydantic validation.
    preset.name = name if name is not None else f"Preset {preset_id}"
    return preset


def _patch_old_graphs(mocker, block_id_by_version: dict[int, str | None]):
    """Patch graph_db.get_graph to return old versions with given trigger blocks.

    A ``None`` value simulates a version that is missing or has no trigger node.
    """

    async def fake_get_graph(
        graph_id,
        version,
        user_id,
        organization_id,
        team_id,
    ):
        assert organization_id == "test-org"
        assert team_id is None
        block_id = block_id_by_version.get(version)
        if block_id is None:
            return None
        return _make_graph(block_id=block_id, version=version)

    return mocker.patch(
        "backend.api.features.library.db.graph_db.get_graph",
        side_effect=fake_get_graph,
    )


@pytest.mark.asyncio
async def test_migrate_updates_compatible_presets(mock_prisma, mocker):
    """Presets whose pinned version uses the same trigger block are migrated."""
    graph = _make_graph(block_id="trigger-a", version=5)
    mock_prisma.find_many = AsyncMock(
        return_value=[_make_preset("p1", version=1), _make_preset("p2", version=1)]
    )
    mock_prisma.update_many = AsyncMock(return_value=2)
    _patch_old_graphs(mocker, {1: "trigger-a"})

    result = await migrate_webhook_presets_to_new_version(
        user_id="user-123", new_graph=graph
    )

    assert result.migrated_count == 2
    mock_prisma.find_many.assert_called_once_with(
        where={
            "userId": "user-123",
            "agentGraphId": "graph-abc",
            "agentGraphVersion": {"lt": 5},
            "webhookId": {"not": None},
            "isDeleted": False,
            "organizationId": "test-org",
            "teamId": None,
        },
    )
    mock_prisma.update_many.assert_called_once_with(
        where={
            "id": {"in": ["p1", "p2"]},
            "userId": "user-123",
            "agentGraphVersion": 1,
            "isDeleted": False,
            "organizationId": "test-org",
            "teamId": None,
        },
        data={"agentGraphVersion": 5},
    )


@pytest.mark.asyncio
async def test_migrate_skips_different_trigger_provider(mock_prisma, mocker):
    """v1 used a Telegram trigger, v2 uses a GitHub trigger -> do not migrate."""
    graph = _make_graph(block_id="github-on-pr", version=5)
    mock_prisma.find_many = AsyncMock(return_value=[_make_preset("p1", version=1)])
    mock_prisma.update_many = AsyncMock(return_value=0)
    _patch_old_graphs(mocker, {1: "telegram-on-message"})

    result = await migrate_webhook_presets_to_new_version(
        user_id="user-123", new_graph=graph
    )

    assert result.migrated_count == 0
    mock_prisma.update_many.assert_not_called()


@pytest.mark.asyncio
async def test_migrate_skips_different_trigger_same_provider(mock_prisma, mocker):
    """Same provider, different trigger block (on-PR vs on-issue) -> do not migrate."""
    graph = _make_graph(block_id="github-on-issue", version=5)
    mock_prisma.find_many = AsyncMock(return_value=[_make_preset("p1", version=1)])
    mock_prisma.update_many = AsyncMock(return_value=0)
    _patch_old_graphs(mocker, {1: "github-on-pr"})

    result = await migrate_webhook_presets_to_new_version(
        user_id="user-123", new_graph=graph
    )

    assert result.migrated_count == 0
    mock_prisma.update_many.assert_not_called()


@pytest.mark.asyncio
async def test_migrate_only_updates_compatible_in_mixed_set(mock_prisma, mocker):
    """Compatible presets migrate; incompatible ones are left pinned."""
    graph = _make_graph(block_id="trigger-a", version=7)
    mock_prisma.find_many = AsyncMock(
        return_value=[
            _make_preset("ok1", version=1),
            _make_preset("bad", version=2),
            _make_preset("ok2", version=1),
        ]
    )
    mock_prisma.update_many = AsyncMock(return_value=2)
    _patch_old_graphs(mocker, {1: "trigger-a", 2: "trigger-b"})

    result = await migrate_webhook_presets_to_new_version(
        user_id="user-123", new_graph=graph
    )

    assert result.migrated_count == 2
    assert [p.id for p in result.skipped_presets] == ["bad"]
    assert result.skipped_presets[0].pinned_version == 2
    assert result.skipped_presets[0].name == "Preset bad"
    mock_prisma.update_many.assert_called_once_with(
        where={
            "id": {"in": ["ok1", "ok2"]},
            "userId": "user-123",
            "agentGraphVersion": 1,
            "isDeleted": False,
            "organizationId": "test-org",
            "teamId": None,
        },
        data={"agentGraphVersion": 7},
    )


@pytest.mark.asyncio
async def test_migrate_returns_zero_when_no_trigger_node(mock_prisma):
    """No webhook trigger on the new version -> no DB access, returns 0."""
    graph = _make_graph(has_trigger=False)
    mock_prisma.find_many = AsyncMock()
    mock_prisma.update_many = AsyncMock()

    result = await migrate_webhook_presets_to_new_version(
        user_id="user-123", new_graph=graph
    )

    assert result.migrated_count == 0
    mock_prisma.find_many.assert_not_called()
    mock_prisma.update_many.assert_not_called()


@pytest.mark.asyncio
async def test_migrate_returns_zero_when_trigger_has_no_webhook_config(mock_prisma):
    """Trigger node present but without a webhook_config -> no DB access."""
    graph = _make_graph(has_config=False)
    mock_prisma.find_many = AsyncMock()
    mock_prisma.update_many = AsyncMock()

    result = await migrate_webhook_presets_to_new_version(
        user_id="user-123", new_graph=graph
    )

    assert result.migrated_count == 0
    mock_prisma.find_many.assert_not_called()
    mock_prisma.update_many.assert_not_called()


@pytest.mark.asyncio
async def test_migrate_skips_preset_when_old_version_unavailable(
    mock_prisma, mocker, caplog
):
    """If the pinned version can't be loaded, treat as incompatible (no downgrade)."""
    graph = _make_graph(block_id="trigger-a", version=5)
    mock_prisma.find_many = AsyncMock(return_value=[_make_preset("orphan", version=1)])
    mock_prisma.update_many = AsyncMock(return_value=0)
    _patch_old_graphs(mocker, {1: None})  # get_graph returns None

    with caplog.at_level(logging.WARNING, logger="backend.api.features.library.db"):
        result = await migrate_webhook_presets_to_new_version(
            user_id="user-123", new_graph=graph
        )

    assert result.migrated_count == 0
    assert [p.id for p in result.skipped_presets] == ["orphan"]
    mock_prisma.update_many.assert_not_called()
    assert any(
        "Not migrating preset #orphan" in record.message for record in caplog.records
    )


@pytest.mark.asyncio
async def test_migrate_returns_zero_when_no_candidates(mock_prisma, mocker):
    graph = _make_graph(version=3)
    mock_prisma.find_many = AsyncMock(return_value=[])
    mock_prisma.update_many = AsyncMock()
    get_graph_mock = _patch_old_graphs(mocker, {})

    result = await migrate_webhook_presets_to_new_version(
        user_id="user-123", new_graph=graph
    )

    assert result.migrated_count == 0
    mock_prisma.update_many.assert_not_called()
    get_graph_mock.assert_not_called()


@pytest.mark.asyncio
async def test_migrate_logs_when_presets_are_migrated(mock_prisma, mocker, caplog):
    """Exercise the ``count > 0`` log branch."""
    graph = _make_graph(block_id="trigger-a", version=4)
    mock_prisma.find_many = AsyncMock(
        return_value=[_make_preset("p1", version=1), _make_preset("p2", version=1)]
    )
    mock_prisma.update_many = AsyncMock(return_value=2)
    _patch_old_graphs(mocker, {1: "trigger-a"})

    with caplog.at_level(logging.INFO, logger="backend.api.features.library.db"):
        result = await migrate_webhook_presets_to_new_version(
            user_id="user-789", new_graph=graph
        )

    assert result.migrated_count == 2
    assert any(
        "Migrated 2 webhook preset(s)" in record.message for record in caplog.records
    )


@pytest.mark.asyncio
async def test_migrate_warns_on_incompatible_preset(mock_prisma, mocker, caplog):
    """Incompatible presets emit a warning explaining why they were skipped."""
    graph = _make_graph(block_id="github-on-pr", version=5)
    mock_prisma.find_many = AsyncMock(return_value=[_make_preset("bad", version=1)])
    mock_prisma.update_many = AsyncMock(return_value=0)
    _patch_old_graphs(mocker, {1: "telegram-on-message"})

    with caplog.at_level(logging.WARNING, logger="backend.api.features.library.db"):
        result = await migrate_webhook_presets_to_new_version(
            user_id="user-789", new_graph=graph
        )

    assert result.migrated_count == 0
    assert [p.id for p in result.skipped_presets] == ["bad"]
    assert result.skipped_presets[0].pinned_version == 1
    assert any(
        "Not migrating preset #bad" in record.message for record in caplog.records
    )


# ---------------------------------------------------------------------------
# Call-site tests: verify the migration helper is invoked from every publish
# pathway when the new graph version carries a webhook input node, and is
# skipped when it does not.
# ---------------------------------------------------------------------------


def _make_graph_mock(*, has_webhook: bool, version: int = 2, is_active: bool = True):
    """Return a stand-in for a GraphModel that satisfies the call-site code."""
    graph = MagicMock()
    graph.id = "graph-xyz"
    graph.version = version
    graph.is_active = is_active
    graph.webhook_input_node = object() if has_webhook else None
    # reassign_ids / validate_graph are sync methods on the real model; keep
    # the MagicMock default (returns MagicMock) so they don't trigger async
    # warnings.
    return graph


@pytest.mark.asyncio
async def test_update_graph_in_library_migrates_when_webhook_node_present(
    mocker,
):
    """``update_graph_in_library`` should call the migration helper."""
    from backend.api.features.library import db as library_db

    _patch_library_write_barriers(mocker, library_db)
    new_graph = _make_graph_mock(has_webhook=True)
    incoming = AsyncMock()
    incoming.id = new_graph.id

    mocker.patch.object(library_db.graph_db, "get_graph_all_versions", return_value=[])
    # A new graph id: nothing to read its organization from, so the save
    # names none, as the caller did.
    mocker.patch.object(
        library_db, "_tenancy_of_graph", AsyncMock(return_value=(None, None))
    )
    mocker.patch.object(library_db.graph_db, "make_graph_model", return_value=new_graph)
    mocker.patch.object(library_db.graph_db, "create_graph", return_value=new_graph)
    mocker.patch.object(
        library_db, "get_library_agent_by_graph_id", return_value=AsyncMock()
    )
    mocker.patch.object(
        library_db,
        "update_agent_version_in_library",
        return_value=AsyncMock(),
    )
    mocker.patch.object(
        library_db,
        "_move_entry_to_version_tenancy",
        side_effect=lambda entry, version: entry,
    )
    mocker.patch.object(
        library_db, "before_graph_activate", side_effect=lambda g, **_: g
    )
    mocker.patch.object(library_db, "on_graph_deactivate", return_value=None)
    mocker.patch.object(library_db.graph_db, "set_graph_active_version")
    migrate_mock = mocker.patch.object(
        library_db,
        "migrate_webhook_presets_to_new_version",
        return_value=library_model.WebhookPresetMigrationResult(migrated_count=1),
    )

    await library_db.update_graph_in_library(graph=incoming, user_id="user-1")

    migrate_mock.assert_awaited_once_with(
        user_id="user-1",
        new_graph=new_graph,
        organization_ids=None,
    )


@pytest.mark.asyncio
async def test_update_graph_in_library_skips_when_no_webhook_node(mocker):
    """No migration call when the new graph has no webhook input node."""
    from backend.api.features.library import db as library_db

    _patch_library_write_barriers(mocker, library_db)
    new_graph = _make_graph_mock(has_webhook=False)
    incoming = AsyncMock()
    incoming.id = new_graph.id

    mocker.patch.object(library_db.graph_db, "get_graph_all_versions", return_value=[])
    # A new graph id: nothing to read its organization from, so the save
    # names none, as the caller did.
    mocker.patch.object(
        library_db, "_tenancy_of_graph", AsyncMock(return_value=(None, None))
    )
    mocker.patch.object(library_db.graph_db, "make_graph_model", return_value=new_graph)
    mocker.patch.object(library_db.graph_db, "create_graph", return_value=new_graph)
    mocker.patch.object(
        library_db, "get_library_agent_by_graph_id", return_value=AsyncMock()
    )
    mocker.patch.object(
        library_db,
        "update_agent_version_in_library",
        return_value=AsyncMock(),
    )
    mocker.patch.object(
        library_db,
        "_move_entry_to_version_tenancy",
        side_effect=lambda entry, version: entry,
    )
    mocker.patch.object(
        library_db, "before_graph_activate", side_effect=lambda g, **_: g
    )
    mocker.patch.object(library_db, "on_graph_deactivate", return_value=None)
    mocker.patch.object(library_db.graph_db, "set_graph_active_version")
    migrate_mock = mocker.patch.object(
        library_db,
        "migrate_webhook_presets_to_new_version",
        return_value=library_model.WebhookPresetMigrationResult(),
    )

    await library_db.update_graph_in_library(graph=incoming, user_id="user-1")

    migrate_mock.assert_not_awaited()


@pytest.mark.asyncio
async def test_v1_update_graph_migrates_when_webhook_node_present(mocker):
    """The PUT /graphs/{id} route triggers migration on the new active version."""
    from backend.api.features.graphs import routes as graph_routes

    new_graph = _make_graph_mock(has_webhook=True, version=3)
    incoming = AsyncMock()
    incoming.id = new_graph.id

    existing_version = MagicMock()
    existing_version.version = new_graph.version - 1
    existing_version.is_active = True
    mocker.patch.object(
        graph_routes.graph_db,
        "get_graph_all_versions",
        return_value=[existing_version],
    )
    mocker.patch.object(
        graph_routes.graph_db, "make_graph_model", return_value=new_graph
    )
    mocker.patch.object(graph_routes.graph_db, "create_graph", return_value=new_graph)
    mocker.patch.object(graph_routes.graph_db, "set_graph_active_version")
    # get_graph feeds UpdateGraphResponse.graph (a real GraphModel field), so
    # return an actual GraphModel instance rather than a MagicMock.
    mocker.patch.object(
        graph_routes.graph_db,
        "get_graph",
        return_value=graph_routes.graph_db.GraphModel.model_construct(
            id=new_graph.id, version=new_graph.version
        ),
    )
    mocker.patch.object(
        graph_routes.library_db,
        "update_agent_version_in_library",
        return_value=AsyncMock(),
    )
    skipped = library_model.SkippedWebhookPreset(
        id="preset-1", name="My Trigger", pinned_version=2
    )
    migrate_mock = mocker.patch.object(
        graph_routes.library_db,
        "migrate_webhook_presets_to_new_version",
        return_value=library_model.WebhookPresetMigrationResult(
            migrated_count=1, skipped_presets=[skipped]
        ),
    )
    mocker.patch.object(
        graph_routes, "before_graph_activate", side_effect=lambda g, **_: g
    )
    mocker.patch.object(graph_routes, "on_graph_deactivate", return_value=None)
    # The role check reads the database; graphs/routes_test.py covers it.
    mocker.patch.object(
        graph_routes, "require_role_where_resource_lives", return_value=None
    )

    response = await graph_routes.update_graph(
        graph_id=new_graph.id,
        graph=incoming,
        user_id="user-1",
        ctx=_make_test_ctx(),
        target_team_id=None,
    )

    migrate_mock.assert_awaited_once_with(
        user_id="user-1",
        new_graph=new_graph,
    )
    assert response.skipped_webhook_presets == [skipped]


@pytest.mark.asyncio
async def test_v1_update_graph_skips_when_no_webhook_node(mocker):
    """No migration call from PUT /graphs/{id} when graph has no webhook node."""
    from backend.api.features.graphs import routes as graph_routes

    new_graph = _make_graph_mock(has_webhook=False, version=3)
    incoming = AsyncMock()
    incoming.id = new_graph.id

    existing_version = MagicMock()
    existing_version.version = new_graph.version - 1
    existing_version.is_active = True
    mocker.patch.object(
        graph_routes.graph_db,
        "get_graph_all_versions",
        return_value=[existing_version],
    )
    mocker.patch.object(
        graph_routes.graph_db, "make_graph_model", return_value=new_graph
    )
    mocker.patch.object(graph_routes.graph_db, "create_graph", return_value=new_graph)
    mocker.patch.object(graph_routes.graph_db, "set_graph_active_version")
    # get_graph feeds UpdateGraphResponse.graph (a real GraphModel field), so
    # return an actual GraphModel instance rather than a MagicMock.
    mocker.patch.object(
        graph_routes.graph_db,
        "get_graph",
        return_value=graph_routes.graph_db.GraphModel.model_construct(
            id=new_graph.id, version=new_graph.version
        ),
    )
    mocker.patch.object(
        graph_routes.library_db,
        "update_agent_version_in_library",
        return_value=AsyncMock(),
    )
    migrate_mock = mocker.patch.object(
        graph_routes.library_db,
        "migrate_webhook_presets_to_new_version",
        return_value=library_model.WebhookPresetMigrationResult(),
    )
    mocker.patch.object(
        graph_routes, "before_graph_activate", side_effect=lambda g, **_: g
    )
    mocker.patch.object(graph_routes, "on_graph_deactivate", return_value=None)
    # The role check reads the database; graphs/routes_test.py covers it.
    mocker.patch.object(
        graph_routes, "require_role_where_resource_lives", return_value=None
    )

    response = await graph_routes.update_graph(
        graph_id=new_graph.id,
        graph=incoming,
        user_id="user-1",
        ctx=_make_test_ctx(),
        target_team_id=None,
    )

    migrate_mock.assert_not_awaited()
    assert response.skipped_webhook_presets == []


@pytest.mark.asyncio
async def test_v1_set_graph_active_version_migrates_when_webhook_node_present(
    mocker,
):
    """PUT /graphs/{id}/versions/active triggers migration on the activated version."""
    from backend.api.features.graphs import routes as graph_routes

    target_graph = _make_graph_mock(has_webhook=True, version=4)

    mocker.patch.object(
        graph_routes.graph_db,
        "get_graph",
        side_effect=[target_graph, target_graph],
    )
    mocker.patch.object(graph_routes.graph_db, "set_graph_active_version")
    mocker.patch.object(
        graph_routes.library_db,
        "update_agent_version_in_library",
        return_value=AsyncMock(),
    )
    skipped = library_model.SkippedWebhookPreset(
        id="preset-9", name="Old Telegram Trigger", pinned_version=3
    )
    migrate_mock = mocker.patch.object(
        graph_routes.library_db,
        "migrate_webhook_presets_to_new_version",
        return_value=library_model.WebhookPresetMigrationResult(
            migrated_count=2, skipped_presets=[skipped]
        ),
    )
    mocker.patch.object(
        graph_routes, "before_graph_activate", side_effect=lambda g, **_: g
    )
    mocker.patch.object(graph_routes, "on_graph_deactivate", return_value=None)
    # The role check reads the database; graphs/routes_test.py covers it.
    mocker.patch.object(
        graph_routes, "require_role_where_resource_lives", return_value=None
    )

    body = graph_routes.SetGraphActiveVersion(active_graph_version=target_graph.version)

    response = await graph_routes.set_graph_active_version(
        graph_id=target_graph.id,
        request_body=body,
        user_id="user-1",
        ctx=_make_test_ctx(),
        target_team_id=None,
    )

    migrate_mock.assert_awaited_once_with(
        user_id="user-1",
        new_graph=target_graph,
    )
    assert response.skipped_webhook_presets == [skipped]


@pytest.mark.asyncio
async def test_v1_set_graph_active_version_skips_when_no_webhook_node(mocker):
    """PUT /graphs/{id}/versions/active skips migration when no webhook node."""
    from backend.api.features.graphs import routes as graph_routes

    target_graph = _make_graph_mock(has_webhook=False, version=4)

    mocker.patch.object(
        graph_routes.graph_db,
        "get_graph",
        side_effect=[target_graph, target_graph],
    )
    mocker.patch.object(graph_routes.graph_db, "set_graph_active_version")
    mocker.patch.object(
        graph_routes.library_db,
        "update_agent_version_in_library",
        return_value=AsyncMock(),
    )
    migrate_mock = mocker.patch.object(
        graph_routes.library_db,
        "migrate_webhook_presets_to_new_version",
        return_value=library_model.WebhookPresetMigrationResult(),
    )
    mocker.patch.object(
        graph_routes, "before_graph_activate", side_effect=lambda g, **_: g
    )
    mocker.patch.object(graph_routes, "on_graph_deactivate", return_value=None)
    # The role check reads the database; graphs/routes_test.py covers it.
    mocker.patch.object(
        graph_routes, "require_role_where_resource_lives", return_value=None
    )

    body = graph_routes.SetGraphActiveVersion(active_graph_version=target_graph.version)

    response = await graph_routes.set_graph_active_version(
        graph_id=target_graph.id,
        request_body=body,
        user_id="user-1",
        ctx=_make_test_ctx(),
        target_team_id=None,
    )

    migrate_mock.assert_not_awaited()
    assert response.skipped_webhook_presets == []
