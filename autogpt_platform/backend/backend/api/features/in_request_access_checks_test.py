"""The API's own actions that check the caller's access to their workspace as
they start (`has_live_resource_access`): a refusal answers as the route always
has and runs nothing, and the check asks about the caller's scope and the
access the action needs."""

import io
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import fastapi
import prisma.models
import pytest
from autogpt_libs.auth.models import RequestContext

from backend.api.features.chat import routes as chat_routes
from backend.api.features.library import db as library_db
from backend.api.features.search import embeddings
from backend.api.features.workspace import folder_routes
from backend.api.features.workspace import routes as workspace_routes

USER, ORG, TEAM = "user-1", "org-1", "team-1"


def _ctx() -> RequestContext:
    return RequestContext(
        user_id=USER,
        org_id=ORG,
        team_id=TEAM,
        is_org_owner=False,
        is_org_admin=False,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


def _access(monkeypatch: pytest.MonkeyPatch, module, allowed: bool) -> AsyncMock:
    """*module*'s check of the caller's access, answering *allowed*."""
    check = AsyncMock(return_value=allowed)
    monkeypatch.setattr(
        module, "credit_db", lambda: MagicMock(has_live_resource_access=check)
    )
    return check


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed", [True, False])
async def test_a_chat_action_runs_only_once_its_check_says_yes(
    monkeypatch: pytest.MonkeyPatch, allowed: bool
):
    check = _access(monkeypatch, chat_routes, allowed)
    exact_scope = AsyncMock()
    monkeypatch.setattr(chat_routes, "require_exact_chat_session_scope", exact_scope)
    session = SimpleNamespace(session_id="chat-1", organization_id=ORG, team_id=TEAM)
    ran = False

    async def act() -> None:
        nonlocal ran
        async with chat_routes._live_chat_session_action(
            session, USER, "execute", participants=True  # type: ignore[arg-type]
        ):
            ran = True

    if allowed:
        await act()
        exact_scope.assert_awaited_once_with(
            "chat-1", USER, ORG, TEAM, participants=True
        )
    else:
        with pytest.raises(fastapi.HTTPException) as refused:
            await act()
        assert refused.value.status_code == 404
        exact_scope.assert_not_awaited()
    assert ran is allowed
    check.assert_awaited_once_with(USER, ORG, TEAM, "execute")


@pytest.mark.asyncio
@pytest.mark.parametrize("allowed", [True, False])
async def test_a_folder_change_runs_only_once_its_check_says_yes(
    monkeypatch: pytest.MonkeyPatch, allowed: bool
):
    check = _access(monkeypatch, folder_routes, allowed)
    action = AsyncMock(return_value="folder")

    if allowed:
        assert await folder_routes._run_scoped(_ctx(), "create", action) == "folder"
        action.assert_awaited_once()
    else:
        with pytest.raises(fastapi.HTTPException) as refused:
            await folder_routes._run_scoped(_ctx(), "create", action)
        assert refused.value.status_code == 404
        action.assert_not_called()
    check.assert_awaited_once_with(USER, ORG, TEAM, "create")


def _a_library_entry(monkeypatch: pytest.MonkeyPatch) -> None:
    """The caller's library entry, there to read and update, so that only the
    check keeps the work from running."""
    table = MagicMock(
        find_first=AsyncMock(return_value=MagicMock()),
        update_many=AsyncMock(return_value=1),
    )
    monkeypatch.setattr(prisma.models.LibraryAgent, "prisma", lambda: table)


def _workspace_routes(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The workspace routes' reads and writes, each recording its call."""
    manager = MagicMock(
        get_file_info=AsyncMock(return_value=SimpleNamespace(path="/notes/old.md"))
    )
    calls = SimpleNamespace(
        manager=manager,
        rename=AsyncMock(),
        count=AsyncMock(return_value=0),
        breakdown=AsyncMock(return_value=(0, 0)),
        limit=AsyncMock(return_value=1),
    )
    workspace = SimpleNamespace(id="ws-1")
    monkeypatch.setattr(
        workspace_routes, "get_workspace", AsyncMock(return_value=workspace)
    )
    monkeypatch.setattr(
        workspace_routes, "get_or_create_workspace", AsyncMock(return_value=workspace)
    )
    monkeypatch.setattr(workspace_routes, "_manager", lambda *_a, **_k: manager)
    monkeypatch.setattr(workspace_routes, "rename_workspace_file", calls.rename)
    monkeypatch.setattr(workspace_routes, "count_workspace_files", calls.count)
    monkeypatch.setattr(workspace_routes, "_scope_size_breakdown", calls.breakdown)
    monkeypatch.setattr(
        workspace_routes, "get_workspace_storage_limit_bytes", calls.limit
    )
    return calls


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ["download", "preview"])
async def test_a_refused_file_read_is_a_404_and_reads_nothing(
    monkeypatch: pytest.MonkeyPatch, route: str
):
    check = _access(monkeypatch, workspace_routes, False)
    calls = _workspace_routes(monkeypatch)

    with pytest.raises(fastapi.HTTPException) as refused:
        if route == "download":
            await workspace_routes.download_file(_ctx(), "file-1")
        else:
            await workspace_routes.preview_file(_ctx(), "file-1", 400, 4096)

    assert refused.value.status_code == 404
    calls.manager.get_file_info.assert_not_called()
    check.assert_awaited_once_with(USER, ORG, TEAM, "view")


@pytest.mark.asyncio
async def test_a_refused_rename_is_a_404_and_renames_nothing(
    monkeypatch: pytest.MonkeyPatch,
):
    check = _access(monkeypatch, workspace_routes, False)
    calls = _workspace_routes(monkeypatch)

    with pytest.raises(fastapi.HTTPException) as refused:
        await workspace_routes.rename_workspace_file_route(
            _ctx(), "file-1", workspace_routes.RenameFileRequest(name="notes.md")
        )

    assert refused.value.status_code == 404
    calls.rename.assert_not_called()
    check.assert_awaited_once_with(USER, ORG, TEAM, "create")


@pytest.mark.asyncio
async def test_a_refused_storage_usage_is_a_404_and_reads_nothing(
    monkeypatch: pytest.MonkeyPatch,
):
    check = _access(monkeypatch, workspace_routes, False)
    calls = _workspace_routes(monkeypatch)

    with pytest.raises(fastapi.HTTPException) as refused:
        await workspace_routes.get_storage_usage(_ctx())

    assert refused.value.status_code == 404
    calls.breakdown.assert_not_called()
    calls.count.assert_not_called()
    calls.limit.assert_not_called()
    check.assert_awaited_once_with(USER, ORG, TEAM, "view")


@pytest.mark.asyncio
async def test_a_refused_thumbnail_is_neither_generated_nor_attached(
    monkeypatch: pytest.MonkeyPatch,
):
    check = _access(monkeypatch, library_db, False)
    _a_library_entry(monkeypatch)
    generate = AsyncMock(return_value=io.BytesIO(b"\xff\xd8\xffimage"))
    monkeypatch.setattr(library_db.store_image_gen, "generate_agent_image", generate)
    monkeypatch.setattr(
        library_db.store_media, "check_media_exists", AsyncMock(return_value=None)
    )
    monkeypatch.setattr(library_db.store_media, "upload_media", AsyncMock())
    graph = SimpleNamespace(id="graph-1", version=1)

    attached = await library_db.add_generated_agent_image(
        graph, USER, "entry-1", ORG, TEAM  # type: ignore[arg-type]
    )

    assert attached is None
    generate.assert_not_called()
    check.assert_awaited_once_with(USER, ORG, TEAM, "create")


@pytest.mark.asyncio
async def test_a_refused_embedding_is_neither_generated_nor_stored(
    monkeypatch: pytest.MonkeyPatch,
):
    check = _access(monkeypatch, embeddings, False)
    _a_library_entry(monkeypatch)
    monkeypatch.setattr(
        embeddings, "get_content_embedding", AsyncMock(return_value=None)
    )
    generate = AsyncMock(return_value=[0.0])
    monkeypatch.setattr(embeddings, "generate_embedding", generate)

    stored = await embeddings.ensure_live_library_content_embedding(
        content_id="entry-1",
        user_id=USER,
        organization_id=ORG,
        team_id=TEAM,
        source_graph_id="graph-1",
        source_graph_version=1,
        searchable_text="text",
    )

    assert stored is False
    generate.assert_not_called()
    check.assert_awaited_once_with(USER, ORG, TEAM, "create")
