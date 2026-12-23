"""``get_workspace_manager`` derives the expert scope from the executing
session placed in the context by the executor — never from arguments."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.copilot.context import get_workspace_manager, set_execution_context
from backend.copilot.model import ChatSession
from backend.copilot.tools.models import ErrorResponse
from backend.copilot.tools.workspace_files import (
    ReadWorkspaceFileTool,
    WorkspaceFileMetadataResponse,
)
from backend.data.workspace_scope import WorkspaceAccessDeniedError, WorkspaceScope
from backend.util.workspace_test import _make_workspace_file


@pytest.fixture
def db():
    db = MagicMock()
    db.get_or_create_workspace = AsyncMock(return_value=MagicMock(id="ws-1"))
    db.resolve_expert_workspace_scope = AsyncMock(
        return_value=WorkspaceScope(expert_id="expert-a", session_ids=["older"])
    )
    # The chat's stored row, which the manager reads for its owner and its
    # organization and team.
    chats = MagicMock()
    chats.get_chat_session_metadata = AsyncMock(
        return_value=SimpleNamespace(
            user_id="user-1", organization_id=None, team_id=None
        )
    )
    with (
        patch("backend.copilot.context.workspace_db", return_value=db),
        patch("backend.copilot.context.chat_db", return_value=chats),
    ):
        yield db
    set_execution_context(None, None)


async def test_expert_turn_gets_scoped_manager_including_current_session(db):
    session = ChatSession.new("user-1", dry_run=False, expert_id="expert-a")
    set_execution_context("user-1", session)
    manager = await get_workspace_manager("user-1", session.session_id)
    assert manager.scope is not None
    assert manager.scope.session_ids == ["older", session.session_id]
    db.resolve_expert_workspace_scope.assert_awaited_once_with("user-1", "expert-a")


async def test_scope_follows_the_executing_session_not_the_requested_one(db):
    session = ChatSession.new("user-1", dry_run=False, expert_id="expert-a")
    set_execution_context("user-1", session)
    manager = await get_workspace_manager("user-1", "some-other-session")
    assert manager.scope is not None
    assert manager.scope.expert_id == "expert-a"


@pytest.mark.parametrize(
    "path, refused",
    [("/sessions/expert-b-chat/output.mp4", True), ("/output.mp4", False)],
)
async def test_an_expert_turn_reads_the_owners_files_but_not_another_experts(
    db, path: str, refused: bool
):
    db.resolve_expert_workspace_scope.return_value = WorkspaceScope(
        expert_id="expert-a",
        session_ids=["older"],
        owns_skills_folder=True,
        reads_user_files=True,
    )
    files = MagicMock()
    files.get_workspace_file = AsyncMock(
        return_value=_make_workspace_file(path=path, mime_type="video/mp4")
    )
    session = ChatSession.new("user-1", dry_run=False, expert_id="expert-a")
    set_execution_context("user-1", session)

    with patch("backend.util.workspace.workspace_db", return_value=files):
        result = await ReadWorkspaceFileTool()._execute(
            "user-1", session, file_id="file-1"
        )

    if refused:
        assert isinstance(result, ErrorResponse) and result.error == "access_denied"
    else:
        assert isinstance(result, WorkspaceFileMetadataResponse), result
        assert result.path == path


async def test_personal_autopilot_turn_is_unrestricted(db):
    session = ChatSession.new("user-1", dry_run=False)
    set_execution_context("user-1", session)
    manager = await get_workspace_manager("user-1", session.session_id)
    assert manager.scope is None
    db.resolve_expert_workspace_scope.assert_not_awaited()


@pytest.mark.parametrize(
    "external_caller", [False, True], ids=["a chat", "an MCP call"]
)
async def test_only_an_mcp_call_works_from_the_workspace_root(
    db, external_caller: bool
):
    """An MCP call's session is made for that call alone, so a folder of its
    own would be empty on the next call; it works from the root instead."""
    session = ChatSession.new("user-1", dry_run=False)
    session.external_caller = external_caller
    set_execution_context("user-1", session)

    manager = await get_workspace_manager("user-1", session.session_id)

    assert manager.session_id == (None if external_caller else session.session_id)
    assert manager.scope is None


async def test_an_mcp_call_naming_another_session_keeps_its_folder(db):
    """A tool that names a session other than the call's own, as a sub-session
    or a browser profile does, means that session's folder."""
    session = ChatSession.new("user-1", dry_run=False)
    session.external_caller = True
    set_execution_context("user-1", session)

    manager = await get_workspace_manager("user-1", "another-session")

    assert manager.session_id == "another-session"


async def test_outside_a_turn_fails_closed_to_the_requested_session(db):
    set_execution_context(None, None)
    manager = await get_workspace_manager("user-1", "session-1")
    assert manager.scope is not None
    assert manager.scope.expert_id is None
    assert manager.scope.session_ids == ["session-1"]
    assert not manager.scope.allows_path("/sessions/other/file.txt")
    db.resolve_expert_workspace_scope.assert_not_awaited()


async def test_session_of_another_user_is_refused(db):
    session = ChatSession.new("someone-else", dry_run=False, expert_id="expert-a")
    set_execution_context("someone-else", session)
    with pytest.raises(WorkspaceAccessDeniedError):
        await get_workspace_manager("user-1", session.session_id)
