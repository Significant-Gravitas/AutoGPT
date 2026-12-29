"""Tests for folder management copilot tools."""

import uuid
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.api.features.library import db as library_db
from backend.api.features.library import model as library_model
from backend.api.features.library.exceptions import (
    FolderAlreadyExistsError,
    FolderValidationError,
)
from backend.copilot.tools.manage_folders import (
    CreateFolderTool,
    DeleteFolderTool,
    ListFoldersTool,
    MoveAgentsToFolderTool,
    MoveFolderTool,
    UpdateFolderTool,
)
from backend.copilot.tools.models import (
    AgentsMovedToFolderResponse,
    ErrorResponse,
    FolderCreatedResponse,
    FolderDeletedResponse,
    FolderListResponse,
    FolderMovedResponse,
    FolderUpdatedResponse,
)
from backend.util.exceptions import NotFoundError
from backend.util.text_limits import MAX_NAME_LENGTH

from ._test_data import make_session

_TEST_USER_ID = "test-user-folders"
_NOW = datetime.now(UTC)


def _make_folder(
    id: str = "folder-1",
    name: str = "My Folder",
    parent_id: str | None = None,
    icon: str | None = None,
    color: str | None = None,
    agent_count: int = 0,
    subfolder_count: int = 0,
) -> library_model.LibraryFolder:
    return library_model.LibraryFolder(
        id=id,
        user_id=_TEST_USER_ID,
        name=name,
        icon=icon,
        color=color,
        parent_id=parent_id,
        created_at=_NOW,
        updated_at=_NOW,
        agent_count=agent_count,
        subfolder_count=subfolder_count,
    )


def _make_tree(
    id: str = "folder-1",
    name: str = "Root",
    children: list[library_model.LibraryFolderTree] | None = None,
    parent_id: str | None = None,
) -> library_model.LibraryFolderTree:
    return library_model.LibraryFolderTree(
        id=id,
        user_id=_TEST_USER_ID,
        name=name,
        parent_id=parent_id,
        created_at=_NOW,
        updated_at=_NOW,
        children=children or [],
    )


def _make_library_agent(id: str = "agent-1", name: str = "Test Agent"):
    agent = MagicMock()
    agent.id = id
    agent.name = name
    return agent


@pytest.fixture
def session():
    return make_session(_TEST_USER_ID)


# ── CreateFolderTool ──


@pytest.fixture
def create_tool():
    return CreateFolderTool()


@pytest.mark.asyncio
async def test_create_folder_missing_name(create_tool, session):
    result = await create_tool._execute(user_id=_TEST_USER_ID, session=session, name="")
    assert isinstance(result, ErrorResponse)
    assert result.error == "missing_name"


@pytest.mark.asyncio
async def test_create_folder_none_name(create_tool, session):
    result = await create_tool._execute(
        user_id=_TEST_USER_ID, session=session, name=None
    )
    assert isinstance(result, ErrorResponse)
    assert result.error == "missing_name"


@pytest.mark.asyncio
async def test_create_folder_success(create_tool, session):
    folder = _make_folder(name="New Folder")
    with patch("backend.copilot.tools.manage_folders.library_db") as mock_lib:
        mock_lib.return_value.create_folder = AsyncMock(return_value=folder)
        result = await create_tool._execute(
            user_id=_TEST_USER_ID, session=session, name="New Folder"
        )

    assert isinstance(result, FolderCreatedResponse)
    assert result.folder.name == "New Folder"
    assert "New Folder" in result.message


@pytest.mark.asyncio
async def test_each_folder_create_is_keyed_by_an_id_of_its_own(create_tool, session):
    """Each create is sent with the new folder's id, minted for it: a resend
    after a lost answer finds the folder that create made."""
    with patch("backend.copilot.tools.manage_folders.library_db") as mock_lib:
        mock_lib.return_value.create_folder = AsyncMock(
            return_value=_make_folder(name="New Folder")
        )
        for _ in range(2):
            await create_tool._execute(
                user_id=_TEST_USER_ID, session=session, name="New Folder"
            )

    keys = [
        call.kwargs["folder_id"]
        for call in mock_lib.return_value.create_folder.await_args_list
    ]
    assert len(set(keys)) == 2
    assert all(uuid.UUID(key).version == 4 for key in keys)


@pytest.mark.asyncio
async def test_create_folder_db_error(create_tool, session):
    with patch("backend.copilot.tools.manage_folders.library_db") as mock_lib:
        mock_lib.return_value.create_folder = AsyncMock(
            side_effect=Exception("db down")
        )
        result = await create_tool._execute(
            user_id=_TEST_USER_ID, session=session, name="Folder"
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "create_folder_failed"


# ── ListFoldersTool ──


@pytest.fixture
def list_tool():
    return ListFoldersTool()


@pytest.mark.asyncio
async def test_list_folders_by_parent(list_tool, session):
    folders = [_make_folder(id="f1", name="A"), _make_folder(id="f2", name="B")]
    with patch("backend.copilot.tools.manage_folders.library_db") as mock_lib:
        mock_lib.return_value.get_folder = AsyncMock(
            return_value=_make_folder(id="parent-1")
        )
        mock_lib.return_value.list_folders = AsyncMock(return_value=folders)
        result = await list_tool._execute(
            user_id=_TEST_USER_ID, session=session, parent_id="parent-1"
        )

    assert isinstance(result, FolderListResponse)
    assert result.count == 2
    assert len(result.folders) == 2


@pytest.mark.parametrize("parent_id", ["parent-9", ""], ids=["unknown", "empty"])
@pytest.mark.asyncio
async def test_listing_a_folder_that_isnt_there_is_an_error(
    list_tool, session, parent_id
):
    """Listed, it would read as an empty folder; an unknown id is an error,
    and so is an empty one: only leaving it out lists the whole tree."""
    with patch("backend.copilot.tools.manage_folders.library_db") as mock_lib:
        mock_lib.return_value.get_folder = AsyncMock(
            side_effect=NotFoundError(f"Folder #{parent_id} not found")
        )
        mock_lib.return_value.list_folders = AsyncMock(return_value=[])
        mock_lib.return_value.get_folder_tree = AsyncMock(return_value=[])
        result = await list_tool._execute(
            user_id=_TEST_USER_ID, session=session, parent_id=parent_id
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "folder_not_found"
    assert result.message == f"Folder #{parent_id} not found"
    mock_lib.return_value.list_folders.assert_not_awaited()
    mock_lib.return_value.get_folder_tree.assert_not_awaited()


@pytest.mark.asyncio
async def test_list_folders_tree(list_tool, session):
    """The tree comes with every folder flat too, where the chat's folder card
    and a client reading `folders` look."""
    tree = [
        _make_tree(
            id="r1",
            name="Root",
            children=[_make_tree(id="c1", name="Child", parent_id="r1")],
        )
    ]
    with patch("backend.copilot.tools.manage_folders.library_db") as mock_lib:
        mock_lib.return_value.get_folder_tree = AsyncMock(return_value=tree)
        result = await list_tool._execute(user_id=_TEST_USER_ID, session=session)

    assert isinstance(result, FolderListResponse)
    assert result.count == 2  # root + child
    assert result.tree is not None
    assert len(result.tree) == 1
    assert [(f.id, f.name, f.parent_id) for f in result.folders] == [
        ("r1", "Root", None),
        ("c1", "Child", "r1"),
    ]


@pytest.mark.asyncio
async def test_list_folders_tree_with_agents_includes_root(list_tool, session):
    tree = [_make_tree(id="r1", name="Root")]
    raw_map = {"r1": [{"id": "a1", "name": "Foldered", "description": "In folder"}]}
    root_raw = [{"id": "a2", "name": "Loose Agent", "description": "At root"}]
    with patch("backend.copilot.tools.manage_folders.library_db") as mock_lib:
        mock_lib.return_value.get_folder_tree = AsyncMock(return_value=tree)
        mock_lib.return_value.get_folder_agents_map = AsyncMock(return_value=raw_map)
        mock_lib.return_value.get_root_agent_summaries = AsyncMock(
            return_value=root_raw
        )
        result = await list_tool._execute(
            user_id=_TEST_USER_ID, session=session, include_agents=True
        )

    assert isinstance(result, FolderListResponse)
    assert result.root_agents is not None
    assert len(result.root_agents) == 1
    assert result.root_agents[0].name == "Loose Agent"
    assert result.tree is not None
    assert result.tree[0].agents is not None
    assert result.tree[0].agents[0].name == "Foldered"
    # Root agents are listed in the chat's own organization and team, as are
    # an External API call's in its key's.
    mock_lib.return_value.get_root_agent_summaries.assert_awaited_once_with(
        _TEST_USER_ID, session.organization_id, session.team_id
    )


@pytest.mark.asyncio
async def test_list_folders_tree_without_agents_no_root(list_tool, session):
    tree = [_make_tree(id="r1", name="Root")]
    with patch("backend.copilot.tools.manage_folders.library_db") as mock_lib:
        mock_lib.return_value.get_folder_tree = AsyncMock(return_value=tree)
        result = await list_tool._execute(
            user_id=_TEST_USER_ID, session=session, include_agents=False
        )

    assert isinstance(result, FolderListResponse)
    assert result.root_agents is None


@pytest.mark.asyncio
async def test_list_folders_db_error(list_tool, session):
    with patch("backend.copilot.tools.manage_folders.library_db") as mock_lib:
        mock_lib.return_value.get_folder_tree = AsyncMock(
            side_effect=Exception("timeout")
        )
        result = await list_tool._execute(user_id=_TEST_USER_ID, session=session)

    assert isinstance(result, ErrorResponse)
    assert result.error == "list_folders_failed"


# ── UpdateFolderTool ──


@pytest.fixture
def update_tool():
    return UpdateFolderTool()


@pytest.mark.asyncio
async def test_update_folder_missing_id(update_tool, session):
    result = await update_tool._execute(
        user_id=_TEST_USER_ID, session=session, folder_id=""
    )
    assert isinstance(result, ErrorResponse)
    assert result.error == "missing_folder_id"


@pytest.mark.asyncio
async def test_update_folder_none_id(update_tool, session):
    result = await update_tool._execute(
        user_id=_TEST_USER_ID, session=session, folder_id=None
    )
    assert isinstance(result, ErrorResponse)
    assert result.error == "missing_folder_id"


@pytest.mark.asyncio
async def test_update_folder_success(update_tool, session):
    folder = _make_folder(name="Renamed")
    with patch("backend.copilot.tools.manage_folders.library_db") as mock_lib:
        mock_lib.return_value.update_folder = AsyncMock(return_value=folder)
        result = await update_tool._execute(
            user_id=_TEST_USER_ID, session=session, folder_id="folder-1", name="Renamed"
        )

    assert isinstance(result, FolderUpdatedResponse)
    assert result.folder.name == "Renamed"


@pytest.mark.asyncio
async def test_update_folder_db_error(update_tool, session):
    with patch("backend.copilot.tools.manage_folders.library_db") as mock_lib:
        mock_lib.return_value.update_folder = AsyncMock(
            side_effect=Exception("not found")
        )
        result = await update_tool._execute(
            user_id=_TEST_USER_ID, session=session, folder_id="folder-1", name="X"
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "update_folder_failed"


# ── MoveFolderTool ──


@pytest.fixture
def move_tool():
    return MoveFolderTool()


@pytest.mark.asyncio
async def test_move_folder_missing_id(move_tool, session):
    result = await move_tool._execute(
        user_id=_TEST_USER_ID, session=session, folder_id=""
    )
    assert isinstance(result, ErrorResponse)
    assert result.error == "missing_folder_id"


@pytest.mark.asyncio
async def test_move_folder_to_parent(move_tool, session):
    folder = _make_folder(name="Moved")
    with patch("backend.copilot.tools.manage_folders.library_db") as mock_lib:
        mock_lib.return_value.move_folder = AsyncMock(return_value=folder)
        result = await move_tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            folder_id="folder-1",
            target_parent_id="parent-1",
        )

    assert isinstance(result, FolderMovedResponse)
    assert "subfolder" in result.message


@pytest.mark.asyncio
async def test_move_folder_to_root(move_tool, session):
    folder = _make_folder(name="Moved")
    with patch("backend.copilot.tools.manage_folders.library_db") as mock_lib:
        mock_lib.return_value.move_folder = AsyncMock(return_value=folder)
        result = await move_tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            folder_id="folder-1",
            target_parent_id=None,
        )

    assert isinstance(result, FolderMovedResponse)
    assert "root level" in result.message


@pytest.mark.asyncio
async def test_move_folder_db_error(move_tool, session):
    with patch("backend.copilot.tools.manage_folders.library_db") as mock_lib:
        mock_lib.return_value.move_folder = AsyncMock(side_effect=Exception("circular"))
        result = await move_tool._execute(
            user_id=_TEST_USER_ID, session=session, folder_id="folder-1"
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "move_folder_failed"


# ── DeleteFolderTool ──


@pytest.fixture
def delete_tool():
    return DeleteFolderTool()


@pytest.mark.asyncio
async def test_delete_folder_missing_id(delete_tool, session):
    result = await delete_tool._execute(
        user_id=_TEST_USER_ID, session=session, folder_id=""
    )
    assert isinstance(result, ErrorResponse)
    assert result.error == "missing_folder_id"


@pytest.mark.asyncio
async def test_delete_folder_success(delete_tool, session):
    with patch("backend.copilot.tools.manage_folders.library_db") as mock_lib:
        mock_lib.return_value.delete_folder = AsyncMock(return_value=None)
        result = await delete_tool._execute(
            user_id=_TEST_USER_ID, session=session, folder_id="folder-1"
        )

    assert isinstance(result, FolderDeletedResponse)
    assert result.folder_id == "folder-1"
    assert "root level" in result.message


@pytest.mark.asyncio
async def test_delete_folder_db_error(delete_tool, session):
    with patch("backend.copilot.tools.manage_folders.library_db") as mock_lib:
        mock_lib.return_value.delete_folder = AsyncMock(
            side_effect=Exception("permission denied")
        )
        result = await delete_tool._execute(
            user_id=_TEST_USER_ID, session=session, folder_id="folder-1"
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "delete_folder_failed"


# ── MoveAgentsToFolderTool ──


@pytest.fixture
def move_agents_tool():
    return MoveAgentsToFolderTool()


@pytest.mark.asyncio
async def test_move_agents_missing_ids(move_agents_tool, session):
    result = await move_agents_tool._execute(
        user_id=_TEST_USER_ID, session=session, agent_ids=[]
    )
    assert isinstance(result, ErrorResponse)
    assert result.error == "missing_agent_ids"


@pytest.mark.asyncio
async def test_move_agents_success(move_agents_tool, session):
    agents = [
        _make_library_agent(id="a1", name="Agent Alpha"),
        _make_library_agent(id="a2", name="Agent Beta"),
    ]
    with patch("backend.copilot.tools.manage_folders.library_db") as mock_lib:
        mock_lib.return_value.bulk_move_agents_to_folder = AsyncMock(
            return_value=agents
        )
        result = await move_agents_tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_ids=["a1", "a2"],
            folder_id="folder-1",
        )

    assert isinstance(result, AgentsMovedToFolderResponse)
    assert result.count == 2
    assert result.agent_names == ["Agent Alpha", "Agent Beta"]
    assert "Agent Alpha" in result.message
    assert "Agent Beta" in result.message


@pytest.mark.asyncio
async def test_move_agents_to_root(move_agents_tool, session):
    agents = [_make_library_agent(id="a1", name="Agent One")]
    with patch("backend.copilot.tools.manage_folders.library_db") as mock_lib:
        mock_lib.return_value.bulk_move_agents_to_folder = AsyncMock(
            return_value=agents
        )
        result = await move_agents_tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_ids=["a1"],
            folder_id=None,
        )

    assert isinstance(result, AgentsMovedToFolderResponse)
    assert "root level" in result.message


@pytest.mark.asyncio
async def test_move_agents_db_error(move_agents_tool, session):
    with patch("backend.copilot.tools.manage_folders.library_db") as mock_lib:
        mock_lib.return_value.bulk_move_agents_to_folder = AsyncMock(
            side_effect=Exception("folder not found")
        )
        result = await move_agents_tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_ids=["a1"],
            folder_id="bad-folder",
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "move_agents_failed"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "folder_id, message",
    [
        ("folder-1", "No workflows were moved: they're already in that folder."),
        (None, "No workflows were moved: they're already at root level."),
    ],
)
async def test_move_agents_none_moved_returns_error(
    move_agents_tool, session, folder_id, message
):
    with patch("backend.copilot.tools.manage_folders.library_db") as mock_lib:
        mock_lib.return_value.bulk_move_agents_to_folder = AsyncMock(return_value=[])
        result = await move_agents_tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_ids=["a1", "a2"],
            folder_id=folder_id,
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "no_agents_moved"
    assert result.message == message


@pytest.mark.asyncio
async def test_move_agents_not_found_error(move_agents_tool, session):
    with patch("backend.copilot.tools.manage_folders.library_db") as mock_lib:
        mock_lib.return_value.bulk_move_agents_to_folder = AsyncMock(
            side_effect=NotFoundError("Workflows not found in your library: missing-1")
        )
        mock_lib.return_value.get_folder = AsyncMock(return_value=_make_folder())
        result = await move_agents_tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_ids=["a1", "missing-1"],
            folder_id="folder-1",
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "not_found"
    assert "missing-1" in result.message
    assert "Nothing was moved" in result.message


@pytest.mark.parametrize("folder_id", ["folder-9", "   "], ids=["unknown", "blank"])
@pytest.mark.asyncio
async def test_move_agents_to_a_missing_folder_is_folder_not_found(
    move_agents_tool, session, folder_id
):
    """A missing target folder is named as the other folder tools name it,
    and as an MCP caller's folder in another organization is refused."""
    miss = NotFoundError(f"Folder #{folder_id} not found")
    with patch("backend.copilot.tools.manage_folders.library_db") as mock_lib:
        mock_lib.return_value.bulk_move_agents_to_folder = AsyncMock(side_effect=miss)
        mock_lib.return_value.get_folder = AsyncMock(side_effect=miss)
        result = await move_agents_tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_ids=["a1"],
            folder_id=folder_id,
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "folder_not_found"
    assert result.message == f"Folder #{folder_id} not found"


@pytest.mark.asyncio
async def test_move_agents_message_uses_moved_names_only(move_agents_tool, session):
    agents = [_make_library_agent(id="a1", name="Agent Alpha")]
    with patch("backend.copilot.tools.manage_folders.library_db") as mock_lib:
        mock_lib.return_value.bulk_move_agents_to_folder = AsyncMock(
            return_value=agents
        )
        result = await move_agents_tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_ids=["graph-1"],
            folder_id="folder-1",
        )

    assert isinstance(result, AgentsMovedToFolderResponse)
    assert result.message == "Moved Agent Alpha to the folder."
    assert result.count == 1
    assert result.agent_ids == ["a1"]


@pytest.mark.asyncio
@pytest.mark.parametrize("external_caller", [False, True])
async def test_move_agents_keeps_an_external_call_in_its_organization(
    move_agents_tool, session, external_caller
):
    """A graph ID can name the graph's entries in several organizations; a
    chat, and an External API call alike, moves only the ones in its own
    organization and team."""
    session.external_caller = external_caller
    session.organization_id = "org-1"
    session.team_id = "team-1"
    with patch("backend.copilot.tools.manage_folders.library_db") as mock_lib:
        move = mock_lib.return_value.bulk_move_agents_to_folder = AsyncMock(
            return_value=[_make_library_agent(id="a1", name="Agent Alpha")]
        )
        await move_agents_tool._execute(
            user_id=_TEST_USER_ID,
            session=session,
            agent_ids=["graph-1"],
            folder_id="folder-1",
        )

    move.assert_awaited_once_with(
        agent_ids=["graph-1"],
        folder_id="folder-1",
        user_id=_TEST_USER_ID,
        organization_id="org-1",
        team_id_restriction="team-1",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool, call, kwargs, error, shown",
    [
        (
            CreateFolderTool(),
            "create_folder",
            {"name": "One too many"},
            FolderValidationError("You can have at most 1,000 folders."),
            "You can have at most 1,000 folders.",
        ),
        (
            UpdateFolderTool(),
            "update_folder",
            {"folder_id": "folder-1", "name": "Taken"},
            FolderAlreadyExistsError("A folder with this name already exists"),
            "A folder with this name already exists",
        ),
        (
            MoveFolderTool(),
            "move_folder",
            {"folder_id": "folder-1", "target_parent_id": "folder-2"},
            FolderValidationError("Folders cannot be nested more than 32 levels"),
            "Folders cannot be nested more than 32 levels",
        ),
        (
            CreateFolderTool(),
            "create_folder",
            {"name": "Reports"},
            RuntimeError('relation "LibraryFolder" does not exist'),
            "an internal error",
        ),
    ],
)
async def test_an_external_caller_is_told_why_a_folder_change_was_refused(
    session, tool, call, kwargs, error, shown
):
    session.external_caller = True
    with patch("backend.copilot.tools.manage_folders.library_db") as mock_lib:
        setattr(mock_lib.return_value, call, AsyncMock(side_effect=error))
        result = await tool._execute(user_id=_TEST_USER_ID, session=session, **kwargs)

    assert isinstance(result, ErrorResponse)
    assert result.message.endswith(f": {shown}")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "supplied, field",
    [
        ({"name": "x" * (MAX_NAME_LENGTH + 1)}, "name"),
        ({"name": "Reports", "color": "red"}, "color"),
    ],
    ids=["name too long", "colour not #RRGGBB"],
)
async def test_an_external_caller_is_told_which_field_a_folder_write_refused(
    session, supplied: dict[str, str], field: str
):
    """The real write refuses the field against its request model before any
    query, so this drives that module rather than a double of it."""
    session.external_caller = True
    with patch("backend.copilot.tools.manage_folders.library_db", lambda: library_db):
        result = await CreateFolderTool()._execute(
            user_id=_TEST_USER_ID, session=session, **supplied
        )

    assert isinstance(result, ErrorResponse)
    assert field in result.message
    assert "an internal error" not in result.message
    assert supplied[field] not in result.message


@pytest.mark.parametrize(
    ("tool", "method", "args"),
    [
        (CreateFolderTool(), "create_folder", {"name": "X", "parent_id": "folder-9"}),
        (UpdateFolderTool(), "update_folder", {"name": "X"}),
        (MoveFolderTool(), "move_folder", {"target_parent_id": None}),
        (DeleteFolderTool(), "delete_folder", {}),
    ],
)
@pytest.mark.asyncio
async def test_a_folder_that_isnt_there_is_named_not_an_internal_error(
    tool, method, args, session
):
    """A missing folder is named as folder_not_found, even to an MCP caller."""
    session.external_caller = True
    with patch("backend.copilot.tools.manage_folders.library_db") as mock_lib:
        setattr(
            mock_lib.return_value,
            method,
            AsyncMock(side_effect=NotFoundError("Folder #folder-9 not found")),
        )
        result = await tool._execute(
            user_id=_TEST_USER_ID, session=session, folder_id="folder-9", **args
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "folder_not_found"
    assert result.message == "Folder #folder-9 not found"
