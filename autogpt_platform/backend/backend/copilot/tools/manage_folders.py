"""Folder management tools for the copilot."""

import uuid
from typing import Any

from prisma.enums import APIKeyPermission

from backend.api.features.library import model as library_model
from backend.api.features.library.db import collect_tree_ids
from backend.api.features.library.exceptions import FolderValidationError
from backend.copilot.model import ChatSession
from backend.data.db_accessors import library_db
from backend.data.tenancy import ResourceAccess
from backend.util.exceptions import NotFoundError

from .base import BaseTool
from .external_scope import error_detail
from .models import (
    AgentsMovedToFolderResponse,
    ErrorResponse,
    FolderAgentSummary,
    FolderCreatedResponse,
    FolderDeletedResponse,
    FolderInfo,
    FolderListResponse,
    FolderMovedResponse,
    FolderTreeInfo,
    FolderUpdatedResponse,
    ToolResponseBase,
)


def _folder_to_info(
    folder: library_model.LibraryFolder,
    agents: list[FolderAgentSummary] | None = None,
) -> FolderInfo:
    """Convert a LibraryFolder DB model to a FolderInfo response model."""
    return FolderInfo(
        id=folder.id,
        name=folder.name,
        parent_id=folder.parent_id,
        icon=folder.icon,
        color=folder.color,
        agent_count=folder.agent_count,
        subfolder_count=folder.subfolder_count,
        agents=agents,
    )


def _tree_to_info(
    tree: library_model.LibraryFolderTree,
    agents_map: dict[str, list[FolderAgentSummary]] | None = None,
) -> FolderTreeInfo:
    """Recursively convert a LibraryFolderTree to a FolderTreeInfo response."""
    return FolderTreeInfo(
        id=tree.id,
        name=tree.name,
        parent_id=tree.parent_id,
        icon=tree.icon,
        color=tree.color,
        agent_count=tree.agent_count,
        subfolder_count=tree.subfolder_count,
        children=[_tree_to_info(child, agents_map) for child in tree.children],
        agents=agents_map.get(tree.id) if agents_map else None,
    )


def _flat_folders(tree: list[FolderTreeInfo]) -> list[FolderInfo]:
    """Every folder in a tree on its own, parents first, each with its
    `parent_id`; their workflows stay in the tree, so a listing doesn't carry
    them twice."""
    flat: list[FolderInfo] = []
    for node in tree:
        flat.append(FolderInfo(**node.model_dump(exclude={"children", "agents"})))
        flat.extend(_flat_folders(node.children))
    return flat


def _folder_not_found(error: NotFoundError, session_id: str | None) -> ErrorResponse:
    """A folder the call named that doesn't exist, named in the reply. The
    generic failure below would hide it behind "an internal error" for an MCP
    caller, and an unknown id is an error in every tool."""
    return ErrorResponse(
        message=str(error), error="folder_not_found", session_id=session_id
    )


async def _folder_miss(folder_id: str, user_id: str) -> NotFoundError | None:
    """The `NotFoundError` `get_folder` raises when the user has no such
    folder, or None when the folder is there."""
    try:
        await library_db().get_folder(folder_id, user_id)
    except NotFoundError as miss:
        return miss
    return None


def _to_agent_summaries(
    raw: list[dict[str, str | None]],
) -> list[FolderAgentSummary]:
    """Convert raw agent dicts to typed FolderAgentSummary models."""
    return [
        FolderAgentSummary(
            id=a["id"] or "",
            name=a["name"] or "",
            description=a["description"] or "",
        )
        for a in raw
    ]


def _to_agent_summaries_map(
    raw: dict[str, list[dict[str, str | None]]],
) -> dict[str, list[FolderAgentSummary]]:
    """Convert a folder-id-keyed dict of raw agents to typed summaries."""
    return {fid: _to_agent_summaries(agents) for fid, agents in raw.items()}


class CreateFolderTool(BaseTool):
    """Tool for creating a library folder."""

    echoes_caller_paths = True  # a folder's name, as the caller chose it

    @property
    def name(self) -> str:
        return "create_folder"

    @property
    def allow_external_use(self):
        return True, [APIKeyPermission.WRITE_LIBRARY]

    @property
    def description(self) -> str:
        return "Create a library folder. Use parent_id to nest inside another folder."

    @property
    def requires_auth(self) -> bool:
        return True

    @property
    def resource_access(self) -> ResourceAccess:
        return "create"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Folder name (max 100 chars).",
                },
                "parent_id": {
                    "type": "string",
                    "description": "Parent folder ID (omit for root).",
                    "title": "Inside folder",
                    "entity": "library_folder",
                },
                "icon": {
                    "type": "string",
                    "description": "Icon identifier.",
                    "entity": None,
                },
                "color": {
                    "type": "string",
                    "description": "Hex color (#RRGGBB).",
                },
            },
            "required": ["name"],
        }

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        name: str = "",
        parent_id: str | None = None,
        icon: str | None = None,
        color: str | None = None,
        **kwargs,
    ) -> ToolResponseBase:
        """Create a folder with the given name and optional parent/icon/color."""
        assert user_id is not None  # guaranteed by requires_auth
        name = (name or "").strip()
        session_id = session.session_id if session else None

        if not name:
            return ErrorResponse(
                message="Please provide a folder name.",
                error="missing_name",
                session_id=session_id,
            )

        try:
            folder = await library_db().create_folder(
                user_id=user_id,
                name=name,
                parent_id=parent_id,
                icon=icon,
                color=color,
                organization_id=session.organization_id,
                team_id=session.team_id,
                # Minted once, so a resend after a lost answer finds the
                # folder this call made.
                folder_id=str(uuid.uuid4()),
            )
        except FolderValidationError as e:
            # Written for the user: the cap, the depth limit or a name clash.
            return ErrorResponse(
                message=f"Failed to create folder: {e}",
                error="create_folder_failed",
                session_id=session_id,
            )
        except NotFoundError as e:
            return _folder_not_found(e, session_id)
        except Exception as e:
            return ErrorResponse(
                message=f"Failed to create folder: {error_detail(e, session)}",
                error="create_folder_failed",
                session_id=session_id,
            )

        return FolderCreatedResponse(
            message=f"Folder '{folder.name}' created successfully!",
            folder=_folder_to_info(folder),
            session_id=session_id,
        )


class ListFoldersTool(BaseTool):
    """Tool for listing library folders."""

    @property
    def name(self) -> str:
        return "list_folders"

    @property
    def allow_external_use(self):
        return True, [APIKeyPermission.READ_LIBRARY]

    @property
    def description(self) -> str:
        return (
            "List library folders. Omit parent_id for full tree. "
            "Set include_agents=true when user asks about agents, wants to see "
            "what's in their folders, or mentions agents alongside folders."
        )

    @property
    def requires_auth(self) -> bool:
        return True

    @property
    def resource_access(self) -> ResourceAccess:
        return "view"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "parent_id": {
                    "type": "string",
                    "description": "List children of this folder (omit for full tree).",
                },
                "include_agents": {
                    "type": "boolean",
                    "description": "Include agents in each folder (default: false).",
                },
            },
            "required": [],
        }

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        parent_id: str | None = None,
        include_agents: bool = False,
        **kwargs,
    ) -> ToolResponseBase:
        """List folders as a flat list (by parent) or full tree."""
        assert user_id is not None  # guaranteed by requires_auth
        session_id = session.session_id if session else None

        try:
            if parent_id is not None:
                # Raises NotFoundError: listing a folder that isn't there
                # would otherwise read as an empty one. An empty id names
                # none either; only leaving it out lists the whole tree.
                await library_db().get_folder(parent_id, user_id)
                folders = await library_db().list_folders(
                    user_id=user_id,
                    parent_id=parent_id,
                    organization_id=session.organization_id,
                    team_id_restriction=session.team_id,
                )
                raw_map = (
                    await library_db().get_folder_agents_map(
                        user_id,
                        [f.id for f in folders],
                        session.organization_id,
                        session.team_id,
                    )
                    if include_agents
                    else None
                )
                agents_map = _to_agent_summaries_map(raw_map) if raw_map else None
                return FolderListResponse(
                    message=f"Found {len(folders)} folder(s).",
                    folders=[
                        _folder_to_info(f, agents_map.get(f.id) if agents_map else None)
                        for f in folders
                    ],
                    count=len(folders),
                    session_id=session_id,
                )
            else:
                tree = await library_db().get_folder_tree(
                    user_id=user_id,
                    organization_id=session.organization_id,
                    team_id_restriction=session.team_id,
                )
                all_ids = collect_tree_ids(tree)
                agents_map = None
                root_agents = None
                if include_agents:
                    raw_map = await library_db().get_folder_agents_map(
                        user_id,
                        all_ids,
                        session.organization_id,
                        session.team_id,
                    )
                    agents_map = _to_agent_summaries_map(raw_map)
                    root_agents = _to_agent_summaries(
                        await library_db().get_root_agent_summaries(
                            user_id, session.organization_id, session.team_id
                        )
                    )
                tree_info = [_tree_to_info(t, agents_map) for t in tree]
                return FolderListResponse(
                    message=f"Found {len(all_ids)} folder(s) in your library.",
                    folders=_flat_folders(tree_info),
                    tree=tree_info,
                    root_agents=root_agents,
                    count=len(all_ids),
                    session_id=session_id,
                )
        except NotFoundError as e:
            return _folder_not_found(e, session_id)
        except Exception as e:
            return ErrorResponse(
                message=f"Failed to list folders: {error_detail(e, session)}",
                error="list_folders_failed",
                session_id=session_id,
            )


class UpdateFolderTool(BaseTool):
    """Tool for updating a folder's properties."""

    echoes_caller_paths = True  # a folder's name, as the caller chose it

    @property
    def name(self) -> str:
        return "update_folder"

    @property
    def allow_external_use(self):
        return True, [APIKeyPermission.WRITE_LIBRARY]

    @property
    def description(self) -> str:
        return "Update a folder's name, icon, or color."

    @property
    def requires_auth(self) -> bool:
        return True

    @property
    def resource_access(self) -> ResourceAccess:
        return "create"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "folder_id": {
                    "type": "string",
                    "description": "ID of the folder to update.",
                    "entity": "library_folder",
                },
                "name": {
                    "type": "string",
                    "description": "New name for the folder.",
                },
                "icon": {
                    "type": "string",
                    "description": "New icon identifier.",
                    "entity": None,
                },
                "color": {
                    "type": "string",
                    "description": "New hex color code (#RRGGBB).",
                },
            },
            "required": ["folder_id"],
        }

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        folder_id: str = "",
        name: str | None = None,
        icon: str | None = None,
        color: str | None = None,
        **kwargs,
    ) -> ToolResponseBase:
        """Update a folder's name, icon, or color."""
        assert user_id is not None  # guaranteed by requires_auth
        folder_id = (folder_id or "").strip()
        session_id = session.session_id if session else None

        if not folder_id:
            return ErrorResponse(
                message="Please provide a folder_id.",
                error="missing_folder_id",
                session_id=session_id,
            )

        try:
            folder = await library_db().update_folder(
                folder_id=folder_id,
                user_id=user_id,
                name=name,
                icon=icon,
                color=color,
                organization_id=session.organization_id,
                team_id_restriction=session.team_id,
            )
        except FolderValidationError as e:
            return ErrorResponse(
                message=f"Failed to update folder: {e}",
                error="update_folder_failed",
                session_id=session_id,
            )
        except NotFoundError as e:
            return _folder_not_found(e, session_id)
        except Exception as e:
            return ErrorResponse(
                message=f"Failed to update folder: {error_detail(e, session)}",
                error="update_folder_failed",
                session_id=session_id,
            )

        return FolderUpdatedResponse(
            message=f"Folder updated to '{folder.name}'.",
            folder=_folder_to_info(folder),
            session_id=session_id,
        )


class MoveFolderTool(BaseTool):
    """Tool for moving a folder to a new parent."""

    echoes_caller_paths = True  # a folder's name, as the caller chose it

    @property
    def name(self) -> str:
        return "move_folder"

    @property
    def allow_external_use(self):
        return True, [APIKeyPermission.WRITE_LIBRARY]

    @property
    def description(self) -> str:
        return "Move a folder. Set target_parent_id to null for root."

    @property
    def requires_auth(self) -> bool:
        return True

    @property
    def resource_access(self) -> ResourceAccess:
        return "create"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "folder_id": {
                    "type": "string",
                    "description": "Folder ID.",
                    "entity": "library_folder",
                },
                "target_parent_id": {
                    "type": ["string", "null"],
                    "description": "New parent folder ID (null for root).",
                    "title": "Into folder",
                    "entity": "library_folder",
                },
            },
            "required": ["folder_id"],
        }

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        folder_id: str = "",
        target_parent_id: str | None = None,
        **kwargs,
    ) -> ToolResponseBase:
        """Move a folder to a new parent or to root level."""
        assert user_id is not None  # guaranteed by requires_auth
        folder_id = (folder_id or "").strip()
        session_id = session.session_id if session else None

        if not folder_id:
            return ErrorResponse(
                message="Please provide a folder_id.",
                error="missing_folder_id",
                session_id=session_id,
            )

        try:
            folder = await library_db().move_folder(
                folder_id=folder_id,
                user_id=user_id,
                target_parent_id=target_parent_id,
                organization_id=session.organization_id,
                team_id_restriction=session.team_id,
            )
        except FolderValidationError as e:
            return ErrorResponse(
                message=f"Failed to move folder: {e}",
                error="move_folder_failed",
                session_id=session_id,
            )
        except NotFoundError as e:
            return _folder_not_found(e, session_id)
        except Exception as e:
            return ErrorResponse(
                message=f"Failed to move folder: {error_detail(e, session)}",
                error="move_folder_failed",
                session_id=session_id,
            )

        dest = "a subfolder" if target_parent_id else "root level"
        return FolderMovedResponse(
            message=f"Folder '{folder.name}' moved to {dest}.",
            folder=_folder_to_info(folder),
            target_parent_id=target_parent_id,
            session_id=session_id,
        )


class DeleteFolderTool(BaseTool):
    """Tool for deleting a folder."""

    echoes_caller_paths = True  # a folder's name, as the caller chose it

    @property
    def name(self) -> str:
        return "delete_folder"

    @property
    def allow_external_use(self):
        return True, [APIKeyPermission.WRITE_LIBRARY]

    @property
    def description(self) -> str:
        return "Delete a folder. Agents inside move to root (not deleted)."

    @property
    def requires_auth(self) -> bool:
        return True

    @property
    def resource_access(self) -> ResourceAccess:
        return "delete"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "folder_id": {
                    "type": "string",
                    "description": "ID of the folder to delete.",
                    "entity": "library_folder",
                },
            },
            "required": ["folder_id"],
        }

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        folder_id: str = "",
        **kwargs,
    ) -> ToolResponseBase:
        """Soft-delete a folder; agents inside are moved to root level."""
        assert user_id is not None  # guaranteed by requires_auth
        folder_id = (folder_id or "").strip()
        session_id = session.session_id if session else None

        if not folder_id:
            return ErrorResponse(
                message="Please provide a folder_id.",
                error="missing_folder_id",
                session_id=session_id,
            )

        try:
            await library_db().delete_folder(
                folder_id=folder_id,
                user_id=user_id,
                soft_delete=True,
                organization_id=session.organization_id,
                team_id_restriction=session.team_id,
            )
        except NotFoundError as e:
            return _folder_not_found(e, session_id)
        except Exception as e:
            return ErrorResponse(
                message=f"Failed to delete folder: {error_detail(e, session)}",
                error="delete_folder_failed",
                session_id=session_id,
            )

        return FolderDeletedResponse(
            message="Folder deleted. Any workflows inside were moved to root level.",
            folder_id=folder_id,
            session_id=session_id,
        )


class MoveAgentsToFolderTool(BaseTool):
    """Tool for moving agents into a folder."""

    echoes_caller_paths = True  # a folder's name, as the caller chose it

    @property
    def name(self) -> str:
        return "move_agents_to_folder"

    @property
    def allow_external_use(self):
        return True, [APIKeyPermission.WRITE_LIBRARY]

    @property
    def description(self) -> str:
        return "Move agents to a folder. Set folder_id to null for root."

    @property
    def requires_auth(self) -> bool:
        return True

    @property
    def resource_access(self) -> ResourceAccess:
        return "create"

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "agent_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Library agent IDs to move (or graph IDs).",
                    "entity": "library_agent",
                },
                "folder_id": {
                    "type": ["string", "null"],
                    "description": "Target folder ID (null for root).",
                    "entity": "library_folder",
                },
            },
            "required": ["agent_ids"],
        }

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        agent_ids: list[str] | None = None,
        folder_id: str | None = None,
        **kwargs,
    ) -> ToolResponseBase:
        """Move one or more agents to a folder or to root level."""
        assert user_id is not None  # guaranteed by requires_auth
        if agent_ids is None:
            agent_ids = []
        session_id = session.session_id if session else None

        if not agent_ids:
            return ErrorResponse(
                message="Please provide at least one workflow ID.",
                error="missing_agent_ids",
                session_id=session_id,
            )

        try:
            moved = await library_db().bulk_move_agents_to_folder(
                agent_ids=agent_ids,
                folder_id=folder_id,
                user_id=user_id,
                organization_id=session.organization_id,
                team_id_restriction=session.team_id,
            )
        except NotFoundError as e:
            # The move refuses a missing folder and missing workflows alike, so
            # a folder that isn't there is named as the other folder tools name
            # it; read only after a refusal, so a move that works costs nothing.
            if folder_id and (miss := await _folder_miss(folder_id, user_id)):
                return _folder_not_found(miss, session_id)
            return ErrorResponse(
                message=f"Nothing was moved. {e}",
                error="not_found",
                session_id=session_id,
            )
        except Exception as e:
            return ErrorResponse(
                message=f"Failed to move workflows: {error_detail(e, session)}",
                error="move_agents_failed",
                session_id=session_id,
            )

        # Unknown IDs raise above, so nothing moved means all are already there.
        if not moved:
            place = "in that folder" if folder_id else "at root level"
            return ErrorResponse(
                message=f"No workflows were moved: they're already {place}.",
                error="no_agents_moved",
                session_id=session_id,
            )

        moved_ids = [a.id for a in moved]
        agent_names = [a.name for a in moved]
        dest = "the folder" if folder_id else "root level"
        return AgentsMovedToFolderResponse(
            message=f"Moved {', '.join(agent_names)} to {dest}.",
            agent_ids=moved_ids,
            agent_names=agent_names,
            folder_id=folder_id,
            count=len(moved),
            session_id=session_id,
        )
