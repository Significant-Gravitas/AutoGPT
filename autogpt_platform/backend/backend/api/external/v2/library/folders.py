"""V2 External API - Library Folder Endpoints"""

import logging
from collections.abc import Callable
from typing import Optional

from fastapi import APIRouter, Depends, Query, Security
from prisma.enums import APIKeyPermission
from starlette import status

from backend.api.features.library import db as library_db
from backend.api.features.library.model import LibraryFolderTree as InternalFolderTree
from backend.data.tenancy import live_resource_delete_barrier

from ..models import (
    LibraryFolder,
    LibraryFolderCreateRequest,
    LibraryFolderMoveRequest,
    LibraryFolderTree,
    LibraryFolderUpdateRequest,
)
from ..pagination import Page, PageRequest, page_request
from ..tenancy import TenantContext, require_permission
from .helpers import folder_in_tenant, folder_reach, folder_reach_where

logger = logging.getLogger(__name__)

folders_router = APIRouter(tags=["library"])


@folders_router.get(
    path="/folders",
    summary="List folders in library",
    operation_id="listLibraryFolders",
)
async def list_folders(
    parent_id: Optional[str] = Query(
        default=None, description="Filter by parent folder ID. Omit for root folders."
    ),
    page: PageRequest = Depends(page_request),
    auth: TenantContext = Security(require_permission(APIKeyPermission.READ_LIBRARY)),
) -> Page[LibraryFolder]:
    """List folders in the user's library."""
    reached = await folder_reach(auth)
    folders = await library_db.list_folders(
        user_id=auth.user_id, parent_id=parent_id, reach=folder_reach_where(auth)
    )

    return page.slice(
        [
            LibraryFolder.from_internal(f)
            for f in folders
            if reached(f.organization_id, f.team_id)
        ]
    )


@folders_router.get(
    path="/folders/tree",
    summary="Get library folder tree",
    operation_id="getLibraryFolderTree",
)
async def get_folder_tree(
    page: PageRequest = Depends(page_request),
    auth: TenantContext = Security(require_permission(APIKeyPermission.READ_LIBRARY)),
) -> Page[LibraryFolderTree]:
    """Get the full folder tree for the user's library.

    Pagination applies to the root folders; each item carries its whole subtree.
    """
    reached = await folder_reach(auth)
    tree = await library_db.get_folder_tree(
        user_id=auth.user_id, reach=folder_reach_where(auth)
    )

    return page.slice(
        [LibraryFolderTree.from_internal(f) for f in _reached_tree(tree, reached)]
    )


@folders_router.get(
    path="/folders/{folder_id}",
    summary="Get folder in library",
    operation_id="getLibraryFolder",
)
async def get_folder(
    folder_id: str,
    auth: TenantContext = Security(require_permission(APIKeyPermission.READ_LIBRARY)),
) -> LibraryFolder:
    """Get details of a specific folder."""
    return LibraryFolder.from_internal(await folder_in_tenant(folder_id, auth))


@folders_router.post(
    path="/folders",
    summary="Create folder in library",
    operation_id="createLibraryFolder",
    status_code=status.HTTP_201_CREATED,
)
async def create_folder(
    request: LibraryFolderCreateRequest,
    auth: TenantContext = Security(require_permission(APIKeyPermission.WRITE_LIBRARY)),
) -> LibraryFolder:
    """Create a new folder in the user's library."""
    if request.parent_id:
        await folder_in_tenant(request.parent_id, auth)

    folder = await library_db.create_folder(
        user_id=auth.user_id,
        name=request.name,
        parent_id=request.parent_id,
        icon=request.icon,
        color=request.color,
        organization_id=auth.organization_id,
        team_id=auth.team_id,
    )
    return LibraryFolder.from_internal(folder)


@folders_router.patch(
    path="/folders/{folder_id}",
    summary="Update folder in library",
    operation_id="updateLibraryFolder",
)
async def update_folder(
    request: LibraryFolderUpdateRequest,
    folder_id: str,
    auth: TenantContext = Security(require_permission(APIKeyPermission.WRITE_LIBRARY)),
) -> LibraryFolder:
    """Update properties of a folder."""
    current = await folder_in_tenant(folder_id, auth)

    folder = await library_db.update_folder(
        folder_id=folder_id,
        user_id=auth.user_id,
        name=request.name,
        icon=request.icon,
        color=request.color,
        organization_id=current.organization_id,
        team_id_restriction=current.team_id,
    )
    return LibraryFolder.from_internal(folder)


@folders_router.post(
    path="/folders/{folder_id}/move",
    summary="Move folder in library",
    operation_id="moveLibraryFolder",
)
async def move_folder(
    request: LibraryFolderMoveRequest,
    folder_id: str,
    auth: TenantContext = Security(require_permission(APIKeyPermission.WRITE_LIBRARY)),
) -> LibraryFolder:
    """Move a folder to a new parent. Set target_parent_id to null to move to root."""
    current = await folder_in_tenant(folder_id, auth)
    if request.target_parent_id:
        await folder_in_tenant(request.target_parent_id, auth)

    folder = await library_db.move_folder(
        folder_id=folder_id,
        user_id=auth.user_id,
        target_parent_id=request.target_parent_id,
        organization_id=current.organization_id,
        team_id_restriction=current.team_id,
    )
    return LibraryFolder.from_internal(folder)


@folders_router.delete(
    path="/folders/{folder_id}",
    summary="Delete folder in library",
    operation_id="deleteLibraryFolder",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_folder(
    folder_id: str,
    auth: TenantContext = Security(require_permission(APIKeyPermission.WRITE_LIBRARY)),
) -> None:
    """
    Delete a folder and its subfolders. Agents in this folder will be moved to root.

    Needs the role that deletes it in the web app, where the folder lives.
    """
    current = await folder_in_tenant(folder_id, auth)

    async with live_resource_delete_barrier(
        auth.user_id, current.organization_id, current.team_id
    ):
        await library_db.delete_folder(
            folder_id=folder_id,
            user_id=auth.user_id,
            organization_id=current.organization_id,
            team_id_restriction=current.team_id,
        )


def _reached_tree(
    nodes: list[InternalFolderTree],
    reached: Callable[[Optional[str], Optional[str]], bool],
) -> list[InternalFolderTree]:
    """The folders the credential reaches, each with its reached subfolders."""
    return [
        node.model_copy(update={"children": _reached_tree(node.children, reached)})
        for node in nodes
        if reached(node.organization_id, node.team_id)
    ]
