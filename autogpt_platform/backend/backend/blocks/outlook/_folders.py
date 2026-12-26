"""Mail folders, and finding one by the name its owner knows it by.

Folder fields and well-known names:
https://learn.microsoft.com/graph/api/resources/mailfolder
"""

import re

from pydantic import BaseModel, Field

from ._api import GraphAPI, GraphModel, item_path
from ._errors import OutlookError
from ._paging import read_all

MAX_FOLDERS = 500

# Names that mean the same folder in every mailbox, whatever its language.
_WELL_KNOWN = {
    "inbox": "inbox",
    "drafts": "drafts",
    "sent": "sentitems",
    "sentitems": "sentitems",
    "trash": "deleteditems",
    "deleted": "deleteditems",
    "deleteditems": "deleteditems",
    "junk": "junkemail",
    "junkemail": "junkemail",
    "spam": "junkemail",
    "archive": "archive",
    "outbox": "outbox",
}
# Folder IDs run to a hundred characters or more, longer than people's names,
# and unlike a path have no slash.
_FOLDER_ID = re.compile(r"[A-Za-z0-9_=-]{60,}")


class OutlookFolder(BaseModel):
    id: str = Field(description="Folder ID, which the other Outlook blocks take")
    name: str
    path: str = Field(description="Where it is, e.g. Inbox/Clients/Smith")
    unread_count: int = 0
    total_count: int = 0


class _GraphFolder(GraphModel):
    id: str
    display_name: str = ""
    child_folder_count: int = 0
    unread_item_count: int = 0
    total_item_count: int = 0


async def list_folders(
    api: GraphAPI, include_subfolders: bool
) -> tuple[list[OutlookFolder], bool]:
    """The mailbox's folders, each before its subfolders, and whether that is
    all of them."""
    folders: list[OutlookFolder] = []
    complete = True
    to_list = [("me/mailFolders", "")]
    while to_list and len(folders) < MAX_FOLDERS:
        path, parent = to_list.pop()
        found, all_found = await read_all(
            api, path, {"$top": "100"}, _GraphFolder, MAX_FOLDERS - len(folders)
        )
        complete = complete and all_found
        for folder in found:
            folder_path = f"{parent}{folder.display_name}"
            folders.append(
                OutlookFolder(
                    id=folder.id,
                    name=folder.display_name,
                    path=folder_path,
                    unread_count=folder.unread_item_count,
                    total_count=folder.total_item_count,
                )
            )
            if include_subfolders and folder.child_folder_count:
                children = f"{item_path('me/mailFolders', folder.id)}/childFolders"
                to_list.append((children, f"{folder_path}/"))
    folders.sort(key=lambda folder: folder.path.lower().split("/"))
    return folders, complete and not to_list


async def folder_id(api: GraphAPI, folder: str) -> str:
    """The ID, or well-known name, for a folder given by name, path or ID."""
    wanted = folder.strip().strip("/")
    if well_known := _WELL_KNOWN.get(wanted.lower().replace(" ", "")):
        return well_known
    if _FOLDER_ID.fullmatch(wanted):
        return wanted
    folders, complete = await list_folders(api, include_subfolders=True)
    by_path = [f for f in folders if f.path.lower() == wanted.lower()]
    matches = by_path or [f for f in folders if f.name.lower() == wanted.lower()]
    if matches and not by_path and not complete:
        # Another folder with this name may be among those not read.
        raise OutlookError(
            f"Outlook has more than {MAX_FOLDERS} folders, so there may be others "
            f'called "{wanted}". Give the full path, e.g. {matches[0].path}.',
            409,
        )
    if len(matches) == 1:
        return matches[0].id
    if matches:
        paths = ", ".join(f.path for f in matches[:5])
        raise OutlookError(
            f'Outlook has {len(matches)} folders called "{wanted}": {paths}. '
            "Give the full path of the one you mean.",
            409,
        )
    where = "" if complete else f" among its first {MAX_FOLDERS} folders"
    raise OutlookError(
        f'Outlook has no folder called "{wanted}"{where}. List Outlook Folders '
        "shows the ones there are.",
        404,
    )
