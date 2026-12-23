"""The folders of a Local PC chat.

A chat's first folder is its execution target and its session id is the chat's
own. Every folder added later is a session of its own on the same computer,
named after the chat and the folder (``<chat id>-f1``), with its own signed
grant. The computer's file jail therefore holds each folder apart: a grant
covers one folder and nothing else, and no code here widens one.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict

from backend.copilot.model import (
    MAX_LOCAL_FOLDERS,
    PRIMARY_FOLDER_ID,
    ChatSessionMetadata,
    LocalExecutionTargetMetadata,
)

MAX_FOLDER_ID = 999
_FOLDER_SESSION_ID = re.compile(r"^(?P<chat>.+)-(?P<folder>f[1-9][0-9]{0,2})$")


class LocalFolder(BaseModel):
    model_config = ConfigDict(frozen=True)

    folder_id: str
    session_id: str
    directory_ref: str
    allowed_root: str
    root_fingerprint: str
    root_grant: str
    revision: int
    removing: bool = False

    @property
    def is_primary(self) -> bool:
        return self.folder_id == PRIMARY_FOLDER_ID


def folder_session_id(chat_id: str, folder_id: str) -> str:
    """The id of the computer's session for one of a chat's folders."""
    return chat_id if folder_id == PRIMARY_FOLDER_ID else f"{chat_id}-{folder_id}"


def split_folder_session_id(session_id: str) -> tuple[str, str]:
    """``(chat id, folder id)`` for a session id; a plain chat id is its first
    folder's."""
    match = _FOLDER_SESSION_ID.match(session_id)
    if match is None:
        return session_id, PRIMARY_FOLDER_ID
    return match["chat"], match["folder"]


def looks_like_folder_session_id(session_id: str) -> bool:
    """Whether a chat id a client picked could be taken for a folder's session."""
    return _FOLDER_SESSION_ID.match(session_id) is not None


def local_folders(chat_id: str, metadata: ChatSessionMetadata) -> list[LocalFolder]:
    """Every folder of a Local PC chat, the first one first; none for a chat
    that is not on a Local PC."""
    target = metadata.execution_target
    if target.kind != "local":
        return []
    return [
        LocalFolder(
            folder_id=PRIMARY_FOLDER_ID,
            session_id=chat_id,
            directory_ref=target.directory_ref,
            allowed_root=target.allowed_root,
            root_fingerprint=target.root_fingerprint,
            root_grant=target.root_grant,
            revision=target.revision,
            removing=False,
        ),
        *(
            LocalFolder(
                folder_id=folder.folder_id,
                session_id=folder_session_id(chat_id, folder.folder_id),
                directory_ref=folder.directory_ref,
                allowed_root=folder.allowed_root,
                root_fingerprint=folder.root_fingerprint,
                root_grant=folder.root_grant,
                revision=folder.revision,
                removing=folder.removing,
            )
            for folder in metadata.local_folders
        ),
    ]


def next_folder_id(metadata: ChatSessionMetadata) -> str:
    """The lowest free folder id in the accepted range (f1 to f999).

    Ids above the highest in use are preferred so a removed folder's id is not
    reused at once; once those run out, a freed lower id is taken. Removing a
    folder closes its session on the computer, so reuse is safe. Raises when
    all 999 are held."""
    used = {int(folder.folder_id[1:]) for folder in metadata.local_folders}
    candidate = max(used, default=0) + 1
    if candidate > MAX_FOLDER_ID:
        candidate = next((n for n in range(1, MAX_FOLDER_ID + 1) if n not in used), 0)
    if not 1 <= candidate <= MAX_FOLDER_ID:
        raise ValueError("no free folder id")
    return f"f{candidate}"


def folder_target(
    primary: LocalExecutionTargetMetadata, folder: LocalFolder
) -> LocalExecutionTargetMetadata:
    """*folder* as an execution target on the chat's computer."""
    return LocalExecutionTargetMetadata(
        machine_id=primary.machine_id,
        directory_ref=folder.directory_ref,
        allowed_root=folder.allowed_root,
        root_fingerprint=folder.root_fingerprint,
        root_grant=folder.root_grant,
        revision=folder.revision,
    )


__all__ = [
    "MAX_LOCAL_FOLDERS",
    "LocalFolder",
    "folder_session_id",
    "folder_target",
    "local_folders",
    "looks_like_folder_session_id",
    "next_folder_id",
    "split_folder_session_id",
]
