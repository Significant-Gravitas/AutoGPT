"""Open a helper chat in the same place as the chat that asked for it.

A chat started by another chat (a sub-session, a delegation, a hand-off or a
background task) must run where its parent runs. A parent on someone's
computer gets a child on that computer, in the same folder. When that can't
be arranged the caller must say so: a child never quietly lands in the cloud,
where it can't see the parent's files.

The computer signs a folder grant per chat, so the child can't reuse the
parent's. The computer verifies the parent's grant and signs a new one for the
child (see ``attach_child_machine_session``). The child is detached again at
once: each of its turns restores it from the stored grant, like any other
Local PC chat.
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any, AsyncIterator
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from backend.api.features.local_executor.gating import is_local_executor_enabled
from backend.api.features.local_executor.organization import (
    OrganizationRefusedError,
    require_computers,
)

from .config import ChatConfig
from .local_executor import missing_folders_notice
from .local_folders import folder_session_id
from .model import (
    ChatSession,
    ExecutionTargetMetadata,
    LocalExecutionTargetMetadata,
    LocalFolderGrant,
    delete_chat_session,
    get_chat_session_metadata,
    update_session_local_folders,
)
from .tools.local_pc_machine import (
    MachineConnectionStaleError,
    MachineControlError,
    MachineNotConnectedError,
    MachineSessionBinding,
    attach_child_machine_session,
    detach_machine_session,
    get_machine_presence,
)
from .tools.local_pc_relay_protocol import RelayPresence

logger = logging.getLogger(__name__)

_NOT_CONNECTED = (
    "Your computer isn't connected, so a helper chat can't open in this "
    "chat's folder. Reconnect it and try again."
)
_APP_OUT_OF_DATE = (
    "Your computer's app could not open a helper chat in this chat's folder. "
    "Update the app, then try again."
)

_ORG_REFUSES = (
    "The organization this chat is in doesn't allow members' own computers, so a "
    "helper chat can't open on yours. An owner or admin can change that in the "
    "organization's settings."
)
_ORG_UNCHECKED = (
    "Whether this organization allows members' own computers could not be checked "
    "just now, so a helper chat could not open. Try again."
)

RUNTIME_MISMATCH = (
    "That chat runs somewhere other than this one (a different computer or "
    "folder, or the cloud), so it can't carry on this work. Start a new one."
)
ATTACH_FROM_PARENT_CAPABILITY = "attach_from_parent"
# Refusals that are about one folder, not about the computer.
_FOLDER_ONLY_CODES = frozenset(
    {
        "DIRECTORY_UNAVAILABLE",
        "MACHINE_REQUEST_TIMEOUT",
        "ROOT_GRANT_INVALID",
        "SESSION_REVISION_MISMATCH",
    }
)


class LocalRuntimeUnavailable(Exception):
    """The parent runs on a computer and a child can't be opened there.

    ``str(exc)`` is plain words for the person. ``retry`` says whether trying
    again can help (a computer that is offline) or not (a folder that moved).
    """

    def __init__(self, message: str, *, retry: bool = True) -> None:
        super().__init__(message)
        self.retry = retry


class ChildRuntime(BaseModel):
    """What a child chat is created with, so it runs where its parent runs.

    Both are None for a parent that runs in the cloud: the child takes the
    default, which is the cloud too.
    """

    model_config = ConfigDict(frozen=True)

    session_id: str | None = None
    execution_target: ExecutionTargetMetadata | None = None

    @property
    def create_args(self) -> dict[str, Any]:
        """Keyword arguments for ``create_chat_session``: none for the cloud,
        so a cloud child is created exactly as it always was."""
        if self.session_id is None or self.execution_target is None:
            return {}
        return {
            "session_id": self.session_id,
            "execution_target": self.execution_target,
        }


async def same_runtime(user_id: str, parent: ChatSession, child: ChatSession) -> bool:
    """Whether a chat that exists already runs where *parent* does: the same
    first folder, and no added folder the parent doesn't hold now. It may hold
    fewer, having opened while one couldn't be reached."""
    mine = parent.metadata.execution_target
    theirs = child.metadata.execution_target
    if not isinstance(mine, LocalExecutionTargetMetadata):
        return not isinstance(theirs, LocalExecutionTargetMetadata)
    if not (
        isinstance(theirs, LocalExecutionTargetMetadata)
        and theirs.machine_id == mine.machine_id
        and theirs.root_fingerprint == mine.root_fingerprint
    ):
        return False
    added = await _current_folders(user_id, parent)
    return {folder.root_fingerprint for folder in child.metadata.local_folders} <= {
        folder.root_fingerprint for folder in added
    }


async def _current_folders(user_id: str, chat: ChatSession) -> list[LocalFolderGrant]:
    """The chat's added folders as stored now. A running turn holds the list it
    set up with, and the person may have added or removed one since."""
    stored = await get_chat_session_metadata(chat.session_id, user_id)
    return (stored or chat).metadata.local_folders


async def missing_folders_note(user_id: str, parent: ChatSession, child_id: str) -> str:
    """What to tell the caller if the helper chat lacks some of its folders,
    else "". Said after the chat has its work, so it never raises."""
    if not isinstance(parent.metadata.execution_target, LocalExecutionTargetMetadata):
        return ""
    try:
        child = await get_chat_session_metadata(child_id, user_id)
        if child is None:
            return ""
        held = {folder.root_fingerprint for folder in child.metadata.local_folders}
        missing = [
            folder.allowed_root
            for folder in await _current_folders(user_id, parent)
            if folder.root_fingerprint not in held
        ]
    except Exception:
        logger.warning("Could not compare a helper chat's folders", exc_info=True)
        return ""
    return missing_folders_notice(missing) if missing else ""


@asynccontextmanager
async def child_runtime(
    user_id: str, parent: ChatSession
) -> AsyncIterator[ChildRuntime]:
    """Where a child of *parent* has to run, ready to pass to
    ``create_chat_session``.

    For a Local PC parent this attaches the child's session id on the
    parent's computer, in its first folder and in each added one the computer
    can give, stores the added ones on the child once the block has created it,
    and detaches on exit (the child's
    turns restore from its stored grants). Raises ``LocalRuntimeUnavailable``
    when that can't be done. Nothing falls back to the cloud.
    """
    target = parent.metadata.execution_target
    if not isinstance(target, LocalExecutionTargetMetadata):
        yield ChildRuntime()
        return

    if not await is_local_executor_enabled(user_id):
        raise LocalRuntimeUnavailable(
            "Local PC chats are turned off for this account, so a helper chat "
            "can't open on your computer.",
            retry=False,
        )

    try:
        await require_computers(parent.organization_id, in_chat=True)
    except OrganizationRefusedError as exc:
        # Its own words name the organization, which Otto must not read.
        raise LocalRuntimeUnavailable(
            _ORG_UNCHECKED if exc.unchecked else _ORG_REFUSES, retry=exc.unchecked
        ) from exc

    child_id = str(uuid4())
    try:
        presence = await get_machine_presence(
            user_id,
            ChatConfig().local_pc_executor_oauth_client_id,
            target.machine_id,
        )
    except (MachineNotConnectedError, MachineConnectionStaleError) as exc:
        raise LocalRuntimeUnavailable(_NOT_CONNECTED) from exc

    if not _machine_can_attach_from_parent(presence):
        raise LocalRuntimeUnavailable(_APP_OUT_OF_DATE, retry=False)

    opened = False
    try:
        async with AsyncExitStack() as attachments:
            attached = await attachments.enter_async_context(
                _attached_child(
                    presence, child_id, parent.session_id, target.root_grant
                )
            )
            inherited = [
                (
                    folder,
                    await _inherit_folder(
                        attachments, presence, child_id, parent.session_id, folder
                    ),
                )
                for folder in await _current_folders(user_id, parent)
            ]
            opened = True
            yield ChildRuntime(
                session_id=child_id,
                execution_target=LocalExecutionTargetMetadata(
                    machine_id=target.machine_id,
                    directory_ref=target.directory_ref,
                    allowed_root=attached.allowed_root,
                    root_fingerprint=attached.fingerprint,
                    root_grant=attached.root_grant,
                    revision=attached.revision,
                ),
            )
            await _store_added_folders(user_id, parent, child_id, inherited)
    except BaseException:
        # A cancel or failure from here on means the caller never gets the id
        # of a chat that may already be saved.
        if opened:
            await _discard_child(child_id, user_id)
        raise


@asynccontextmanager
async def _attached_child(
    presence: RelayPresence,
    child_id: str,
    parent_session_id: str,
    parent_root_grant: str,
) -> AsyncIterator[MachineSessionBinding]:
    """Attach *child_id* on the parent's computer for as long as the block runs."""
    attached: MachineSessionBinding | None = None
    # An attach the computer never answered may still have happened.
    maybe_attached = False
    try:
        try:
            attached = await attach_child_machine_session(
                presence,
                session_id=child_id,
                parent_session_id=parent_session_id,
                parent_root_grant=parent_root_grant,
            )
        except MachineControlError as exc:
            maybe_attached = not exc.refused
            raise _plain(exc) from exc
        except BaseException:
            maybe_attached = True
            raise
        if attached.session_id != child_id or attached.revision != 1:
            raise LocalRuntimeUnavailable(_APP_OUT_OF_DATE, retry=False)
        yield attached
    finally:
        if attached is not None or maybe_attached:
            try:
                await detach_machine_session(presence, child_id)
            except Exception:
                logger.warning(
                    "[LocalPC] Could not detach helper chat %s after opening it",
                    child_id[:12],
                    exc_info=True,
                )


async def _inherit_folder(
    attachments: AsyncExitStack,
    presence: RelayPresence,
    child_id: str,
    parent_session_id: str,
    folder: LocalFolderGrant,
) -> LocalFolderGrant | None:
    """The child's own grant for one of the parent's added folders, or None if
    the computer can't give that folder: the child opens without it, as a
    turn of the parent's does."""
    try:
        binding = await attachments.enter_async_context(
            _attached_child(
                presence,
                folder_session_id(child_id, folder.folder_id),
                folder_session_id(parent_session_id, folder.folder_id),
                folder.root_grant,
            )
        )
    except LocalRuntimeUnavailable as unavailable:
        cause = unavailable.__cause__
        if not (
            isinstance(cause, MachineControlError) and cause.code in _FOLDER_ONLY_CODES
        ):
            raise
        logger.warning(
            "[LocalPC] Helper chat %s opens without folder %s: %s",
            child_id[:12],
            folder.folder_id,
            cause.code,
        )
        return None
    return LocalFolderGrant(
        folder_id=folder.folder_id,
        directory_ref=folder.directory_ref,
        allowed_root=binding.allowed_root,
        root_fingerprint=binding.fingerprint,
        root_grant=binding.root_grant,
        revision=binding.revision,
    )


async def _store_added_folders(
    user_id: str,
    parent: ChatSession,
    child_id: str,
    inherited: list[tuple[LocalFolderGrant, LocalFolderGrant | None]],
) -> None:
    """Store the child's grants for the folders the parent still holds: one may
    have been removed while the others were attaching."""
    if not any(grant for _, grant in inherited):
        return
    held = {
        (folder.folder_id, folder.root_fingerprint)
        for folder in await _current_folders(user_id, parent)
    }
    folders = [
        grant
        for source, grant in inherited
        if grant and (source.folder_id, source.root_fingerprint) in held
    ]
    if not folders:
        return
    stored = await update_session_local_folders(child_id, user_id, lambda _: folders)
    if stored is None:
        raise LocalRuntimeUnavailable(
            "A helper chat could not be given this chat's folders. Try again."
        )


async def _discard_child(child_id: str, user_id: str) -> None:
    try:
        # Shielded: the cancel that got us here must not stop the delete too.
        await asyncio.shield(delete_chat_session(child_id, user_id))
    except Exception:
        logger.warning(
            "[LocalPC] Could not delete helper chat %s that failed to open",
            child_id[:12],
            exc_info=True,
        )


def _machine_can_attach_from_parent(presence: RelayPresence) -> bool:
    capabilities = presence.hello.get("capabilities")
    return (
        isinstance(capabilities, list) and ATTACH_FROM_PARENT_CAPABILITY in capabilities
    )


def _plain(exc: MachineControlError) -> LocalRuntimeUnavailable:
    if isinstance(exc, (MachineNotConnectedError, MachineConnectionStaleError)):
        return LocalRuntimeUnavailable(_NOT_CONNECTED)
    if exc.code == "ROOT_GRANT_INVALID":
        return LocalRuntimeUnavailable(
            "The folder this chat uses on your computer was moved or replaced, "
            "or can't be reached, so a helper chat can't open in it. Start a "
            "new chat and pick the folder again.",
            retry=False,
        )
    if exc.code == "DIRECTORY_UNAVAILABLE":
        if exc.details.get("reason") == "not_answering":
            return LocalRuntimeUnavailable(
                "The folder this chat uses on your computer did not answer in "
                "time, so a helper chat could not open in it. Try again."
            )
        return LocalRuntimeUnavailable(
            "The folder this chat uses on your computer was moved or replaced, "
            "or can't be reached, so a helper chat can't open in it. Start a "
            "new chat and pick the folder again.",
            retry=False,
        )
    if exc.code == "SESSION_REVISION_MISMATCH":
        return LocalRuntimeUnavailable(
            "This chat's folder on your computer was changed, so a helper chat "
            "can't open from the earlier folder. Start a new chat and pick the "
            "folder again.",
            retry=False,
        )
    if exc.code == "SHIM_OVERLOADED":
        return LocalRuntimeUnavailable(
            "Your computer is busy, so a helper chat could not open in this "
            "chat's folder. Try again."
        )
    if exc.code == "MACHINE_REQUEST_TIMEOUT":
        return LocalRuntimeUnavailable(
            "Your computer did not answer in time, so a helper chat could not "
            "open in this chat's folder. Try again."
        )
    logger.warning("[LocalPC] Helper chat attach refused: %s", exc.code)
    return LocalRuntimeUnavailable(_APP_OUT_OF_DATE, retry=False)
