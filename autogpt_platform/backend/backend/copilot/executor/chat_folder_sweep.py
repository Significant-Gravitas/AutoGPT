"""Removes the folders of chats that are gone from this executor's disk.

The Claude CLI keeps a folder per chat (its transcript and tool results) on
every executor the chat had a turn on. A chat is deleted elsewhere, by its owner
or with its account, so each executor asks the database every few minutes which
of the chats it holds a folder for still exist, and removes the others'.

Without a complete answer it removes nothing.

It reads the folders from the disk rather than remember its own, because they can
outlive the process: the single-container image keeps them on its data volume.
So two backends that share a home folder but not a database need a different
``COPILOT_WORKSPACE_PREFIX`` each (see ``.env.default``); a sweep leaves folders
with another prefix alone.
"""

import logging
import os
import shutil
import threading
import uuid
from collections.abc import Callable, Collection
from random import uniform
from time import sleep

from backend.copilot.transcript import (
    clear_project_dir,
    encoded_workspace_prefix,
    projects_base,
    remove_cleared_project_dirs,
)
from backend.util.clients import get_database_manager_client
from backend.util.service import MissingRouteError

logger = logging.getLogger(__name__)

SWEEP_INTERVAL_SECONDS = 300
_IDS_PER_QUESTION = 500


def start_chat_folder_sweep(
    running_chats: Callable[[], Collection[str]],
) -> threading.Thread:
    """Sweep in a daemon thread until the process ends, so also while the last
    turns finish. *running_chats* names the chats with a turn here."""
    thread = threading.Thread(
        target=_sweep_regularly,
        args=(running_chats,),
        name="copilot-chat-folder-sweep",
        daemon=True,
    )
    thread.start()
    return thread


def _sweep_regularly(running_chats: Callable[[], Collection[str]]) -> None:
    # The executors of a deploy start together, and shouldn't all ask at once.
    sleep(uniform(0, SWEEP_INTERVAL_SECONDS))
    while True:
        try:
            removed = remove_folders_of_gone_chats(running_chats)
            if removed:
                logger.info(f"Removed the folders of {removed} chats that are gone")
        except MissingRouteError:
            logger.info("The database service is on an older release; no folder swept")
        except Exception as e:
            logger.warning(f"Chat folder sweep skipped: {type(e).__name__}: {e}")
        sleep(SWEEP_INTERVAL_SECONDS)


def remove_folders_of_gone_chats(running_chats: Callable[[], Collection[str]]) -> int:
    """Returns how many chats' folders it removed."""
    remove_cleared_project_dirs()
    folders = _chat_folders()
    gone = folders.keys() - _existing_chats(list(folders))
    # Asked after the database: a chat made since with the same id has its first
    # turn running by the time it has a folder.
    gone -= set(running_chats())
    removed = 0
    for chat_id in gone:
        name = f"{encoded_workspace_prefix()}{chat_id}"
        if _state_of(name) != folders[chat_id]:
            continue
        cleared = clear_project_dir(name, "of a chat that is gone")
        if not cleared:
            continue
        # Again, now that nothing can take its place any more: a new chat's folder
        # may have, right before the rename.
        if _state_of(os.path.basename(cleared)) != folders[chat_id]:
            logger.info(f"Put back {name}: another chat has the id now")
            os.rename(cleared, os.path.join(projects_base(), name))
            continue
        shutil.rmtree(cleared, ignore_errors=True)
        removed += 1
    return removed


def _chat_folders() -> dict[str, tuple[int, int] | None]:
    """The chats with a folder here, and the state each folder is in."""
    try:
        names = os.listdir(projects_base())
    except FileNotFoundError:
        return {}
    prefix = encoded_workspace_prefix()
    return {
        name.removeprefix(prefix): _state_of(name)
        for name in names
        if name.startswith(prefix) and _is_chat_id(name.removeprefix(prefix))
    }


def _state_of(name: str) -> tuple[int, int] | None:
    """Differs once a folder is replaced or something is added to it."""
    try:
        stat = os.lstat(os.path.join(projects_base(), name))
    except FileNotFoundError:
        return None
    return stat.st_ino, stat.st_mtime_ns


def _is_chat_id(text: str) -> bool:
    try:
        return str(uuid.UUID(text)) == text
    except ValueError:
        return False


def _existing_chats(chat_ids: list[str]) -> set[str]:
    # One attempt a question: a retry would wait minutes for an older service
    # to be replaced, and the next sweep asks again anyway.
    client = get_database_manager_client(should_retry=False)
    return {
        chat_id
        for start in range(0, len(chat_ids), _IDS_PER_QUESTION)
        for chat_id in client.existing_chat_ids(
            chat_ids[start : start + _IDS_PER_QUESTION]
        )
    }
