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
from collections.abc import Callable, Collection
from random import uniform
from time import sleep
from uuid import uuid4

from backend.copilot.transcript import (
    chat_of_project_dir,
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
# Like the mark of a renamed folder, no chat's folder has this in its name.
_SET_ASIDE_MARK = ".kept-"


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
                logger.info(f"Removed {removed} folders of chats that are gone")
        except MissingRouteError:
            logger.info("The database service is on an older release; no folder swept")
        except Exception as e:
            logger.warning(f"Chat folder sweep skipped: {type(e).__name__}: {e}")
        sleep(SWEEP_INTERVAL_SECONDS)


def remove_folders_of_gone_chats(running_chats: Callable[[], Collection[str]]) -> int:
    """Returns how many folders it removed."""
    remove_cleared_project_dirs()
    names = _folder_names()
    folders = {
        chat_id: _state_of(name)
        for name in names
        if (chat_id := chat_of_project_dir(name))
    }
    set_aside = {name: chat_id for name in names if (chat_id := _set_aside_for(name))}
    asked = folders.keys() | set(set_aside.values())
    gone = asked - _existing_chats(list(asked))
    # Asked after the database: a chat made since with the same id has its first
    # turn running by the time it has a folder.
    gone -= set(running_chats())
    removed = [
        _remove_folder(chat_id, folders[chat_id]) for chat_id in gone & folders.keys()
    ]
    # Nothing uses or replaces these, so they need no second look.
    removed += [
        _delete(os.path.join(projects_base(), name))
        for name, chat_id in set_aside.items()
        if chat_id in gone
    ]
    return sum(removed)


def _remove_folder(chat_id: str, seen: tuple[int, int] | None) -> bool:
    """Remove a chat's folder, unless it isn't the one that was *seen* any more."""
    name = f"{encoded_workspace_prefix()}{chat_id}"
    if _state_of(name) != seen:
        return False
    cleared = clear_project_dir(name, "of a chat that is gone")
    if not cleared:
        return False
    # Again, now that nothing can take its place any more: a new chat's folder
    # may have, right before the rename.
    if _state_of(os.path.basename(cleared)) != seen:
        _put_back(cleared, name)
        return False
    return _delete(cleared)


def _delete(path: str) -> bool:
    shutil.rmtree(path, ignore_errors=True)
    return not os.path.exists(path)


def _put_back(cleared: str, name: str) -> None:
    """Give a folder back to the chat that has the id now. If that chat has made
    another one by then, this one is set aside until the chat is gone too. If the
    disk refuses that, it stays as it was renamed, and the next sweep deletes it."""
    for given in (name, f"{name}{_SET_ASIDE_MARK}{uuid4().hex}"):
        try:
            os.rename(cleared, os.path.join(projects_base(), given))
        except OSError as e:
            logger.warning(f"Could not put {name} back: {type(e).__name__}")
        else:
            logger.info(f"Put back as {given}: another chat has the id now")
            return


def _set_aside_for(name: str) -> str | None:
    """The chat ``_put_back`` set this folder aside for, if it did."""
    chats_folder, mark, _ = name.partition(_SET_ASIDE_MARK)
    return chat_of_project_dir(chats_folder) if mark else None


def _folder_names() -> list[str]:
    try:
        return os.listdir(projects_base())
    except FileNotFoundError:
        return []


def _state_of(name: str) -> tuple[int, int] | None:
    """Differs once a folder is replaced, or a file or folder is added right in
    it. Not when one in it grows: only a turn writes there, and the sweep leaves
    out the chats with a turn running."""
    try:
        stat = os.lstat(os.path.join(projects_base(), name))
    except FileNotFoundError:
        return None
    return stat.st_ino, stat.st_mtime_ns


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
