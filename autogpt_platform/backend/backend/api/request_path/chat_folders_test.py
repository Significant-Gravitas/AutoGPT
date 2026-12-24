"""A chat's folder on the executors goes with the chat, however the chat went:
the chat routes and the database are real."""

import asyncio
import uuid
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

from backend.api.request_path.conftest import Accounts
from backend.copilot import db as chat_db
from backend.copilot import transports
from backend.copilot.context import encode_cwd_for_cli
from backend.copilot.executor import chat_folder_sweep
from backend.copilot.tools.sandbox import make_session_path
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")

SESSIONS = "/api/chat/sessions"


async def test_a_chats_folder_goes_with_it(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(transports, "is_deployment_chat_available", lambda: True)
    person, other = await accounts.personal(), await accounts.personal()
    folders: dict[str, Path] = {}
    for name, owner in (("deleted", person), ("erased", other), ("kept", person)):
        chat_id = str(uuid.uuid4())
        made = await api.post(
            SESSIONS, json={"session_id": chat_id}, headers=owner.headers()
        )
        assert made.status_code == 200, made.text
        encoded = encode_cwd_for_cli(make_session_path(chat_id))
        folders[name] = tmp_path / "projects" / encoded
        folders[name].mkdir(parents=True)
        if name == "deleted":
            gone = await api.delete(f"{SESSIONS}/{chat_id}", headers=owner.headers())
            assert gone.status_code == 204, gone.text
        elif name == "erased":
            # As an erasure does, which deletes the rows and calls no route.
            await prisma.chatsession.delete_many(where={"id": chat_id})

    loop = asyncio.get_running_loop()

    def existing_chat_ids(chat_ids: list[str]) -> list[str]:
        asked = asyncio.run_coroutine_threadsafe(
            chat_db.existing_chat_ids(chat_ids), loop
        )
        try:
            return asked.result(timeout=30)
        finally:
            asked.cancel()

    monkeypatch.setattr(
        chat_folder_sweep,
        "get_database_manager_client",
        lambda should_retry: MagicMock(existing_chat_ids=existing_chat_ids),
    )
    await asyncio.to_thread(chat_folder_sweep.remove_folders_of_gone_chats, list)

    assert {name for name, folder in folders.items() if folder.exists()} == {"kept"}
