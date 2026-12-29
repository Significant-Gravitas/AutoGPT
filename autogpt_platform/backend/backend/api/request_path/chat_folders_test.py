"""A chat's folder on the executors goes with the chat, however the chat went:
the chat routes, the database and the database service it asks are real."""

import asyncio
import uuid
from collections.abc import AsyncIterator
from pathlib import Path

import httpx
import pytest
import pytest_asyncio
import uvicorn

from backend.api.request_path.conftest import Accounts
from backend.copilot import transports
from backend.copilot.context import encode_cwd_for_cli
from backend.copilot.executor.chat_folder_sweep import remove_folders_of_gone_chats
from backend.copilot.tools.sandbox import make_session_path
from backend.data.db import prisma
from backend.data.db_manager import DatabaseManager
from backend.util import clients

pytestmark = pytest.mark.asyncio(loop_scope="session")

SESSIONS = "/api/chat/sessions"


@pytest_asyncio.fixture(loop_scope="session")
async def database_service(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[None]:
    """The database service's own app on a port of its own, in this process."""
    server = uvicorn.Server(
        uvicorn.Config(
            DatabaseManager().build_fastapi_app(),
            host="127.0.0.1",
            port=0,
            lifespan="off",
            log_config=None,
        )
    )
    serving = asyncio.create_task(server.serve())
    try:
        async with asyncio.timeout(30):
            while not server.started:
                await asyncio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        monkeypatch.setattr(DatabaseManager, "get_host", lambda: "127.0.0.1")
        monkeypatch.setattr(DatabaseManager, "get_port", lambda: port)
        yield
    finally:
        server.should_exit = True
        await asyncio.wait({serving}, timeout=30)


async def test_a_chats_folder_goes_with_it(
    api: httpx.AsyncClient,
    accounts: Accounts,
    database_service: None,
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

    assert await asyncio.to_thread(_sweep) == 2

    assert {name for name, folder in folders.items() if folder.exists()} == {"kept"}


def _sweep() -> int:
    """One sweep with a client of its own, made and closed in this thread."""
    clients.get_database_manager_client.clear_cache()
    try:
        return remove_folders_of_gone_chats(list)
    finally:
        clients.get_database_manager_client(should_retry=False).close()
        clients.get_database_manager_client.clear_cache()
