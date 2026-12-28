"""A chat's stored session file goes with the chat: the delete route, the
database, the database service the sweep asks and the file storage are real."""

import asyncio
import uuid
from collections.abc import AsyncIterator, Coroutine
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio

from backend.api.request_path.conftest import Account, Accounts
from backend.copilot import model, transcript, transports
from backend.copilot.session_file_sweep import sweep_session_files
from backend.copilot.session_file_sweep_test import BUCKET, FakeBucket
from backend.copilot.transcript import upload_transcript
from backend.data.db import prisma
from backend.util import clients
from backend.util.background import spawn_background_task
from backend.util.settings import Config
from backend.util.workspace_storage_local import LocalWorkspaceStorage

pytestmark = pytest.mark.asyncio(loop_scope="session")

SESSIONS = "/api/chat/sessions"


@pytest_asyncio.fixture(loop_scope="session")
async def cleanups(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[dict[str, asyncio.Task]]:
    """What deleting a chat leaves to the background, by name. All of it ends
    before `accounts` cleans up and disconnects the database."""
    spawned: dict[str, asyncio.Task] = {}

    def spawn(coro: Coroutine, *, name: str) -> asyncio.Task:
        spawned[name] = spawn_background_task(coro, name=name)
        return spawned[name]

    monkeypatch.setattr(model, "spawn_background_task", spawn)
    try:
        yield spawned
    finally:
        if spawned:
            _, left = await asyncio.wait(spawned.values(), timeout=30)
            for task in left:
                task.cancel()
            await asyncio.gather(*left, return_exceptions=True)


@pytest.fixture(autouse=True)
def storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LocalWorkspaceStorage:
    monkeypatch.setattr(transports, "is_deployment_chat_available", lambda: True)
    local = LocalWorkspaceStorage(str(tmp_path))
    stored = AsyncMock(return_value=local)
    monkeypatch.setattr(transcript, "get_workspace_storage", stored)
    return local


async def test_deleting_a_chat_deletes_its_session_file_and_no_other(
    api: httpx.AsyncClient,
    accounts: Accounts,
    tmp_path: Path,
    cleanups: dict[str, asyncio.Task],
) -> None:
    person = await accounts.personal()
    deleted, kept = await _chat(api, person), await _chat(api, person)
    for chat_id in (deleted, kept):
        await upload_transcript(person.user_id, chat_id, b"{}\n", message_count=2)
    assert len(_files(tmp_path, deleted)) == len(_files(tmp_path, kept)) == 2

    gone = await api.delete(f"{SESSIONS}/{deleted}", headers=person.headers())

    assert gone.status_code == 204, gone.text
    await _file_deletion_done(cleanups, deleted)
    assert _files(tmp_path, deleted) == []
    assert len(_files(tmp_path, kept)) == 2


async def test_a_chat_is_deleted_though_storage_fails(
    api: httpx.AsyncClient,
    accounts: Accounts,
    storage: LocalWorkspaceStorage,
    cleanups: dict[str, asyncio.Task],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    person = await accounts.personal()
    chat_id = await _chat(api, person)
    failing = AsyncMock(side_effect=ConnectionError("storage is away"))
    monkeypatch.setattr(storage, "delete", failing)

    gone = await api.delete(f"{SESSIONS}/{chat_id}", headers=person.headers())

    assert gone.status_code == 204, gone.text
    await _file_deletion_done(cleanups, chat_id)
    failing.assert_awaited()
    assert await prisma.chatsession.find_unique(where={"id": chat_id}) is None


async def test_the_sweep_deletes_what_the_delete_missed(
    api: httpx.AsyncClient,
    accounts: Accounts,
    database_service: None,
    cleanups: dict[str, asyncio.Task],
) -> None:
    """Such as the file a stopped turn uploaded after the delete."""
    person = await accounts.personal()
    deleted, kept = await _chat(api, person), await _chat(api, person)
    gone = await api.delete(f"{SESSIONS}/{deleted}", headers=person.headers())
    assert gone.status_code == 204, gone.text
    await _file_deletion_done(cleanups, deleted)
    old = (datetime.now(UTC) - timedelta(days=2)).isoformat()
    folder = f"workspaces/cli-sessions/{uuid.uuid4()}"
    bucket = FakeBucket({f"{folder}/{c}.jsonl": old for c in (deleted, kept)})
    # Set after it is made: a local .env goes before what is passed in.
    config = Config()
    config.copilot_session_file_sweep = "on"
    config.private_user_data_bucket = BUCKET
    config.sentry_environment = ""
    config.platform_base_url = config.frontend_base_url = ""

    clients.get_database_manager_async_client.clear_cache()
    try:
        report = await sweep_session_files(config, client=bucket)
    finally:
        await clients.get_database_manager_async_client(should_retry=False).aclose()
        clients.get_database_manager_async_client.clear_cache()

    assert not report.stopped
    assert bucket.deleted == [f"{folder}/{deleted}.jsonl"]


async def _chat(api: httpx.AsyncClient, person: Account) -> str:
    chat_id = str(uuid.uuid4())
    made = await api.post(
        SESSIONS, json={"session_id": chat_id}, headers=person.headers()
    )
    assert made.status_code == 200, made.text
    return chat_id


def _files(folder: Path, chat_id: str) -> list[Path]:
    return [path for path in folder.rglob(f"{chat_id}*") if path.is_file()]


async def _file_deletion_done(cleanups: dict[str, asyncio.Task], chat_id: str) -> None:
    """It runs after the answer. Fails if the delete never started it."""
    await asyncio.wait_for(
        cleanups[f"chat-session-file-delete-{chat_id[:12]}"], timeout=30
    )
