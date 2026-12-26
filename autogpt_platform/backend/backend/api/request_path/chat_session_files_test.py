"""A chat's stored session file goes with the chat: the delete route, the
database, the database service the sweep asks and the file storage are real."""

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

from backend.api.request_path.conftest import Account, Accounts
from backend.copilot import transcript, transports
from backend.copilot.session_file_sweep import sweep_session_files
from backend.copilot.session_file_sweep_test import BUCKET, FakeBucket
from backend.copilot.transcript import upload_transcript
from backend.data.db import prisma
from backend.util import clients
from backend.util.settings import Config
from backend.util.workspace_storage_local import LocalWorkspaceStorage

pytestmark = pytest.mark.asyncio(loop_scope="session")

SESSIONS = "/api/chat/sessions"


@pytest.fixture(autouse=True)
def storage(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> LocalWorkspaceStorage:
    monkeypatch.setattr(transports, "is_deployment_chat_available", lambda: True)
    local = LocalWorkspaceStorage(str(tmp_path))
    stored = AsyncMock(return_value=local)
    monkeypatch.setattr(transcript, "get_workspace_storage", stored)
    return local


async def test_deleting_a_chat_deletes_its_session_file_and_no_other(
    api: httpx.AsyncClient, accounts: Accounts, tmp_path: Path
) -> None:
    person = await accounts.personal()
    deleted, kept = await _chat(api, person), await _chat(api, person)
    for chat_id in (deleted, kept):
        await upload_transcript(person.user_id, chat_id, b"{}\n", message_count=2)
    assert len(_files(tmp_path, deleted)) == len(_files(tmp_path, kept)) == 2

    gone = await api.delete(f"{SESSIONS}/{deleted}", headers=person.headers())

    assert gone.status_code == 204, gone.text
    await _file_deletion_done(deleted)
    assert _files(tmp_path, deleted) == []
    assert len(_files(tmp_path, kept)) == 2


async def test_a_chat_is_deleted_though_storage_fails(
    api: httpx.AsyncClient,
    accounts: Accounts,
    storage: LocalWorkspaceStorage,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    person = await accounts.personal()
    chat_id = await _chat(api, person)
    failing = AsyncMock(side_effect=ConnectionError("storage is away"))
    monkeypatch.setattr(storage, "delete", failing)

    gone = await api.delete(f"{SESSIONS}/{chat_id}", headers=person.headers())

    assert gone.status_code == 204, gone.text
    await _file_deletion_done(chat_id)
    failing.assert_awaited()
    assert await prisma.chatsession.find_unique(where={"id": chat_id}) is None


async def test_the_sweep_deletes_what_the_delete_missed(
    api: httpx.AsyncClient, accounts: Accounts, database_service: None
) -> None:
    """Such as the file a stopped turn uploaded after the delete."""
    person = await accounts.personal()
    deleted, kept = await _chat(api, person), await _chat(api, person)
    gone = await api.delete(f"{SESSIONS}/{deleted}", headers=person.headers())
    assert gone.status_code == 204, gone.text
    await _file_deletion_done(deleted)
    old = (datetime.now(UTC) - timedelta(days=2)).isoformat()
    folder = f"workspaces/cli-sessions/{uuid.uuid4()}"
    bucket = FakeBucket({f"{folder}/{c}.jsonl": old for c in (deleted, kept)})
    config = Config(
        copilot_session_file_sweep="on",
        private_user_data_bucket=BUCKET,
        media_gcs_bucket_name=BUCKET,
        sentry_environment="",
        platform_base_url="",
        frontend_base_url="",
    )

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


async def _file_deletion_done(chat_id: str) -> None:
    """It runs after the answer."""
    name = f"chat-session-file-delete-{chat_id[:12]}"
    running = {task for task in asyncio.all_tasks() if task.get_name() == name}
    if running:
        _, left = await asyncio.wait(running, timeout=30)
        assert not left
