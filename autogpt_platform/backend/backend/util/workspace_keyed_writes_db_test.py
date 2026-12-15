"""A workspace file's record written and deleted twice, against Postgres,
through the database manager's own app and the retrying client Otto's
executor and the block executor use (`WorkspaceManager`).

The client sends a call again when its answer is lost. A file's record is
keyed by the file's id, minted before its blob is stored: a resend finds the
record its first send wrote and answers with it, so the write returns the file
and keeps its blob, rather than failing on its own record. A delete has no row
of its own to find: its resend finds the file already deleted, by its first
send, and answers with it, so the blob is deleted too, rather than answering
"not found" and leaving it. A first send that finds the file gone answers "not
found"."""

import asyncio
import hashlib
import uuid
from collections.abc import AsyncIterator
from typing import Any

import pytest
import pytest_asyncio

from backend.api.request_path.conftest import Account, Accounts
from backend.data import workspace as workspace_rows
from backend.data.checked_writes_test_support import (
    LosesTheFirstAnswer,
    as_attempt,
    database_manager,
    row_held,
)
from backend.data.db import prisma
from backend.data.db_manager import DatabaseManager
from backend.data.workspace import get_or_create_workspace
from backend.util import workspace as workspace_module
from backend.util.workspace import WorkspaceManager

pytestmark = pytest.mark.asyncio(loop_scope="session")

_CONTENT = b"notes"


@pytest_asyncio.fixture(loop_scope="session")
async def accounts() -> AsyncIterator[Accounts]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    made = Accounts()
    try:
        yield made
    finally:
        try:
            await made.clean_up()
        finally:
            if connected_here:
                await prisma.disconnect()


class _Storage:
    """Blob storage that keeps what was stored and deleted."""

    def __init__(self) -> None:
        self.stored: list[str] = []
        self.deleted: list[str] = []

    async def store(self, *, workspace_id: str, file_id: str, filename: str, **_: Any):
        path = f"{workspace_id}/{file_id}/{filename}"
        self.stored.append(path)
        return path

    async def delete(self, storage_path: str) -> None:
        self.deleted.append(storage_path)


@pytest.fixture
def storage(monkeypatch: pytest.MonkeyPatch) -> _Storage:
    made = _Storage()

    async def the_storage(**_: Any) -> _Storage:
        return made

    monkeypatch.setattr(workspace_module, "get_workspace_storage", the_storage)
    return made


def _manager(account: Account, workspace_id: str) -> WorkspaceManager:
    return WorkspaceManager(
        account.user_id,
        workspace_id,
        organization_id=account.org_id,
        team_id=account.team_id,
        access="create",
    )


async def _files(workspace_id: str) -> list[tuple[str, bool]]:
    rows = await prisma.userworkspacefile.find_many(where={"workspaceId": workspace_id})
    return [(row.id, row.isDeleted) for row in rows]


async def _file(account: Account, workspace_id: str) -> tuple[str, str]:
    """A file in *account*'s workspace: its id and its blob's path."""
    file_id = str(uuid.uuid4())
    blob = f"{workspace_id}/{file_id}/notes.txt"
    await workspace_rows.create_workspace_file(
        workspace_id=workspace_id,
        file_id=file_id,
        name="notes.txt",
        path="/notes.txt",
        storage_path=blob,
        mime_type="text/plain",
        size_bytes=len(_CONTENT),
        organization_id=account.org_id,
        team_id=account.team_id,
    )
    return file_id, blob


async def test_a_write_whose_record_answer_is_lost_records_it_once(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch, storage: _Storage
):
    """The record is written and its answer lost on the way back; the
    resend, under the file's id, finds it: the write returns the file, one
    record, and its blob kept."""
    me = await accounts.personal()
    workspace = await get_or_create_workspace(me.user_id)
    transport = LosesTheFirstAnswer(
        DatabaseManager().build_fastapi_app(), "create_workspace_file"
    )

    async with database_manager(monkeypatch, transport) as (client, _):
        monkeypatch.setattr(workspace_module, "workspace_db", lambda: client)
        monkeypatch.setattr(workspace_module, "credit_db", lambda: client)
        written = await _manager(me, workspace.id).write_file(
            _CONTENT,
            "notes.txt",
            scanned_checksums=[hashlib.sha256(_CONTENT).hexdigest()],
        )

    assert {
        "lost": transport.lost,
        "attempts": transport.attempts,
        "files": await _files(workspace.id),
        "blobs deleted": storage.deleted,
    } == {
        "lost": ["create_workspace_file"],
        "attempts": ["1", "2"],
        "files": [(written.id, False)],
        "blobs deleted": [],
    }


async def test_two_sends_of_one_record_at_once_record_it_once(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """Both sends look the file's id up before either has recorded it, and
    both wait at their insert, behind the workspace's row held here: the
    second is refused once the first commits, and answers with its record."""
    me = await accounts.personal()
    workspace = await get_or_create_workspace(me.user_id)
    file_id = str(uuid.uuid4())

    async def send(client: Any) -> Any:
        return await client.create_workspace_file(
            workspace_id=workspace.id,
            file_id=file_id,
            name="notes.txt",
            path="/notes.txt",
            storage_path=f"{workspace.id}/{file_id}/notes.txt",
            mime_type="text/plain",
            size_bytes=len(_CONTENT),
            organization_id=me.org_id,
            team_id=me.team_id,
        )

    async with database_manager(monkeypatch) as (client, _):
        async with row_held("UserWorkspace", workspace.id) as held:
            sends = asyncio.gather(send(client), send(client))
            try:
                await held.let_go(2)
            finally:
                answers = await sends

    assert {
        "answered": [file.id for file in answers],
        "files": await _files(workspace.id),
    } == {"answered": [file_id, file_id], "files": [(file_id, False)]}


async def test_a_delete_whose_answer_is_lost_still_deletes_the_blob(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch, storage: _Storage
):
    """The record is deleted and the answer lost; the resend finds the file
    already deleted, by its first send, and answers with it: the delete
    succeeds and the blob goes too."""
    me = await accounts.personal()
    workspace = await get_or_create_workspace(me.user_id)
    file_id, blob = await _file(me, workspace.id)
    transport = LosesTheFirstAnswer(
        DatabaseManager().build_fastapi_app(), "soft_delete_workspace_file"
    )

    async with database_manager(monkeypatch, transport) as (client, _):
        monkeypatch.setattr(workspace_module, "workspace_db", lambda: client)
        monkeypatch.setattr(workspace_module, "credit_db", lambda: client)
        deleted = await _manager(me, workspace.id).delete_file(file_id)

    assert {
        "lost": transport.lost,
        "attempts": transport.attempts,
        "deleted": deleted,
        "files": await _files(workspace.id),
        "blobs deleted": storage.deleted,
    } == {
        "lost": ["soft_delete_workspace_file"],
        "attempts": ["1", "2"],
        "deleted": True,
        "files": [(file_id, True)],
        "blobs deleted": [blob],
    }


async def test_a_first_send_that_finds_the_file_gone_answers_not_found(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """Two deletes, each answered: the second, a first send of its own,
    finds no file and answers not found."""
    me = await accounts.personal()
    workspace = await get_or_create_workspace(me.user_id)
    file_id, _ = await _file(me, workspace.id)

    async with database_manager(monkeypatch) as (client, _):
        answers = [
            await client.soft_delete_workspace_file(
                file_id,
                workspace.id,
                organization_id=me.org_id,
                team_id=me.team_id,
            )
            for _ in range(2)
        ]

    assert [file.id if file else None for file in answers] == [file_id, None]


async def test_two_deletes_of_one_file_at_once_both_succeed(
    accounts: Accounts,
):
    """A delete and its resend at once: both find the file live before either
    deletes it, since the row held here holds back only their updates, so
    both delete it and both answer with the file. A resend that finds the
    file already gone is the lost-answer test's, above."""
    me = await accounts.personal()
    workspace = await get_or_create_workspace(me.user_id)
    file_id, _ = await _file(me, workspace.id)

    def send() -> Any:
        return workspace_rows.soft_delete_workspace_file(
            file_id, workspace.id, me.org_id, me.team_id
        )

    sends: list[asyncio.Task[Any]] = []
    try:
        async with row_held("UserWorkspaceFile", file_id) as held:
            sends.append(as_attempt(1, send()))
            await held.waiting(1)
            sends.append(as_attempt(2, send()))
            await held.let_go(2)
    finally:
        # Let go before either is awaited: a send waits on the row.
        answers = await asyncio.gather(*sends, return_exceptions=True)

    assert {
        "answered": [getattr(file, "id", repr(file)) for file in answers],
        "files": await _files(workspace.id),
    } == {"answered": [file_id, file_id], "files": [(file_id, True)]}
