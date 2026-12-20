"""A workspace write checked where it writes, against Postgres, through the
database manager's own app and the retrying client Otto's executor and the
block executor use (`WorkspaceManager._run_scoped`):
- a member removed once the file is uploaded is refused at its record, and
  the upload is deleted; in a process with its own database connection, by
  the file row's trigger, answered as the guard's refusal is;
- a write cancelled while its record is being written keeps its blob, since
  the database manager commits the record all the same: a file's or a
  skill's;
- a team member who is no admin deletes their own file through Otto, until
  they are removed."""

import asyncio
import hashlib
import json
from collections.abc import AsyncIterator
from contextvars import copy_context
from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio

from backend.api.features.orgs.db import start_org_member_removal
from backend.api.request_path.conftest import Accounts
from backend.copilot.model import create_chat_session
from backend.copilot.tools.workspace_files import DeleteWorkspaceFileTool
from backend.data import workspace as workspace_rows
from backend.data.acting_for import forget_acting_for
from backend.data.checked_writes_test_support import database_manager
from backend.data.db import prisma
from backend.data.db_accessors import LiveResourceAccessGuard, LiveResourceAccessRevoked
from backend.data.db_manager import DatabaseManager
from backend.data.scoped_writes_test import AnotherProcess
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
    """Blob storage that removes the member once their upload is stored:
    after the upload, before the record."""

    def __init__(self, user_id: str, org_id: str) -> None:
        self._member = (user_id, org_id)
        self.stored: list[str] = []
        self.deleted: list[str] = []

    async def store(self, *, workspace_id: str, file_id: str, filename: str, **_: Any):
        user_id, org_id = self._member
        await prisma.orgmember.update(
            where={"orgId_userId": {"orgId": org_id, "userId": user_id}},
            data={"status": "REMOVED"},
        )
        path = f"{workspace_id}/{file_id}/{filename}"
        self.stored.append(path)
        return path

    async def delete(self, storage_path: str) -> None:
        self.deleted.append(storage_path)


async def test_a_member_removed_after_the_upload_is_refused_at_the_record(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """The removal lands once the blob is uploaded and before its record:
    the database manager refuses the record, in the call that writes it, and
    the blob is deleted. No row is left, and nothing waited on a lock."""
    owner, member = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(member, org_id, team_id)
    workspace = await get_or_create_workspace(member.user_id)
    storage = _Storage(member.user_id, org_id)

    async def the_storage(**_: Any) -> _Storage:
        return storage

    monkeypatch.setattr(workspace_module, "get_workspace_storage", the_storage)
    # The record's own check refuses it here, not the guard's next look.
    monkeypatch.setattr(LiveResourceAccessGuard, "check_interval", 600.0)

    async with database_manager(monkeypatch) as (client, transport):
        monkeypatch.setattr(workspace_module, "workspace_db", lambda: client)
        monkeypatch.setattr(workspace_module, "credit_db", lambda: client)
        manager = WorkspaceManager(
            member.user_id,
            workspace.id,
            organization_id=org_id,
            team_id=team_id,
            access="create",
        )
        with pytest.raises(LiveResourceAccessRevoked):
            await manager.write_file(
                _CONTENT,
                "notes.txt",
                scanned_checksums=[hashlib.sha256(_CONTENT).hexdigest()],
            )

    rows = await prisma.userworkspacefile.find_many(where={"workspaceId": workspace.id})
    assert {
        "rows": rows,
        "blobs deleted": storage.deleted,
        "refused at the record": 403 in transport.statuses,
    } == {
        "rows": [],
        "blobs deleted": storage.stored,
        "refused at the record": True,
    }


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="The file row's own trigger refuses the record once data step 4 adds "
    "enforce_workspace_artifact_scope (data_steps/20261219160000_data_step_4).",
)
async def test_in_process_a_member_removed_after_the_upload_is_refused_by_the_row(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """The same removal in a process with its own database connection, as
    the API's: nothing there reads whom the write acts for, and the file
    row's own trigger refuses the record. That refusal is answered as the
    guard's is (`LiveResourceAccessRevoked`), not as a database error; the
    blob is deleted and no row is left."""
    owner, member = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(member, org_id, team_id)
    workspace = await get_or_create_workspace(member.user_id)
    storage = _Storage(member.user_id, org_id)

    async def the_storage(**_: Any) -> _Storage:
        return storage

    monkeypatch.setattr(workspace_module, "get_workspace_storage", the_storage)
    monkeypatch.setattr(LiveResourceAccessGuard, "check_interval", 600.0)
    manager = WorkspaceManager(
        member.user_id,
        workspace.id,
        organization_id=org_id,
        team_id=team_id,
        access="create",
    )

    with pytest.raises(LiveResourceAccessRevoked) as refused:
        await manager.write_file(
            _CONTENT,
            "notes.txt",
            scanned_checksums=[hashlib.sha256(_CONTENT).hexdigest()],
        )

    rows = await prisma.userworkspacefile.find_many(where={"workspaceId": workspace.id})
    assert {
        "refused by the row's trigger": "lacks live organization access"
        in str(refused.value.__cause__),
        "rows": rows,
        "blobs deleted": storage.deleted,
    } == {
        "refused by the row's trigger": True,
        "rows": [],
        "blobs deleted": storage.stored,
    }


class _Blobs:
    """Blob storage that keeps what it is given, and what it was asked to
    delete."""

    def __init__(self) -> None:
        self.stored: list[str] = []
        self.deleted: list[str] = []

    async def store(self, *, workspace_id: str, file_id: str, filename: str, **_: Any):
        path = f"{workspace_id}/{file_id}/{filename}"
        self.stored.append(path)
        return path

    async def delete(self, storage_path: str) -> None:
        self.deleted.append(storage_path)


class _ServerKeepsGoing(AnotherProcess):
    """`AnotherProcess`, except that a call its client gives up on runs on
    in the server, as it would in another process: each handler is a task of
    its own, shielded from the client's cancel, and kept in ``handlers`` for
    the test to await."""

    def __init__(self, app) -> None:
        super().__init__(app)
        self.handlers: list[asyncio.Task[None]] = []

        async def apart(scope, receive, send) -> None:
            context = copy_context()
            context.run(forget_acting_for)
            handler = asyncio.create_task(app(scope, receive, send), context=context)
            self.handlers.append(handler)
            await asyncio.shield(handler)

        self.inner = httpx.ASGITransport(app=apart, raise_app_exceptions=False)


async def _until_the_lock_is_awaited(key: str) -> bool:
    """Whether a session comes to wait for the advisory lock *key* names
    within 10 s, read live from `pg_locks`, where a 64-bit key is split in
    two: ``classid`` its high half, ``objid`` its low one."""
    try:
        async with asyncio.timeout(10):
            while True:
                (row,) = await prisma.query_raw(
                    "SELECT count(*)::int AS n FROM pg_locks "
                    "WHERE locktype = 'advisory' AND NOT granted "
                    "AND objsubid = 1 "
                    "AND ((classid::bigint << 32) | objid::bigint) "
                    "= hashtextextended($1, 0)",
                    key,
                )
                if row["n"]:
                    return True
                await asyncio.sleep(0.05)
    except TimeoutError:
        return False


@pytest.mark.parametrize(
    "path, lock",
    [
        (None, "workspace-storage:{workspace}"),
        ("/skills/notes/SKILL.md", "skill-capacity:{workspace}:/skills"),
    ],
    ids=["a file", "a skill"],
)
async def test_a_write_cancelled_while_its_record_is_written_keeps_its_blob(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch, path: str | None, lock: str
):
    """The record's call is under way, its handler waiting on a lock it
    takes, when the write is cancelled, as its guard stops one: a file's
    call on the workspace's storage lock, a skill's publication on the
    skill folder's. The database manager's handler carries on and commits
    the row, as it would in its own process, so the blob stays: the row
    names a blob that exists."""
    owner, member = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(member, org_id, team_id)
    workspace = await get_or_create_workspace(member.user_id)
    blobs = _Blobs()

    async def the_storage(**_: Any) -> _Blobs:
        return blobs

    monkeypatch.setattr(workspace_module, "get_workspace_storage", the_storage)
    # A quota, so the record's call takes the workspace's storage lock.
    monkeypatch.setattr(
        workspace_module,
        "get_workspace_storage_limit_bytes",
        AsyncMock(return_value=10_000_000),
    )
    monkeypatch.setattr(LiveResourceAccessGuard, "check_interval", 600.0)
    holding, release = asyncio.Event(), asyncio.Event()
    key = lock.format(workspace=workspace.id)

    async def hold_the_lock() -> None:
        async with prisma.tx() as tx:
            await tx.execute_raw(
                "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))", key
            )
            holding.set()
            await release.wait()

    transport = _ServerKeepsGoing(DatabaseManager().build_fastapi_app())
    holder = asyncio.create_task(hold_the_lock())
    write: asyncio.Task[Any] | None = None
    try:
        async with database_manager(monkeypatch, transport) as (client, _):
            monkeypatch.setattr(workspace_module, "workspace_db", lambda: client)
            monkeypatch.setattr(workspace_module, "workspace_skill_db", lambda: client)
            monkeypatch.setattr(workspace_module, "credit_db", lambda: client)
            manager = WorkspaceManager(
                member.user_id,
                workspace.id,
                organization_id=org_id,
                team_id=team_id,
                access="create",
            )
            async with asyncio.timeout(10):
                await holding.wait()
            write = asyncio.create_task(
                manager.write_file(
                    _CONTENT,
                    "SKILL.md" if path else "notes.txt",
                    path=path,
                    scanned_checksums=[hashlib.sha256(_CONTENT).hexdigest()],
                )
            )
            waited = await _until_the_lock_is_awaited(key)
            write.cancel()
            await asyncio.gather(write, return_exceptions=True)
            # Let the handler have its lock, and the row land.
            release.set()
            async with asyncio.timeout(10):
                await holder
                await asyncio.gather(*transport.handlers, return_exceptions=True)
    finally:
        release.set()
        started = [task for task in (holder, write) if task is not None]
        for task in started:
            task.cancel()
        await asyncio.gather(*started, return_exceptions=True)
    rows = await prisma.userworkspacefile.find_many(
        where={"workspaceId": workspace.id, "isDeleted": False}
    )

    assert {
        "handler waited on the lock": waited,
        "live rows": [row.storagePath for row in rows],
        "blobs deleted": blobs.deleted,
    } == {
        "handler waited on the lock": True,
        "live rows": blobs.stored,
        "blobs deleted": [],
    }


async def test_a_team_member_deletes_their_file_through_otto_until_removed(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """A team member who is no admin deletes a file of theirs through Otto's
    delete tool: the delete is checked for create, as every other write, and
    lands. Once they are removed, the same delete is refused, and the file
    stays."""
    owner, member = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(member, org_id, team_id)
    workspace = await get_or_create_workspace(member.user_id)
    session = await create_chat_session(
        member.user_id, dry_run=False, organization_id=org_id, team_id=team_id
    )
    blobs = _Blobs()

    async def a_file(name: str) -> str:
        made = await workspace_rows.create_workspace_file(
            workspace_id=workspace.id,
            file_id=str(uuid4()),
            name=name,
            path=f"/sessions/{session.session_id}/{name}",
            storage_path=f"blobs/{name}",
            mime_type="text/plain",
            size_bytes=len(_CONTENT),
            organization_id=org_id,
            team_id=team_id,
            session_id=session.session_id,
        )
        return made.id

    first, second = await a_file("first.txt"), await a_file("second.txt")

    async def the_storage(**_: Any) -> _Blobs:
        return blobs

    monkeypatch.setattr(workspace_module, "get_workspace_storage", the_storage)
    monkeypatch.setattr(
        "backend.api.features.workspace.embeddings.delete_workspace_file_embedding",
        AsyncMock(),
    )
    tool = DeleteWorkspaceFileTool()

    async with database_manager(monkeypatch) as (client, _):
        monkeypatch.setattr(workspace_module, "workspace_db", lambda: client)
        monkeypatch.setattr(workspace_module, "credit_db", lambda: client)
        deleted = await tool.execute(member.user_id, session, "call-1", file_id=first)
        await start_org_member_removal(org_id, member.user_id, owner.user_id)
        refused = await tool.execute(member.user_id, session, "call-2", file_id=second)
    rows = {
        row.id: row.isDeleted
        for row in await prisma.userworkspacefile.find_many(
            where={"id": {"in": [first, second]}}
        )
    }

    assert {
        "deleted": (deleted.success, json.loads(deleted.output).get("file_id")),
        "refused": refused.success,
        "rows deleted": rows,
        "blobs deleted": blobs.deleted,
    } == {
        "deleted": (True, first),
        "refused": False,
        "rows deleted": {first: True, second: False},
        "blobs deleted": ["blobs/first.txt"],
    }
