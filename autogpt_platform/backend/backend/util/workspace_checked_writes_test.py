"""A workspace action runs under an access guard, holding no lock, and what it
writes is checked in the call that writes it (`WorkspaceManager._run_scoped`):
it acts for its person there (`backend.data.acting_for`), at the strictest of
what the write needs, the manager's own access and what its caller already
acts for in the same scope. A write stopped between its upload and its record
leaves no blob behind, and a refused delete leaves the file whole."""

import asyncio
import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, call, patch

import pytest
from prisma.errors import DataError

from backend.data.acting_for import (
    ACTING_FOR_HEADER,
    ActingFor,
    acting_for,
    acting_for_headers,
)
from backend.data.db_accessors import (
    LiveResourceAccessGuard,
    LiveResourceAccessRevoked,
)
from backend.data.scoped_writes import ScopedWriteRefused
from backend.data.workspace import WorkspaceFile
from backend.util import workspace as workspace_module
from backend.util.workspace import WorkspaceManager
from backend.util.workspace_test import _make_workspace_file, _unique_violation

_CONTENT = b"notes"
_SCANNED = [hashlib.sha256(_CONTENT).hexdigest()]
_BLOB = "ws-1/blob/notes.txt"
_EVERY_ACCESS = {"view", "create", "execute", "delete"}


class _DatabaseManager:
    """The workspace's database manager as its clients see it: a write on its
    list sent acting for a scope is refused once that scope's access isn't
    *granted* (`backend.data.scoped_writes.checked_in_call`); one sent with
    no scope lands. The guard's reads ask the same *granted*."""

    def __init__(self, granted: set[str]) -> None:
        self.granted = granted
        self.checked: list[str] = []
        self.written_as: list[ActingFor | None] = []
        self.rows: dict[str, WorkspaceFile] = {}
        self.get_workspace_total_size = AsyncMock(return_value=0)
        self.get_workspace_file_by_path = AsyncMock(return_value=None)

    async def has_live_resource_access(self, *scope: Any) -> bool:
        self.checked.append(scope[-1])
        return scope[-1] in self.granted

    def _check_the_write(self) -> None:
        sent = acting_for_headers().get(ACTING_FOR_HEADER)
        scope = None if sent is None else ActingFor.model_validate_json(sent)
        self.written_as.append(scope)
        if scope is not None and scope.access not in self.granted:
            raise ScopedWriteRefused("workspace_access_revoked")

    async def create_workspace_file(self, **row: Any) -> WorkspaceFile:
        self._check_the_write()
        file = _make_workspace_file(
            id=row["file_id"], path=row["path"], storage_path=row["storage_path"]
        )
        self.rows[file.id] = file
        return file

    async def get_workspace_file(self, file_id: str, *_args: Any, **_scope: Any):
        return self.rows.get(file_id)

    async def soft_delete_workspace_file(
        self, file_id: str, *_args: Any, **_scope: Any
    ) -> WorkspaceFile | None:
        self._check_the_write()
        return self.rows.pop(file_id, None)


@pytest.fixture
def storage() -> Iterator[AsyncMock]:
    storage = AsyncMock()
    storage.store.return_value = _BLOB
    with patch("backend.util.workspace.get_workspace_storage", return_value=storage):
        yield storage


@contextmanager
def _served(database: _DatabaseManager) -> Iterator[None]:
    with (
        patch("backend.util.workspace.workspace_db", return_value=database),
        patch("backend.util.workspace.credit_db", return_value=database),
        patch(
            "backend.util.workspace.get_workspace_storage_limit_bytes",
            AsyncMock(return_value=0),
        ),
        patch(
            "backend.api.features.workspace.embeddings.delete_workspace_file_embedding",
            AsyncMock(),
        ),
    ):
        yield


def _manager(access: Any = "execute") -> WorkspaceManager:
    return WorkspaceManager(
        "user-1", "ws-1", organization_id="org-1", team_id="team-1", access=access
    )


async def test_a_manager_made_to_view_writes_nothing_a_viewer_couldnt(storage):
    """A manager made for a view still writes as a writer. Its guard asks for
    view, as before; its write is checked for create, so someone who may
    only look is refused, and the blob already uploaded is deleted."""
    database = _DatabaseManager(granted={"view"})

    with _served(database):
        with pytest.raises(ScopedWriteRefused):
            await _manager("view").write_file(
                _CONTENT, "notes.txt", scanned_checksums=_SCANNED
            )

    assert {
        "guard asked": database.checked,
        "written as": [scope and scope.access for scope in database.written_as],
        "rows": database.rows,
        "blobs deleted": storage.delete.await_args_list,
    } == {
        "guard asked": ["view"],
        "written as": ["create"],
        "rows": {},
        "blobs deleted": [call(_BLOB)],
    }


@pytest.mark.parametrize(
    "outer, written_as",
    [
        (
            ("user-1", "org-1", "team-1", "delete"),
            ("user-1", "org-1", "team-1", "delete"),
        ),
        (
            ("user-2", "org-1", "team-1", "delete"),
            ("user-1", "org-1", "team-1", "create"),
        ),
    ],
    ids=["the caller's stricter scope kept", "another person's scope replaced"],
)
async def test_a_write_acts_for_no_less_than_its_caller_does_in_the_same_scope(
    storage, outer: tuple[Any, ...], written_as: tuple[str, ...]
):
    """Inside a caller that acts for the same person, org and team, at a
    stricter access, the write keeps that access. A scope for anyone else
    is replaced by the manager's own."""
    database = _DatabaseManager(granted=_EVERY_ACCESS)

    with _served(database), acting_for(*outer):
        await _manager().write_file(_CONTENT, "notes.txt", scanned_checksums=_SCANNED)

    [scope] = database.written_as
    assert scope is not None
    assert (
        scope.user_id,
        scope.organization_id,
        scope.team_id,
        scope.access,
    ) == written_as


async def test_a_write_cancelled_while_its_record_may_still_land_keeps_its_blob(
    storage,
):
    """Cancelled once its record's call is on its way: the database manager
    may still commit the record, so the blob stays rather than be deleted
    under a row that will name it."""
    database = _DatabaseManager(granted=_EVERY_ACCESS)
    sent, never = asyncio.Event(), asyncio.Event()

    async def held(**_row: Any) -> WorkspaceFile:
        sent.set()
        await never.wait()
        raise AssertionError("never answered")

    database.create_workspace_file = held  # type: ignore[method-assign]

    with _served(database):
        write = asyncio.create_task(
            _manager().write_file(_CONTENT, "notes.txt", scanned_checksums=_SCANNED)
        )
        try:
            async with asyncio.timeout(10):
                await sent.wait()
            write.cancel()
            with pytest.raises(asyncio.CancelledError):
                await write
        finally:
            write.cancel()
            await asyncio.gather(write, return_exceptions=True)

    storage.delete.assert_not_awaited()


async def test_a_write_cancelled_between_its_record_calls_deletes_the_blob(storage):
    """Its first record call was answered (another file holds the path) and
    the next one isn't sent yet when the write is cancelled: no record call
    of it can still land, so the blob is deleted."""
    database = _DatabaseManager(granted=_EVERY_ACCESS)
    reading, never = asyncio.Event(), asyncio.Event()
    looked_up = 0

    async def by_path(*_args: Any, **_kwargs: Any) -> WorkspaceFile | None:
        nonlocal looked_up
        looked_up += 1
        if looked_up == 1:
            return None  # Free when the write first looks.
        reading.set()
        await never.wait()
        raise AssertionError("never answered")

    async def taken(**_row: Any) -> WorkspaceFile:
        raise _unique_violation()

    database.get_workspace_file_by_path = by_path  # type: ignore[method-assign]
    database.create_workspace_file = taken  # type: ignore[method-assign]

    with _served(database):
        write = asyncio.create_task(
            _manager().write_file(
                _CONTENT, "notes.txt", overwrite=True, scanned_checksums=_SCANNED
            )
        )
        try:
            async with asyncio.timeout(10):
                await reading.wait()
            write.cancel()
            with pytest.raises(asyncio.CancelledError):
                await write
        finally:
            write.cancel()
            await asyncio.gather(write, return_exceptions=True)

    assert {"rows": database.rows, "blobs deleted": storage.delete.await_args_list} == {
        "rows": {},
        "blobs deleted": [call(_BLOB)],
    }


async def test_a_write_its_guard_stops_while_its_record_is_on_its_way_keeps_its_blob(
    storage, monkeypatch: pytest.MonkeyPatch
):
    """Access goes while the record is on its way: the guard's next look
    stops the write, and the blob stays, since the record may still land."""
    monkeypatch.setattr(LiveResourceAccessGuard, "check_interval", 0.01)
    database = _DatabaseManager(granted=_EVERY_ACCESS)
    sent, never = asyncio.Event(), asyncio.Event()

    async def held(**_row: Any) -> WorkspaceFile:
        sent.set()
        await never.wait()
        raise AssertionError("never answered")

    database.create_workspace_file = held  # type: ignore[method-assign]

    with _served(database):
        write = asyncio.create_task(
            _manager().write_file(_CONTENT, "notes.txt", scanned_checksums=_SCANNED)
        )
        try:
            async with asyncio.timeout(10):
                await sent.wait()
                database.granted = set()
                with pytest.raises(LiveResourceAccessRevoked):
                    await write
        finally:
            write.cancel()
            await asyncio.gather(write, return_exceptions=True)

    storage.delete.assert_not_awaited()


async def test_a_cancel_does_not_stop_the_cleanup_of_a_refused_write(storage):
    """The record is refused, and the write is cancelled while it deletes the
    blob: the blob is still deleted, since the cleanup is shielded."""
    database = _DatabaseManager(granted={"view"})
    deleting, release, deleted = (asyncio.Event() for _ in range(3))

    async def delete(storage_path: str) -> None:
        deleting.set()
        await release.wait()
        deleted.set()

    storage.delete.side_effect = delete

    with _served(database):
        write = asyncio.create_task(
            _manager("view").write_file(
                _CONTENT, "notes.txt", scanned_checksums=_SCANNED
            )
        )
        try:
            async with asyncio.timeout(10):
                await deleting.wait()
                write.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await write
                release.set()
                await deleted.wait()
        finally:
            release.set()
            write.cancel()
            await asyncio.gather(write, return_exceptions=True)

    storage.delete.assert_awaited_once_with(_BLOB)


async def test_a_write_whose_reply_was_lost_keeps_its_blob(storage):
    """The record landed and only its answer was lost: its row names the
    blob, so the blob stays, and the failure is raised."""
    database = _DatabaseManager(granted=_EVERY_ACCESS)
    written = database.create_workspace_file

    async def lost_reply(**row: Any) -> WorkspaceFile:
        await written(**row)
        raise ConnectionError("the reply was lost")

    database.create_workspace_file = lost_reply  # type: ignore[method-assign]

    with _served(database):
        with pytest.raises(ConnectionError):
            await _manager().write_file(
                _CONTENT, "notes.txt", scanned_checksums=_SCANNED
            )

    assert {
        "rows": len(database.rows),
        "blobs deleted": storage.delete.await_args_list,
    } == {"rows": 1, "blobs deleted": []}


async def test_a_manager_made_to_view_deletes_nothing(storage):
    """A delete is checked like any other write, for create, in the call that
    soft-deletes the row and before the blob is touched: from someone who
    may only look, it is refused, and the file is whole."""
    database = _DatabaseManager(granted={"view"})
    database.rows["file-1"] = _make_workspace_file(id="file-1", storage_path=_BLOB)

    with _served(database):
        with pytest.raises(ScopedWriteRefused):
            await _manager("view").delete_file("file-1")

    assert {
        "deleted as": [scope and scope.access for scope in database.written_as],
        "row kept": "file-1" in database.rows,
        "blobs deleted": storage.delete.await_args_list,
    } == {"deleted as": ["create"], "row kept": True, "blobs deleted": []}


async def test_a_delete_removes_the_blob_after_its_record(storage):
    database = _DatabaseManager(granted=_EVERY_ACCESS)
    database.rows["file-1"] = _make_workspace_file(id="file-1", storage_path=_BLOB)

    with _served(database):
        assert await _manager("create").delete_file("file-1") is True

    assert {
        "row kept": "file-1" in database.rows,
        "blobs deleted": storage.delete.await_args_list,
    } == {"row kept": False, "blobs deleted": [call(_BLOB)]}


def _query_failed(sqlstate: str, message: str) -> DataError:
    """What Prisma raises for a write Postgres refused, a trigger's refusal
    among them."""
    return DataError(
        {
            "user_facing_error": {
                "message": "Error occurred during query execution:\n"
                "ConnectorError(ConnectorError { user_facing_error: None, kind: "
                f'QueryError(PostgresError {{ code: "{sqlstate}", message: '
                f'"{message}", severity: "ERROR", detail: None, column: None, '
                "hint: None }), transient: false })"
            }
        }
    )


@pytest.mark.parametrize(
    "sqlstate, message, lost_access",
    [
        ("23514", "workspace artifact owner lacks live organization access", True),
        ("23514", "workspace artifact owner lacks live workspace access", True),
        ("23514", "new workspace artifacts require resolved scope", False),
        ("40P01", "deadlock detected", False),
    ],
    ids=["organization", "team", "another check", "another error"],
)
def test_only_the_rows_refusal_of_an_owner_who_lost_access_is_taken_as_one(
    sqlstate: str, message: str, lost_access: bool
):
    """The file row's trigger refusing an owner who lost the organization or
    team is answered as the guard's refusal is; any other database error,
    another of the trigger's checks among them, is raised as it is."""
    error = _query_failed(sqlstate, message)

    assert workspace_module._refused_for_lost_access(error) is lost_access
