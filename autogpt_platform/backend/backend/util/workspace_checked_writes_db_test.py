"""A workspace write checked where it writes, against Postgres, through the
database manager's own app and the retrying client Otto's executor and the
block executor use: a member removed once the file is uploaded is refused
at its record, and the upload is deleted (`WorkspaceManager._run_scoped`)."""

import hashlib
from collections.abc import AsyncIterator
from typing import Any

import pytest
import pytest_asyncio

from backend.api.request_path.conftest import Accounts
from backend.data.checked_writes_test_support import database_manager
from backend.data.db import prisma
from backend.data.db_accessors import LiveResourceAccessGuard, LiveResourceAccessRevoked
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
