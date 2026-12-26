"""A workflow save, checked in its call, against Postgres, through the
database manager's own app and the retrying client its callers use
(`backend.data.scoped_writes`).

A save of a new version (`update_graph_in_library`) takes the workflow's
attachment barrier inside its check. Where the check holds the scope's locks,
that barrier borrows the check's transaction only for its lock
(`backend.data.tenancy.Borrow`); where the check takes none, in the caller's
own personal scope, the barrier opens a transaction of its own for it. Either
way the version and the library entry commit on their own connections, so a
save whose transaction outlives its bound has been made when ending that
transaction fails, and is answered once, as a spend is
(`checked_spend_db_test.py`).
"""

from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

from backend.api.features.library import _schedule_info
from backend.api.features.library import db as library_db
from backend.api.request_path.conftest import Accounts
from backend.data import graph as graph_db
from backend.data import tenancy
from backend.data.acting_for import acting_for
from backend.data.checked_writes_test_support import (
    SHORT_BOUND,
    calls,
    database_manager,
    open_transaction,
    until_it_has_ended,
)
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")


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


async def _a_saver(accounts: Accounts, where: str) -> tuple[str, str, str]:
    """Who saves, and the organization and team they save in: a member of a
    team org, whose check holds the scope's locks in a bounded transaction, or
    a personal org's owner in their own personal scope, whose check takes no
    lock and opens no transaction."""
    owner = await accounts.personal()
    if where == "in their own personal scope":
        return owner.user_id, owner.org_id, owner.team_id
    member = await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(member, org_id, team_id)
    return member.user_id, org_id, team_id


@pytest.mark.parametrize("where", ["in a team org", "in their own personal scope"])
async def test_a_save_whose_transaction_outlives_its_bound_makes_one_version(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch, where: str
):
    """Someone saves a new version of their workflow through the database
    manager. The transaction its attachment lock is taken in is bounded: the
    check's, borrowed for the lock, in a team org; the attachment barrier's
    own in a personal scope. The version and the library entry commit, then
    the save runs on until the engine has ended that transaction for
    outliving its bound, so ending it fails. The call answers with the new
    version all the same and isn't sent again: one version is made, and the
    overrun is counted. Answered as an error, the call would be sent again,
    and each attempt would make another version."""
    # A library entry's read asks the scheduler for its schedules; there are none.
    scheduler = SimpleNamespace(
        get_graph_execution_schedules=AsyncMock(return_value=[])
    )
    monkeypatch.setattr(_schedule_info, "get_scheduler_client", lambda: scheduler)
    user_id, org_id, team_id = await _a_saver(accounts, where)
    workflow, _ = await library_db.create_graph_in_library(
        graph_db.Graph(name="Saved", description=""),
        user_id,
        organization_id=org_id,
        team_id=team_id,
    )
    monkeypatch.setattr(tenancy, "TRANSACTION_TIMEOUT", SHORT_BOUND)
    save = library_db._update_graph_in_library_locked

    async def save_then_outlive_the_bound(*args: Any, **kwargs: Any) -> Any:
        started = await open_transaction()
        saved = await save(*args, **kwargs)
        await until_it_has_ended(started)
        return saved

    monkeypatch.setattr(
        library_db, "_update_graph_in_library_locked", save_then_outlive_the_bound
    )
    overran_before = calls("update_graph_in_library", "overran")
    async with database_manager(monkeypatch) as (client, transport):
        with acting_for(user_id, org_id, team_id, "create"):
            saved, entry = await client.update_graph_in_library(
                graph_db.Graph(id=workflow.id, name="Saved", description="Edited"),
                user_id,
                organization_id=org_id,
                team_id=team_id,
            )

    versions = await prisma.agentgraph.find_many(
        where={"id": workflow.id}, order={"version": "asc"}
    )
    assert {
        "answers": transport.statuses,
        "saved": (saved.version, entry.graph_version),
        "versions": [row.version for row in versions],
        "overran": calls("update_graph_in_library", "overran") - overran_before,
    } == {"answers": [200], "saved": (2, 2), "versions": [1, 2], "overran": 1}
