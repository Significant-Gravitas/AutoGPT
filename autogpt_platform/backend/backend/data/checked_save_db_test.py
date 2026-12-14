"""A workflow save, checked in its call, against Postgres, through the
database manager's own app and the retrying client its callers use
(`backend.data.scoped_writes`).

A save of a new version (`update_graph_in_library`) takes the workflow's
attachment barrier inside its check. That barrier borrows the check's
transaction only for its lock (`backend.data.tenancy.Borrow`): the version and
the library entry commit on their own connections. So a save that outlives
its check's bound has been made when ending the check fails, and is answered
once, as a spend is (`checked_spend_db_test.py`).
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
from backend.data.checked_spend_db_test import (
    SHORT_BOUND,
    database_manager,
    overruns,
    the_checks_transaction,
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


async def test_a_save_that_outlives_its_checks_bound_makes_one_version(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """A team-org member saves a new version of their team's workflow
    through the database manager. Its check holds the scope's locks in a
    bounded transaction, and the workflow's attachment barrier borrows that
    transaction for its lock. The version and the library entry commit, then
    the save runs on until the engine has ended the check's transaction for
    outliving its bound, so ending the check fails. The call answers with
    the new version all the same and isn't sent again: one version is made,
    and the overrun is counted. Answered as an error, the call would be sent
    again, and each attempt would make another version."""
    # A library entry's read asks the scheduler for its schedules; there are none.
    scheduler = SimpleNamespace(
        get_graph_execution_schedules=AsyncMock(return_value=[])
    )
    monkeypatch.setattr(_schedule_info, "get_scheduler_client", lambda: scheduler)
    owner, member = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(member, org_id, team_id)
    workflow, _ = await library_db.create_graph_in_library(
        graph_db.Graph(name="Saved", description=""),
        member.user_id,
        organization_id=org_id,
        team_id=team_id,
    )
    monkeypatch.setattr(tenancy, "TRANSACTION_TIMEOUT", SHORT_BOUND)
    save = library_db._update_graph_in_library_locked

    async def save_then_outlive_the_bound(*args: Any, **kwargs: Any) -> Any:
        check = await the_checks_transaction()
        saved = await save(*args, **kwargs)
        await until_it_has_ended(check)
        return saved

    monkeypatch.setattr(
        library_db, "_update_graph_in_library_locked", save_then_outlive_the_bound
    )
    overran_before = overruns("update_graph_in_library")
    async with database_manager(monkeypatch) as (client, transport):
        with acting_for(member.user_id, org_id, team_id, "create"):
            saved, entry = await client.update_graph_in_library(
                graph_db.Graph(id=workflow.id, name="Saved", description="Edited"),
                member.user_id,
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
        "overran": overruns("update_graph_in_library") - overran_before,
    } == {"answers": [200], "saved": (2, 2), "versions": [1, 2], "overran": 1}
