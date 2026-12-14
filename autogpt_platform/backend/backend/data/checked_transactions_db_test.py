"""How ending a checked write's transaction answers its call, against
Postgres, through the database manager's own app and its retrying client
(`backend.data.tenancy.live_request_transaction`).

A transaction borrowed for data fails the call when it fails to end: what was
written through it ended with it, so the call can't answer for it. That holds
whether the write joined its check's transaction or, where the check opened
none, opened the transaction itself. One never borrowed for data answers the
call instead, which `checked_spend_db_test.py` and `checked_save_db_test.py`
show.
"""

from collections.abc import AsyncIterator

import pytest
import pytest_asyncio

from backend.api.request_path.conftest import Accounts
from backend.data import tenancy
from backend.data.acting_for import acting_for
from backend.data.checked_writes_test_support import (
    SHORT_BOUND,
    calls,
    open_transaction,
    served,
    until_it_has_ended,
)
from backend.data.db import prisma
from backend.data.db_manager import DatabaseManager, DatabaseManagerAsyncClient
from backend.data.scoped_writes import checked_in_call
from backend.data.scoped_writes_test import AnotherProcess
from backend.util import service as service_module
from backend.util.service import HTTPServerError, expose

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def rename_through_the_check(user_id: str, name: str) -> str:
    """Rename the user through a transaction borrowed for data, the check's
    own or, where the check opened none, one opened here, then run on until
    the engine has ended that transaction for outliving its bound: the
    rename ends with it."""
    async with tenancy._request_or_direct_transaction(borrow="data") as tx:
        started = await open_transaction()
        await tx.execute_raw(
            'UPDATE "User" SET "name" = $1 WHERE "id" = $2', name, user_id
        )
        await until_it_has_ended(started)
    return name


class _ProbeManager(DatabaseManager):
    """The database manager's app, with a write that borrows its check's
    transaction for data, checked in its call."""

    rename_through_the_check = expose(checked_in_call(rename_through_the_check))


class _ProbeClient(DatabaseManagerAsyncClient):
    @classmethod
    def get_service_type(cls):
        return _ProbeManager

    rename_through_the_check = _ProbeManager.rename_through_the_check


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


async def _a_writer(accounts: Accounts, where: str) -> tuple[str, str, str]:
    """Who writes, and the organization and team they write in: a member of a
    team org, whose check holds the scope's locks in a bounded transaction the
    write joins, or a personal org's owner in their own personal scope, whose
    check takes no lock and opens no transaction, so the write opens one."""
    owner = await accounts.personal()
    if where == "in their own personal scope":
        return owner.user_id, owner.org_id, owner.team_id
    member = await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(member, org_id, team_id)
    return member.user_id, org_id, team_id


@pytest.mark.parametrize("where", ["in a team org", "in their own personal scope"])
async def test_a_write_through_its_checks_transaction_fails_with_it(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch, where: str
):
    """A write borrows a transaction for data, its check's in a team org or
    one it opens in the caller's own personal scope, and renames the caller
    through it, then runs on until the engine has ended that transaction for
    outliving its bound. The rename ended with it, so the call fails rather
    than answer for a write that isn't there: answered 500, counted as
    checked and not as an overrun, and the name is unchanged."""
    monkeypatch.setattr(tenancy, "TRANSACTION_TIMEOUT", SHORT_BOUND)
    user_id, org_id, team_id = await _a_writer(accounts, where)
    method = "rename_through_the_check"
    before = {outcome: calls(method, outcome) for outcome in ("checked", "overran")}

    transport = AnotherProcess(_ProbeManager().build_fastapi_app())
    async with served(monkeypatch, _ProbeClient, transport) as client:
        # One attempt: each one waits out the bound.
        monkeypatch.setattr(service_module, "api_comm_retry", 1)
        with pytest.raises(HTTPServerError):
            with acting_for(user_id, org_id, team_id, "execute"):
                await client.rename_through_the_check(user_id, "Renamed")

    user = await prisma.user.find_unique_or_raise(where={"id": user_id})
    assert {
        "answers": transport.statuses,
        "name": user.name,
        "calls": {
            outcome: calls(method, outcome) - before[outcome] for outcome in before
        },
    } == {
        "answers": [500],
        "name": None,
        "calls": {"checked": 1, "overran": 0},
    }
