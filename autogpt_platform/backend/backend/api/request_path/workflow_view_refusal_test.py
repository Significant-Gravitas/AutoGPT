"""What a personal org's owner's library and graph views still refuse, now
that they take no workflow lock (`workflow_view_test.py`): another account's
workflow, and a deleted library entry.

The library view reads the entry once after checking it, and that read is what
holds the entry to what was checked: an entry changed in between, deleted,
given to someone else, moved or pointed at another workflow, is refused.
"""

import asyncio
from collections.abc import Awaitable, Callable

import httpx
import pytest

from backend.api.features.library import shared_entries
from backend.api.request_path.conftest import Account, Accounts
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")

VIEWS = {
    "library": "/api/library/agents/{library_agent_id}",
    "graph": "/api/graphs/{graph_id}",
    "graph version": "/api/graphs/{graph_id}/versions/1",
    "versions": "/api/graphs/{graph_id}/versions",
}


@pytest.mark.parametrize("path", VIEWS.values(), ids=VIEWS.keys())
async def test_a_personal_owners_view_refuses_another_accounts_workflow(
    api: httpx.AsyncClient, accounts: Accounts, path: str
):
    me, other = await accounts.personal(), await accounts.personal()
    theirs = await accounts.workflow(other)

    response = await api.get(path.format(**theirs.model_dump()), headers=me.headers())

    assert response.status_code == 404, response.text


async def test_a_personal_owners_library_view_refuses_a_deleted_entry(
    api: httpx.AsyncClient, accounts: Accounts
):
    me = await accounts.personal()
    workflow = await accounts.workflow(me)
    await prisma.libraryagent.update(
        where={"id": workflow.library_agent_id}, data={"isDeleted": True}
    )

    response = await api.get(
        VIEWS["library"].format(**workflow.model_dump()), headers=me.headers()
    )

    assert response.status_code == 404, response.text


async def _deleted(accounts: Accounts, me: Account) -> dict:
    return {"isDeleted": True}


async def _given_to_another_member(accounts: Accounts, me: Account) -> dict:
    """An entry's owner must be an active member of its org."""
    other = await accounts.personal()
    await accounts.join(other, me.org_id, me.team_id)
    return {"userId": other.user_id}


async def _moved_to_another_workspace(accounts: Accounts, me: Account) -> dict:
    return {"teamId": await accounts.team(me.org_id, me)}


async def _pointed_at_another_workflow(accounts: Accounts, me: Account) -> dict:
    other = await accounts.workflow(me)
    await prisma.libraryagent.delete(where={"id": other.library_agent_id})
    return {"agentGraphId": other.graph_id}


@pytest.mark.parametrize(
    "change",
    [
        _deleted,
        _given_to_another_member,
        _moved_to_another_workspace,
        _pointed_at_another_workflow,
    ],
    ids=[
        "deleted",
        "given to another member",
        "moved to another workspace",
        "pointed at another workflow",
    ],
)
async def test_a_library_entry_changed_after_its_check_is_not_returned(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    change: Callable[[Accounts, Account], Awaitable[dict]],
):
    """The change lands after the owner's view has read the entry and checked
    it, before the read that returns it, which must refuse it."""
    me = await accounts.personal()
    workflow = await accounts.workflow(me)
    data = await change(accounts, me)
    may_use_entry = shared_entries.may_use_entry
    changed = asyncio.Event()

    async def check_then_change(entry, user_id, action) -> bool:
        allowed = await may_use_entry(entry, user_id, action)
        if entry.id == workflow.library_agent_id and not changed.is_set():
            await prisma.libraryagent.update(where={"id": entry.id}, data=data)
            changed.set()
        return allowed

    monkeypatch.setattr(shared_entries, "may_use_entry", check_then_change)
    response = await api.get(
        VIEWS["library"].format(**workflow.model_dump()), headers=me.headers()
    )

    assert changed.is_set()
    assert response.status_code == 404, response.text
