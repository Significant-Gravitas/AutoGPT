"""A view of a workflow takes the workflow's attachment lock, the shared side
of ``agent-graph:{id}``, unless its scope takes no live-tenancy locks either: a
personal org's owner, at its home or in its default team, outside ``all``
(`backend.data.tenancy.view_takes_workflow_locks`).

Deleting one of the workflow's runs or connections, a workflow grant and a
transfer take the exclusive side. A personal owner's view that overlaps one of
them returns the workflow as it was just before or just after; every other
view waits for it. Writes take the lock everywhere (`personal_owner_test.py`).
What such a view still refuses: `workflow_view_refusal_test.py`.
"""

import asyncio
from collections.abc import Awaitable, Callable
from typing import TypeVar

import httpx
import pytest
from pydantic import BaseModel

from backend.api.request_path.conftest import (
    LOCK_WAIT,
    Accounts,
    Workflow,
    held_exclusively,
    waiting_on,
)
from backend.data import execution as execution_db
from backend.data.db import prisma
from backend.util.settings import LiveLeaseMode

pytestmark = pytest.mark.asyncio(loop_scope="session")

VIEWS = {
    "library": "/api/library/agents/{library_agent_id}",
    "graph": "/api/graphs/{graph_id}",
}


class Viewer(BaseModel):
    """Someone who views a workflow, and the headers their views send."""

    headers: dict[str, str]
    workflow: Workflow

    def view(self, api: httpx.AsyncClient, path: str) -> Awaitable[httpx.Response]:
        return api.get(path.format(**self.workflow.model_dump()), headers=self.headers)


def _shows(response: httpx.Response, workflow: Workflow) -> bool:
    """Whether a library or graph view answered with *workflow*."""
    body = response.json()
    return workflow.graph_id in (body.get("graph_id"), body.get("id"))


async def _personal_owner(accounts: Accounts) -> Viewer:
    me = await accounts.personal()
    return Viewer(headers=me.headers(), workflow=await accounts.workflow(me))


async def _team_member(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch, set_live_leases
) -> Viewer:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    owner, me = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(me, org_id, team_id)
    return Viewer(
        headers=me.headers(org_id=org_id, team_id=team_id),
        workflow=await accounts.workflow(me, org_id, team_id),
    )


async def _team_member_at_the_orgs_home(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch, set_live_leases
) -> Viewer:
    """The workflow is the team's; the view names only the org."""
    member = await _team_member(accounts, monkeypatch, set_live_leases)
    headers = {k: v for k, v in member.headers.items() if k != "X-Team-Id"}
    return Viewer(headers=headers, workflow=member.workflow)


async def _personal_owner_in_another_workspace(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch, set_live_leases
) -> Viewer:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    me = await accounts.personal()
    workspace = await accounts.team(me.org_id, me)
    return Viewer(
        headers=me.headers(team_id=workspace),
        workflow=await accounts.workflow(me, team_id=workspace),
    )


async def _personal_owner_under_all(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch, set_live_leases
) -> Viewer:
    set_live_leases(LiveLeaseMode.ALL)
    return await _personal_owner(accounts)


T = TypeVar("T")


async def _view_while_held(
    key: str,
    release: Callable[[], Awaitable[object]],
    view: Callable[[], Awaitable[T]],
) -> tuple[bool, T]:
    """Start *view* while a change holds the exclusive side of *key*, then let
    the change go (*release*): whether the view waited for the lock first, and
    what it returned. The change goes before the view is awaited, so a view
    that waits for it is served then, rather than waiting on this test."""
    viewing = asyncio.ensure_future(view())
    waiting = asyncio.create_task(waiting_on([key]))
    try:
        done, _ = await asyncio.wait(
            {viewing, waiting}, return_when=asyncio.FIRST_COMPLETED
        )
    finally:
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        await release()
        async with asyncio.timeout(LOCK_WAIT):
            answer = await viewing
    if viewing in done:
        return False, answer
    # Raises if the view neither waited for the lock nor was served in time.
    assert waiting.result() == key
    return True, answer


@pytest.mark.parametrize("path", VIEWS.values(), ids=VIEWS.keys())
async def test_a_personal_owners_view_is_served_while_a_change_holds_the_lock(
    api: httpx.AsyncClient, accounts: Accounts, path: str
):
    me = await _personal_owner(accounts)
    key = f"agent-graph:{me.workflow.graph_id}"

    async with held_exclusively(key) as commit:
        waited, response = await _view_while_held(
            key, commit, lambda: me.view(api, path)
        )

    assert not waited, "the view waited for the workflow's lock"
    assert response.status_code == 200, response.text
    assert _shows(response, me.workflow), response.text


@pytest.mark.parametrize("path", VIEWS.values(), ids=VIEWS.keys())
@pytest.mark.parametrize(
    "viewer",
    [
        _team_member,
        _team_member_at_the_orgs_home,
        _personal_owner_in_another_workspace,
        _personal_owner_under_all,
    ],
    ids=[
        "a team-org member",
        "a team-org member at the org's home",
        "a personal org's owner in another workspace of it",
        "a personal org's owner under all",
    ],
)
async def test_every_other_view_waits_for_a_change_holding_the_lock(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    set_live_leases,
    viewer: Callable[..., Awaitable[Viewer]],
    path: str,
):
    """Then, once the change commits, it is served."""
    caller = await viewer(accounts, monkeypatch, set_live_leases)
    key = f"agent-graph:{caller.workflow.graph_id}"

    async with held_exclusively(key) as commit:
        waited, response = await _view_while_held(
            key, commit, lambda: caller.view(api, path)
        )

    assert waited, "served while a change held the workflow's lock"
    assert response.status_code == 200, response.text
    assert _shows(response, caller.workflow), response.text


async def _each_view(api: httpx.AsyncClient, viewer: Viewer) -> list[httpx.Response]:
    return [await viewer.view(api, path) for path in VIEWS.values()]


async def _held_by_a_change(key: str) -> bool:
    """Whether some session holds the exclusive side of *key*."""
    rows = await prisma.query_raw(
        """
        SELECT 1 FROM pg_locks l
        WHERE l.locktype = 'advisory' AND l.granted AND l.mode = 'ExclusiveLock'
          AND l.objsubid = 1
          AND l.classid::bigint = (hashtextextended($1, 0) >> 32) & 4294967295
          AND l.objid::bigint = hashtextextended($1, 0) & 4294967295
        """,
        key,
    )
    return bool(rows)


async def test_a_personal_owners_views_during_a_run_deletion_show_the_workflow(
    api: httpx.AsyncClient, accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """The owner deletes one of the workflow's runs, and the deletion holds the
    exclusive side of the workflow's lock while it works. The owner's views
    meanwhile return the workflow, and so do their views after."""
    me = await accounts.personal()
    owner = Viewer(headers=me.headers(), workflow=await accounts.workflow(me))
    run = await prisma.agentgraphexecution.create(
        data={
            "agentGraphId": owner.workflow.graph_id,
            "agentGraphVersion": 1,
            "userId": me.user_id,
            "organizationId": me.org_id,
            "teamId": me.team_id,
        }
    )
    inside, finish = asyncio.Event(), asyncio.Event()
    resolve = execution_db.resolve_alert_conditions_for_source_execution

    async def resolve_then_wait(graph_exec_id: str) -> None:
        # The deletion's first step inside its hold on the workflow's lock.
        await resolve(graph_exec_id)
        inside.set()
        await finish.wait()

    monkeypatch.setattr(
        execution_db, "resolve_alert_conditions_for_source_execution", resolve_then_wait
    )
    key = f"agent-graph:{owner.workflow.graph_id}"
    deleting = asyncio.create_task(
        api.delete(f"/api/executions/{run.id}", headers=owner.headers)
    )

    async def finish_deleting() -> None:
        finish.set()
        async with asyncio.timeout(LOCK_WAIT):
            await deleting

    try:
        async with asyncio.timeout(LOCK_WAIT):
            await inside.wait()
        assert await _held_by_a_change(key)
        waited, during = await _view_while_held(
            key,
            finish_deleting,
            lambda: _each_view(api, owner),
        )
    finally:
        await finish_deleting()
    deleted = deleting.result()
    after = await _each_view(api, owner)

    assert not waited, "a view waited for the deletion"
    assert deleted.status_code == 204, deleted.text
    for response in (*during, *after):
        assert response.status_code == 200, response.text
        assert _shows(response, owner.workflow), response.text
