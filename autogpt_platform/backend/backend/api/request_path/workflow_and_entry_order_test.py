"""Deleting a workflow, or giving it to its team, at the same moment as it is put on an
expert or its library entry is updated. Both sides write the library entry's row and the
workflow's, so they take them in one order, or Postgres ends one of them as a deadlock.
Through the real routes and Postgres."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from pydantic import BaseModel

from backend.api.features.library import db as library_db
from backend.api.request_path.conftest import Account, Accounts
from backend.blocks.agent import AgentExecutorBlock
from backend.data import graph as graph_db
from backend.data.checked_writes_test_support import (
    KEYED_WAIT,
    sessions_waiting_behind,
)
from backend.data.db import prisma as db
from backend.util.json import SafeJson
from backend.util.testing import cancel_left_running

pytestmark = pytest.mark.asyncio(loop_scope="session")


class Scene(BaseModel):
    """Somebody's own workflow in a team of a company, in two versions, its library entry
    at the first, and an expert of theirs there and one of the team."""

    me: Account
    org_id: str
    team_id: str
    graph_id: str
    entry_id: str
    expert_id: str
    teams_expert_id: str

    @property
    def headers(self) -> dict[str, str]:
        return self.me.headers(self.org_id, self.team_id)


@pytest_asyncio.fixture(loop_scope="session")
async def scene(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch, no_schedules: None
) -> AsyncIterator[Scene]:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    me = await accounts.personal()
    org_id, general = await accounts.team_org(me)
    scheduler = AsyncMock()
    scheduler.get_graph_execution_schedules.return_value = []
    monkeypatch.setattr(library_db, "get_scheduler_client", lambda: scheduler)
    graph_id = await accounts.own_workflow(me, org_id, general)
    entry = await db.libraryagent.find_first_or_raise(where={"agentGraphId": graph_id})
    await db.agentgraph.create(
        data={
            "id": graph_id,
            "version": 2,
            "name": "My brief",
            "userId": me.user_id,
            "organizationId": org_id,
            "teamId": general,
            "isActive": False,
        }
    )
    place = {"role": "", "identity": "", "organizationId": org_id, "teamId": general}
    mine = await db.expert.create(
        data={"name": "Mine", "ownerUserId": me.user_id, **place}
    )
    theirs = await db.expert.create(
        data={"name": "Theirs", "ownerType": "TEAM", "visibility": "TEAM", **place}
    )
    yield Scene(
        me=me,
        org_id=org_id,
        team_id=general,
        graph_id=graph_id,
        entry_id=entry.id,
        expert_id=mine.id,
        teams_expert_id=theirs.id,
    )
    await db.expert.delete_many(where={"organizationId": org_id})
    await db.libraryagent.delete_many(where={"organizationId": org_id})


@pytest.mark.parametrize("other", ["install", "update"])
@pytest.mark.parametrize(
    "change", ["give", "give what runs it", "delete", "delete the team's"]
)
async def test_neither_waits_for_the_other_in_vain(
    accounts: Accounts,
    api: httpx.AsyncClient,
    scene: Scene,
    change: str,
    other: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = f"/api/graphs/{scene.graph_id}"
    given = graph
    expert = f"/api/experts/{scene.expert_id}"
    if change == "delete the team's":
        before = await api.post(f"{graph}/give-to-team", headers=scene.headers)
        assert before.status_code == 200, before.text
        team = f"/api/orgs/{scene.org_id}/workspaces/{scene.team_id}"
        expert = f"{team}/experts/{scene.teams_expert_id}"

    if change == "give what runs it":
        runs_it = await accounts.own_workflow(scene.me, scene.org_id, scene.team_id)
        await _runs(runs_it, scene.graph_id)
        given = f"/api/graphs/{runs_it}"

    its_turn = asyncio.Event()

    async def does_the_other() -> httpx.Response:
        await its_turn.wait()
        if other == "install":
            return await api.post(
                f"{expert}/workflows",
                json={"library_agent_id": scene.entry_id},
                headers=scene.headers,
            )
        return await api.patch(
            f"/api/library/agents/{scene.entry_id}",
            json={"graph_version": 2},
            headers=scene.headers,
        )

    # What the change calls in its transaction, once it holds the workflow's rows.
    step = {
        "delete": "assert_graph_deletable",
        "delete the team's": "assert_shared_graph_deletable",
    }.get(change, "execute_raw_with_schema")
    goes_on = getattr(graph_db, step)
    # Started here, for it to be a request of its own and not part of the change's.
    does_it = asyncio.create_task(does_the_other())

    async def once_the_other_waits(*args: Any, **asked: Any) -> Any:
        holds_them = args[0] in (graph_db._GIVE_GRAPHS_TO_TEAM, scene.graph_id)
        tx = asked.get("tx") or asked.get("client")
        if holds_them and tx and not its_turn.is_set():
            its_turn.set()
            async with asyncio.timeout(KEYED_WAIT.total_seconds()):
                while not await sessions_waiting_behind(tx):
                    assert not does_it.done(), "it didn't wait for what is held here"
                    await asyncio.sleep(0.05)
        return await goes_on(*args, **asked)

    monkeypatch.setattr(graph_db, step, once_the_other_waits)

    try:
        if change.startswith("give"):
            changed = await api.post(f"{given}/give-to-team", headers=scene.headers)
        else:
            changed = await api.delete(graph, headers=scene.headers)
        assert its_turn.is_set()
        answer = await does_it
    finally:
        await cancel_left_running(does_it)

    assert changed.status_code == 200, changed.text
    # The change came first, so the other finds the workflow as that left it.
    if other == "install" and change.startswith("give"):
        assert answer.status_code == 200, answer.text
    else:
        assert answer.status_code in (404, 409), answer.text
        gone = "This workflow is no longer in your library."
        meanwhile = "This workflow changed at the same moment"
        assert gone in answer.text or meanwhile in answer.text


async def test_one_that_a_save_just_added_isnt_given_along(
    accounts: Accounts,
    api: httpx.AsyncClient,
    scene: Scene,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its entry would be taken after the workflows, the wrong way round."""
    runs_it = await accounts.own_workflow(scene.me, scene.org_id, scene.team_id)
    takes, saves = graph_db.lock_library_entries, [(runs_it, scene.graph_id)]

    async def and_then_a_save_lands(*asked: Any) -> Any:
        held = await takes(*asked)
        while saves:
            await _runs(*saves.pop())
        return held

    monkeypatch.setattr(graph_db, "lock_library_entries", and_then_a_save_lands)

    async def gives() -> httpx.Response:
        return await api.post(
            f"/api/graphs/{runs_it}/give-to-team", headers=scene.headers
        )

    async def theirs() -> int:
        both = {"id": {"in": [runs_it, scene.graph_id]}}
        return await db.agentgraph.count(where={**both, "userId": None})

    refused = await gives()
    assert refused.status_code == 409, refused.text
    assert "so it wasn't given to the team. Try again." in refused.text
    assert await theirs() == 0

    again = await gives()
    assert again.status_code == 200, again.text
    # One has two versions.
    assert await theirs() == 3


async def _runs(graph_id: str, sub_graph_id: str) -> None:
    """Let the workflow's first version run the other one."""
    await db.agentnode.create(
        data={
            "agentBlockId": AgentExecutorBlock().id,
            "agentGraphId": graph_id,
            "agentGraphVersion": 1,
            "constantInput": SafeJson({"graph_id": sub_graph_id}),
        }
    )
