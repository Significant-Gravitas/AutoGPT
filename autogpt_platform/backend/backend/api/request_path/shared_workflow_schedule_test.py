"""A schedule of a workflow that was shared with a team runs what the team has now,
through the real routes, scheduler job and Postgres: the version it names while that one
may be run, then the one the share moved to. It never runs a version its team wasn't
given, and stays with the same person, team and payer."""

import uuid
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from pydantic import BaseModel
from pytest_mock import MockerFixture

from backend.api.request_path.conftest import Account, Accounts
from backend.blocks.io import AgentInputBlock
from backend.data import graph as graph_db
from backend.data import tenancy
from backend.data.db import prisma
from backend.data.execution import GraphExecutionEntry
from backend.data.org_credit import OrgCreditModel
from backend.executor import scheduler
from backend.executor import utils as execution_utils
from backend.util.exceptions import GraphValidationError

pytestmark = pytest.mark.asyncio(loop_scope="session")


class Scene(BaseModel):
    """A workflow of Alpha's, whose admin shares it with Design. The teammate, who is
    in Design and in Other, has a schedule of its first version in Design."""

    owner: Account
    teammate: Account
    org_id: str
    alpha: str
    design: str
    other: str
    graph_id: str
    in_alpha: dict[str, str]


@pytest.fixture(autouse=True)
def started(
    monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture
) -> list[GraphExecutionEntry]:
    """The runs handed to the executor."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    entries: list[GraphExecutionEntry] = []

    async def publish(*, message: str, **_: Any) -> None:
        entries.append(GraphExecutionEntry.model_validate_json(message))

    queue = MagicMock(publish_message=publish)
    mocker.patch.object(
        execution_utils, "get_async_execution_queue", AsyncMock(return_value=queue)
    )
    mocker.patch.object(OrgCreditModel, "get_credits", AsyncMock(return_value=1000))
    # The scheduler reads the database through the database manager.
    db = MagicMock(
        has_live_resource_access=tenancy.has_live_resource_access,
        get_version_shared_to_run=graph_db.get_version_shared_to_run,
        increment_onboarding_runs=AsyncMock(),
    )
    mocker.patch.object(scheduler, "get_database_manager_async_client", return_value=db)
    for asks in ("_paused_for_an_ended_plan", "background_start_refusal"):
        mocker.patch.object(scheduler, asks, AsyncMock(return_value=None))
    return entries


@pytest_asyncio.fixture(loop_scope="session")
async def scene(api: httpx.AsyncClient, accounts: Accounts) -> AsyncIterator[Scene]:
    owner, teammate = await accounts.personal(), await accounts.personal()
    org_id, general = await accounts.team_org(owner)
    await accounts.join(teammate, org_id, general)
    alpha = await accounts.team(org_id, owner)
    design = await accounts.team(org_id, teammate)
    other = await accounts.team(org_id, teammate)
    await prisma.teammember.update_many(
        where={"teamId": alpha, "userId": owner.user_id}, data={"isAdmin": True}
    )
    in_alpha = owner.headers(org_id, alpha)
    made = await api.post(
        "/api/graphs",
        json={"graph": _workflow(), "source": "builder"},
        headers=in_alpha,
    )
    assert made.status_code == 200, made.text
    try:
        yield Scene(
            owner=owner,
            teammate=teammate,
            org_id=org_id,
            alpha=alpha,
            design=design,
            other=other,
            graph_id=made.json()["id"],
            in_alpha=in_alpha,
        )
    finally:
        # A workflow can't be deleted while a grant names it.
        await prisma.agentgraphgrant.delete_many(where={"organizationId": org_id})


async def test_it_follows_the_share_and_no_newer_version(
    api: httpx.AsyncClient, scene: Scene, started: list[GraphExecutionEntry]
) -> None:
    await _share(api, scene, scene.design, version=1)
    await _tick(scene)
    # The owner's next versions aren't the team's until they are shared with it.
    await _save(api, scene, 2)
    await _save(api, scene, 3)
    await _tick(scene)
    assert _versions(started) == [1, 1]

    await _share(api, scene, scene.design, version=2)
    await _tick(scene)

    assert _versions(started) == [1, 1, 2]
    [who] = {
        (
            run.user_id,
            run.execution_context.organization_id,
            run.execution_context.team_id,
            run.execution_context.bills_own_wallet,
        )
        for run in started
    }
    assert who == (scene.teammate.user_id, scene.org_id, scene.design, False)


async def test_a_share_that_follows_its_owner_runs_the_active_version(
    api: httpx.AsyncClient, scene: Scene, started: list[GraphExecutionEntry]
) -> None:
    await _share(api, scene, scene.design, follow_latest=True)
    await _tick(scene)
    await _save(api, scene, 2)
    await _tick(scene)
    # The owner goes back to the first one: version 2 is still the newest.
    back = await api.put(
        f"/api/graphs/{scene.graph_id}/versions/active",
        json={"active_graph_version": 1},
        headers=scene.in_alpha,
    )
    assert back.status_code == 200, back.text
    await _tick(scene, version=2)

    assert _versions(started) == [1, 2, 1]


@pytest.mark.parametrize("now", ["stopped", "view only", "another team's"])
async def test_without_a_share_to_run_it_nothing_starts(
    api: httpx.AsyncClient,
    scene: Scene,
    started: list[GraphExecutionEntry],
    caplog: pytest.LogCaptureFixture,
    now: str,
) -> None:
    grant_id = await _share(api, scene, scene.design, version=1)
    await _save(api, scene, 2)
    if now == "view only":
        await _share(api, scene, scene.design, version=2, capability="VIEW")
    else:
        stopped = await api.delete(
            f"/api/orgs/{scene.org_id}/graphs/{scene.graph_id}/grants/{grant_id}",
            headers=scene.in_alpha,
        )
        assert stopped.is_success, stopped.text
    if now == "another team's":
        # The teammate is in that team too, but the schedule isn't.
        await _share(api, scene, scene.other, version=2)

    await _tick(scene)

    assert started == []
    assert (
        await graph_db.get_version_shared_to_run(
            scene.teammate.user_id, scene.graph_id, scene.org_id, scene.design
        )
        is None
    )
    assert not [r for r in caplog.records if r.levelname == "ERROR"]


async def test_its_owner_is_told_when_the_teams_version_does_not_run(
    api: httpx.AsyncClient,
    scene: Scene,
    started: list[GraphExecutionEntry],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The notice is written only for a schedule that is as the run read it, so what is
    told about is the schedule as saved, whichever version was tried."""
    await _share(api, scene, scene.design, version=1)
    await _save(api, scene, 2)
    await _share(api, scene, scene.design, version=2)
    add_graph_execution = execution_utils.add_graph_execution

    async def refuses_the_second(**run: Any) -> Any:
        if run["graph_version"] == 2:
            raise GraphValidationError("Needs a connection")
        return await add_graph_execution(**run)

    monkeypatch.setattr(execution_utils, "add_graph_execution", refuses_the_second)
    told = AsyncMock()
    monkeypatch.setattr(scheduler.schedule_skips, "skip_invalid_run", told)

    await _tick(scene)

    assert started == []
    [[schedule, error]] = [call.args for call in told.await_args_list]
    assert schedule.graph_version == 1
    assert "Needs a connection" in str(error)


# --------------------------------------------------------------------- helpers


def _workflow() -> dict[str, Any]:
    topic = graph_db.Node(
        block_id=AgentInputBlock().id,
        input_default={"name": "brief", "value": "This week"},
    )
    return graph_db.Graph(
        name="Weekly brief", description="", nodes=[topic]
    ).model_dump(mode="json")


async def _save(api: httpx.AsyncClient, scene: Scene, version: int) -> None:
    """The owner saves *version*, which becomes the active one."""
    saved = await api.put(
        f"/api/graphs/{scene.graph_id}",
        json={**_workflow(), "id": scene.graph_id, "version": version},
        headers=scene.in_alpha,
    )
    assert saved.status_code == 200, saved.text
    assert saved.json()["graph"]["version"] == version


async def _share(
    api: httpx.AsyncClient,
    scene: Scene,
    team_id: str,
    *,
    version: int | None = None,
    follow_latest: bool = False,
    capability: str = "EXECUTE",
) -> str:
    """Share it with *team_id*, or change what that team has; the grant's id."""
    answer = await api.post(
        f"/api/orgs/{scene.org_id}/graphs/{scene.graph_id}/grants",
        json={
            "principal_id": team_id,
            "capability": capability,
            "graph_version": version,
            "follow_latest": follow_latest,
        },
        headers=scene.in_alpha,
    )
    assert answer.is_success, answer.text
    return answer.json()["id"]


async def _tick(scene: Scene, version: int = 1) -> None:
    """The teammate's schedule of *version* in Design comes due."""
    await scheduler._execute_graph(
        schedule_id=str(uuid.uuid4()),
        user_id=scene.teammate.user_id,
        graph_id=scene.graph_id,
        graph_version=version,
        agent_name="Weekly brief",
        cron="0 9 * * 1",
        input_data={},
        input_credentials={},
        organization_id=scene.org_id,
        team_id=scene.design,
    )


def _versions(runs: list[GraphExecutionEntry]) -> list[int]:
    return [run.graph_version for run in runs]
