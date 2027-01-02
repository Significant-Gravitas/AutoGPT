"""A schedule on a workflow that was shared with its team runs what the team has now.

Somebody in Design schedules a workflow of Alpha's. What Design has of it changes after
that: Alpha sends the changes, puts Design back, or gives it every change. The schedule
follows, through the app's own routes, the scheduler's service and the database's; each
start is the job's own function, as APScheduler calls it.
"""

import asyncio
import contextvars
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from prisma.enums import OwnerType, SubmissionStatus, TeamJoinPolicy
from prisma.models import AgentGraphExecution, AlertCondition, Team
from pydantic import BaseModel, SecretStr
from pytest_mock import MockerFixture

from backend.api.features.schedule_visibility import as_they_run
from backend.api.request_path.conftest import Account, Accounts, waiting_on
from backend.blocks.allquiet.incidents import AllQuietCreateIncidentBlock
from backend.blocks.io import AgentInputBlock
from backend.data import db_accessors
from backend.data import execution as execution_db
from backend.data import graph as graph_db
from backend.data import schedule_versions
from backend.data.db import prisma
from backend.data.db_manager import DatabaseManagerAsyncClient
from backend.data.model import APIKeyCredentials
from backend.data.org_credit import OrgCreditModel
from backend.data.profile import ensure_profile
from backend.data.schedule_versions import ScheduledWorkflow, versions_to_run
from backend.executor import utils as execution_utils
from backend.executor.scheduler import GraphExecutionJobArgs, _execute_graph
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.notifications.alert_causes import ScheduleSkippedCause
from backend.util.clients import get_database_manager_async_client, get_scheduler_client
from backend.util.test import SpinTestServer
from backend.util.testing import cancel_left_running

pytestmark = pytest.mark.asyncio(loop_scope="session")

MONDAYS = "0 9 * * 1"


class Shared(BaseModel):
    """Alpha's workflow, which its admin shares; the maker of the schedule is in
    Design, not in Alpha."""

    owner: Account
    maker: Account
    org_id: str
    alpha: str
    design: str
    graph_id: str

    def in_alpha(self) -> dict[str, str]:
        return self.owner.headers(self.org_id, self.alpha)

    def in_design(self) -> dict[str, str]:
        return self.maker.headers(self.org_id, self.design)


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    queue = MagicMock(publish_message=AsyncMock())
    mocker.patch.object(
        execution_utils, "get_async_execution_queue", AsyncMock(return_value=queue)
    )
    # A slow machine must not make a start go on without the answer.
    mocker.patch.object(schedule_versions, "ASK_TIMEOUT_SECONDS", 60)
    # The balance isn't what this is about.
    mocker.patch.object(OrgCreditModel, "get_credits", AsyncMock(return_value=1000))


@pytest_asyncio.fixture(loop_scope="session")
async def shared(server: SpinTestServer, accounts: Accounts) -> AsyncIterator[Shared]:
    owner, maker = [await accounts.personal() for _ in range(2)]
    org_id, general = await accounts.team_org(owner)
    await accounts.join(maker, org_id, general)
    alpha = await accounts.team(org_id, owner)
    design = await accounts.team(org_id, maker)
    await prisma.teammember.update_many(
        where={"teamId": alpha, "userId": owner.user_id}, data={"isAdmin": True}
    )
    graph = await graph_db.create_graph(
        graph_db.make_graph_model(
            graph_db.Graph(
                name="Weekly brief",
                description="",
                nodes=[
                    graph_db.Node(
                        block_id=AgentInputBlock().id,
                        input_default={"name": "brief", "value": "This week"},
                    )
                ],
            ),
            owner.user_id,
        ),
        owner.user_id,
        organization_id=org_id,
        team_id=alpha,
    )
    await prisma.libraryagent.create(
        data={
            "ownerType": OwnerType.TEAM,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "organizationId": org_id,
            "teamId": alpha,
        }
    )
    world = Shared(
        owner=owner,
        maker=maker,
        org_id=org_id,
        alpha=alpha,
        design=design,
        graph_id=graph.id,
    )
    try:
        yield world
    finally:
        for person in (owner, maker):
            for schedule in await _stored(world, person):
                await get_scheduler_client().delete_schedule(
                    schedule_id=schedule["schedule_id"], user_id=person.user_id
                )
        # A workflow can't be deleted while a grant or a listing names it.
        await prisma.agentgraphgrant.delete_many(where={"organizationId": org_id})
        await prisma.storelisting.delete_many(where={"owningOrgId": org_id})


async def test_it_follows_the_team_when_changes_are_sent_taken_back_and_undone(
    api: httpx.AsyncClient, shared: Shared
):
    await _share(api, shared, version=1)
    made = await _schedule(api, shared, inputs={"brief": "Mondays"})
    await _save(api, shared)
    await _start(shared)
    # Alpha's save moved nobody: Design keeps the first version until it is sent more.
    assert await _runs(shared) == [1]

    await _share(api, shared, version=2)
    assert await _listed(api, shared) == [(made, 2)]
    await _start(shared)
    await _share(api, shared, version=1)
    assert await _listed(api, shared) == [(made, 1)]
    await _start(shared)
    await _share(api, shared, version=2)
    await _start(shared)

    assert await _runs(shared) == [1, 2, 1, 2]
    # The schedule itself was never written to.
    [stored] = await _stored(shared, shared.maker)
    assert (stored["graph_version"], stored["input_data"]) == (1, {"brief": "Mondays"})


async def test_it_runs_the_newest_version_where_the_team_gets_every_change(
    api: httpx.AsyncClient, shared: Shared
):
    await _share(api, shared, every_change=True)
    made = await _schedule(api, shared)
    await _start(shared)
    await _save(api, shared)
    await _save(api, shared)

    assert await _listed(api, shared) == [(made, 3)]
    await _start(shared)

    assert await _runs(shared) == [1, 3]


async def test_a_step_it_has_no_connection_for_skips_the_run_and_tells_its_maker_once(
    api: httpx.AsyncClient, shared: Shared
):
    await _share(api, shared, version=1)
    made = await _schedule(api, shared)
    await _save(api, shared, also=_step_with_a_key())
    await _share(api, shared, version=2)

    await _start(shared)
    await _start(shared)

    assert await _runs(shared) == []
    [listed] = await _schedules(api, shared)
    assert (listed["id"], listed["skipped_runs"]["problem"]) == (made, "key_unusable")
    [told] = await AlertCondition.prisma().find_many(
        where={"userId": shared.maker.user_id}
    )
    assert told.causeKey.startswith(f"schedule_skipped:{made}:")

    # Given a connection for it, or put back to what it had them for, it runs again.
    answer = await _edit(api, shared, made, credentials=await _own_key(api, shared))
    assert answer.status_code == 200, answer.text
    await _start(shared)
    await _share(api, shared, version=1)
    await _start(shared)
    assert await _runs(shared) == [2, 1]


async def test_an_edit_is_checked_against_the_version_it_runs_now(
    api: httpx.AsyncClient, shared: Shared
):
    await _share(api, shared, version=1)
    made = await _schedule(api, shared)
    await _save(api, shared, also=_step_with_a_key())
    await _share(api, shared, version=2)
    brief = {"brief": "Mondays"}

    refused = await _edit(api, shared, made, inputs=brief)
    key = await _own_key(api, shared)
    answer = await _edit(api, shared, made, inputs=brief, credentials=key)

    assert refused.status_code == 400, refused.text
    assert answer.status_code == 200, answer.text
    assert answer.json()["graph_version"] == 2


async def test_one_on_its_own_teams_workflow_keeps_its_version(
    api: httpx.AsyncClient, shared: Shared
):
    await _share(api, shared, every_change=True)
    made = await _schedule(api, shared, headers=shared.in_alpha())
    await _save(api, shared)

    assert await _listed(api, shared, shared.in_alpha()) == [(made, 1)]
    await _start(shared, shared.owner)

    assert await _runs(shared, shared.alpha) == [1]


async def test_one_added_from_the_marketplace_keeps_its_version(
    api: httpx.AsyncClient, shared: Shared
):
    await _add_from_the_marketplace(shared)
    made = await _schedule(api, shared)
    await _save(api, shared)
    await _share(api, shared, version=2)

    assert await _listed(api, shared) == [(made, 1)]
    await _start(shared)

    assert await _runs(shared) == [1]


@pytest.mark.parametrize(
    "why", ["left the team", "not shared any more", "only to view"]
)
async def test_one_whose_maker_may_not_run_it_starts_nothing_and_is_kept(
    api: httpx.AsyncClient, shared: Shared, why: str
):
    share = await _share(api, shared, every_change=True)
    made = await _schedule(api, shared)
    await _save(api, shared)
    if why == "left the team":
        await prisma.teammember.delete_many(
            where={"teamId": shared.design, "userId": shared.maker.user_id}
        )
    elif why == "only to view":
        await _share(api, shared, every_change=True, capability="VIEW")
    else:
        stopped = await api.delete(
            f"/api/orgs/{shared.org_id}/graphs/{shared.graph_id}/grants/{share}",
            headers=shared.in_alpha(),
        )
        assert stopped.status_code == 204, stopped.text

    await _start(shared)

    assert await _runs(shared) == []
    assert [each["schedule_id"] for each in await _stored(shared, shared.maker)] == [
        made
    ]


@pytest.mark.parametrize("only_to_view", [False, True])
@pytest.mark.parametrize("whose", ["an open team's", "a private team's", "a person's"])
async def test_its_maker_is_told_once_that_the_share_ended_and_it_runs_again_with_one(
    api: httpx.AsyncClient, shared: Shared, whose: str, only_to_view: bool
):
    alpha, design = [
        (await Team.prisma().find_unique_or_raise(where={"id": id})).name
        for id in (shared.alpha, shared.design)
    ]
    who = f"a team admin of {alpha}"
    if whose == "a private team's":
        await prisma.team.update(
            where={"id": shared.alpha}, data={"joinPolicy": TeamJoinPolicy.PRIVATE}
        )
        who = "whoever shares it"
    elif whose == "a person's":
        await prisma.agentgraph.update_many(
            where={"id": shared.graph_id},
            data={"ownerType": OwnerType.USER, "userId": shared.owner.user_id},
        )
        await prisma.user.update(
            where={"id": shared.owner.user_id}, data={"name": "Lee"}
        )
        who = "Lee"
    await _share(api, shared, version=1)
    made = await _schedule(api, shared)
    if only_to_view:
        await _share(api, shared, version=1, capability="VIEW")
    else:
        await prisma.agentgraphgrant.delete_many(
            where={"agentGraphId": shared.graph_id}
        )

    await _start(shared)
    await _start(shared)

    [told] = await AlertCondition.prisma().find_many(
        where={"userId": shared.maker.user_id}
    )
    cause = ScheduleSkippedCause.model_validate(told.data)
    assert cause.subject_line == "Weekly brief is skipping its scheduled runs: " + (
        f"{design} can only view it now"
        if only_to_view
        else f"it is no longer shared with {design}"
    )
    assert cause.body.endswith(
        f"until {design} can run it again: ask {who}, or delete the schedule."
    )
    # It can be reached, to be deleted, though its workflow may not be.
    every = await api.get("/api/schedules", headers=shared.in_design())
    [listed] = [each for each in every.json() if each["id"] == made]
    assert listed["skipped_runs"]["problem"] == (
        "only_to_view" if only_to_view else "not_shared"
    )
    assert listed["skipped_runs"]["ended_share"]["team"] == design

    await _share(api, shared, version=1)
    await _start(shared)
    assert await _runs(shared) == [1]


async def test_one_from_the_marketplace_says_nothing_of_a_share(
    api: httpx.AsyncClient, shared: Shared
):
    await _add_from_the_marketplace(shared)
    await _schedule(api, shared)
    await prisma.libraryagent.update_many(
        where={"userId": shared.maker.user_id, "agentGraphId": shared.graph_id},
        data={"isDeleted": True},
    )

    await _start(shared)

    assert await _runs(shared) == []
    assert (
        await AlertCondition.prisma().count(where={"userId": shared.maker.user_id}) == 0
    )


async def test_a_share_changed_after_it_was_asked_starts_the_run_on_the_new_version(
    api: httpx.AsyncClient, shared: Shared, mocker: MockerFixture
):
    await _share(api, shared, version=1)
    await _schedule(api, shared)
    await _save(api, shared)

    async def put_on_the_second() -> None:
        await _share(api, shared, version=2)

    tried = _before_each_start(mocker, [put_on_the_second])
    await _start(shared)

    assert tried == [1, 2]
    assert await _runs(shared) == [2]


async def test_a_run_refused_twice_is_not_tried_a_third_time(
    api: httpx.AsyncClient, shared: Shared, mocker: MockerFixture
):
    await _share(api, shared, version=1)
    await _schedule(api, shared)
    await _save(api, shared)

    async def put_on(version: int) -> None:
        await _share(api, shared, version=version)

    tried = _before_each_start(mocker, [lambda: put_on(2), lambda: put_on(1)])
    await _start(shared)

    assert tried == [1, 2]
    assert await _runs(shared) == []


async def test_a_share_changed_as_the_run_is_written_waits_for_it(
    api: httpx.AsyncClient, shared: Shared, mocker: MockerFixture
):
    await _share(api, shared, version=1)
    await _schedule(api, shared)
    await _save(api, shared)
    write = execution_db._create_graph_execution_locked
    sharing: list[asyncio.Task[str]] = []
    # A request of its own: it doesn't stand inside the run's locks.
    outside = contextvars.copy_context()

    async def while_it_is_shared_again(*args, **kwargs):
        again = _share(api, shared, version=2)
        sharing.append(asyncio.create_task(again, context=outside))
        lock = f"agent-graph:{shared.graph_id}"
        assert await waiting_on([lock]) == lock
        return await write(*args, **kwargs)

    mocker.patch.object(
        execution_db, "_create_graph_execution_locked", while_it_is_shared_again
    )
    try:
        await _start(shared)
        async with asyncio.timeout(30):
            await sharing[0]
    finally:
        await cancel_left_running(*sharing)
    mocker.patch.object(execution_db, "_create_graph_execution_locked", write)
    await _start(shared)

    assert await _runs(shared) == [1, 2]


@pytest.mark.parametrize("answer", ["an error", "none in time"])
async def test_it_runs_the_version_it_holds_while_the_question_gets_no_answer(
    api: httpx.AsyncClient, shared: Shared, mocker: MockerFixture, answer: str
):
    async def versions_to_run(_workflows: list[ScheduledWorkflow]) -> list[int]:
        if answer == "none in time":
            await asyncio.Event().wait()
        raise RuntimeError("no answer")

    mocker.patch.object(schedule_versions, "ASK_TIMEOUT_SECONDS", 0.05)
    await _share(api, shared, version=1)
    await _schedule(api, shared)
    asked = mocker.patch.object(
        get_database_manager_async_client(should_retry=False),
        "versions_to_run",
        AsyncMock(side_effect=versions_to_run),
    )

    await _start(shared)

    assert asked.await_count == 1
    assert await _runs(shared) == [1]


async def test_a_database_service_on_an_older_release_holds_up_nothing(
    api: httpx.AsyncClient,
    shared: Shared,
    mocker: MockerFixture,
    caplog: pytest.LogCaptureFixture,
):
    """It lacks the question's route, which a client that retries asks for minutes."""
    await _share(api, shared, version=1)
    await _schedule(api, shared)
    [stored] = await get_scheduler_client().get_graph_execution_schedules(
        graph_id=shared.graph_id, user_id=shared.maker.user_id
    )

    async def asked_by_a_later_release(
        self, workflows: list[ScheduledWorkflow]
    ) -> list[int]:
        raise AssertionError("only its name and its arguments are used")

    mocker.patch.object(
        DatabaseManagerAsyncClient, "versions_to_run", asked_by_a_later_release
    )
    async with asyncio.timeout(60):
        await _start(shared)
        # A list, in a process without a database connection of its own.
        mocker.patch.object(db_accessors.db, "is_connected", return_value=False)
        listed = await as_they_run([stored])

    assert await _runs(shared) == [1]
    assert listed == [stored]
    assert "MissingRouteError" in caplog.text


async def test_one_without_a_team_runs_what_any_of_its_makers_teams_has(
    api: httpx.AsyncClient, shared: Shared, accounts: Accounts
):
    """Its own version while one of them has it. Then the newest one they have, and
    before all the one of a team that gets every change."""
    sales = await accounts.team(shared.org_id, shared.maker)
    for _ in range(3):
        await _save(api, shared)

    async def runs_now(**given: int | None) -> int:
        """With what each team has: a version, or every change (None)."""
        for team, version in given.items():
            await _share(
                api,
                shared,
                version=version,
                every_change=version is None,
                team_id={"design": shared.design, "sales": sales}[team],
            )
        workflow = ScheduledWorkflow(
            user_id=shared.maker.user_id,
            graph_id=shared.graph_id,
            graph_version=1,
            organization_id=shared.org_id,
        )
        [version] = await versions_to_run([workflow])
        return version

    assert await runs_now(design=1, sales=3) == 1
    assert await runs_now(design=2) == 3
    assert await runs_now(sales=2, design=3) == 3
    await prisma.agentgraph.update_many(
        where={"id": shared.graph_id}, data={"isActive": False}
    )
    await prisma.agentgraph.update_many(
        where={"id": shared.graph_id, "version": 2}, data={"isActive": True}
    )
    assert await runs_now(sales=None, design=4) == 2


def _step_with_a_key() -> graph_db.Node:
    return graph_db.Node(
        block_id=AllQuietCreateIncidentBlock().id, input_default={"title": "Down"}
    )


async def _share(
    api: httpx.AsyncClient,
    shared: Shared,
    *,
    version: int | None = None,
    every_change: bool = False,
    capability: str = "EXECUTE",
    team_id: str | None = None,
) -> str:
    """Alpha's admin gives Design, or *team_id*, a version of the workflow, or every change; the
    share's id."""
    answer = await api.post(
        f"/api/orgs/{shared.org_id}/graphs/{shared.graph_id}/grants",
        json={
            "principal_id": team_id or shared.design,
            "capability": capability,
            "graph_version": version,
            "follow_latest": every_change,
        },
        headers=shared.in_alpha(),
    )
    assert answer.is_success, answer.text
    return answer.json()["id"]


async def _save(
    api: httpx.AsyncClient, shared: Shared, also: graph_db.Node | None = None
) -> None:
    """Somebody in Alpha saves the workflow as its next version."""
    path = f"/api/graphs/{shared.graph_id}"
    graph = (await api.get(path, headers=shared.in_alpha())).json()
    if also is not None:
        graph["nodes"].append(also.model_dump(mode="json"))
    saved = await api.put(path, json=graph, headers=shared.in_alpha())
    assert saved.status_code == 200, saved.text


async def _schedule(
    api: httpx.AsyncClient,
    shared: Shared,
    *,
    inputs: dict[str, str] | None = None,
    headers: dict[str, str] | None = None,
) -> str:
    made = await api.post(
        f"/api/graphs/{shared.graph_id}/schedules",
        json={
            "name": "Mondays",
            "cron": MONDAYS,
            "inputs": inputs or {},
            "graph_version": 1,
            "timezone": "UTC",
        },
        headers=headers or shared.in_design(),
    )
    assert made.status_code == 200, made.text
    return made.json()["id"]


async def _add_from_the_marketplace(shared: Shared) -> None:
    """The first version is on the Marketplace, and the maker added it in Design."""
    owner_id = shared.owner.user_id
    await ensure_profile(owner_id, f"{owner_id}@example.com")
    listing = await prisma.storelisting.create(
        data={
            "slug": f"brief-{uuid.uuid4().hex[:8]}",
            "agentGraphId": shared.graph_id,
            "owningUserId": shared.owner.user_id,
            "owningOrgId": shared.org_id,
            "hasApprovedVersion": True,
        }
    )
    await prisma.storelistingversion.create(
        data={
            "storeListingId": listing.id,
            "organizationId": shared.org_id,
            "teamId": shared.alpha,
            "agentGraphId": shared.graph_id,
            "agentGraphVersion": 1,
            "name": "Weekly brief",
            "subHeading": "",
            "description": "",
            "imageUrls": [],
            "categories": [],
            "submissionStatus": SubmissionStatus.APPROVED,
        }
    )
    await prisma.libraryagent.create(
        data={
            "userId": shared.maker.user_id,
            "agentGraphId": shared.graph_id,
            "agentGraphVersion": 1,
            "organizationId": shared.org_id,
            "teamId": shared.design,
        }
    )


async def _edit(
    api: httpx.AsyncClient, shared: Shared, schedule_id: str, **changes: dict[str, Any]
) -> httpx.Response:
    return await api.patch(
        f"/api/schedules/{schedule_id}", json=changes, headers=shared.in_design()
    )


async def _own_key(api: httpx.AsyncClient, shared: Shared) -> dict[str, Any]:
    """A connection of the maker's for the step that needs one, as the page sends it."""
    key = APIKeyCredentials(
        provider="allquiet", title="Mine", api_key=SecretStr(uuid.uuid4().hex)
    )
    manager = IntegrationCredentialsManager().scoped(shared.org_id)
    await manager.create(shared.maker.user_id, key)
    graph = await api.get(
        f"/api/graphs/{shared.graph_id}?version=2", headers=shared.in_design()
    )
    [field] = graph.json()["credentials_input_schema"]["properties"]
    named = {"id": key.id, "provider": "allquiet", "type": "api_key", "title": "Mine"}
    return {field: named}


async def _schedules(
    api: httpx.AsyncClient, shared: Shared, headers: dict[str, str] | None = None
) -> list[dict]:
    answer = await api.get(
        f"/api/graphs/{shared.graph_id}/schedules",
        headers=headers or shared.in_design(),
    )
    assert answer.status_code == 200, answer.text
    return answer.json()


async def _listed(
    api: httpx.AsyncClient, shared: Shared, headers: dict[str, str] | None = None
) -> list[tuple[str, int]]:
    """Each schedule as its page gets it, with the version it is to run."""
    return [
        (each["id"], each["graph_version"])
        for each in await _schedules(api, shared, headers)
    ]


async def _stored(shared: Shared, person: Account) -> list[dict]:
    """What the scheduler holds of *person*'s schedules on the workflow."""
    return [
        each.model_dump(mode="json", include=set(GraphExecutionJobArgs.model_fields))
        for each in await get_scheduler_client().get_graph_execution_schedules(
            graph_id=shared.graph_id, user_id=person.user_id, include_paused=True
        )
    ]


async def _start(shared: Shared, person: Account | None = None) -> None:
    """The one schedule's time has come."""
    [stored] = await _stored(shared, person or shared.maker)
    await _execute_graph(**stored)


async def _runs(shared: Shared, team_id: str | None = None) -> list[int]:
    """The version of each run in the team, oldest first."""
    runs = await AgentGraphExecution.prisma().find_many(
        where={
            "agentGraphId": shared.graph_id,
            "organizationId": shared.org_id,
            "teamId": team_id or shared.design,
        },
        order={"createdAt": "asc"},
    )
    return [run.agentGraphVersion for run in runs]


def _before_each_start(
    mocker: MockerFixture, changes: list[Callable[[], Awaitable[None]]]
) -> list[int]:
    """Make the next of *changes* after a start has asked for its version, and before
    it is checked; the versions tried."""
    start = execution_utils.add_graph_execution
    tried: list[int] = []

    async def changed_first(**kwargs):
        tried.append(kwargs["graph_version"])
        if changes:
            await changes.pop(0)()
        return await start(**kwargs)

    mocker.patch.object(execution_utils, "add_graph_execution", changed_first)
    return tried
