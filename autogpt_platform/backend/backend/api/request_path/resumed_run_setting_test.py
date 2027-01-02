"""A run that is picked up again asks first if it did when it started, or if the
setting is on now. End to end through the real app and Postgres: a workflow, and one
that runs it, in a personal space and in a team. Only the queue is stubbed."""

import asyncio
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from prisma.enums import AgentExecutionStatus, ReviewStatus
from pydantic import BaseModel
from pytest_mock import MockerFixture

from backend.api.features.graph_executions.review import service as review_service
from backend.api.request_path.conftest import Account, Accounts
from backend.blocks.agent import AgentExecutorBlock
from backend.blocks.time_blocks import GetCurrentTimeBlock
from backend.data import execution as execution_db
from backend.data import graph as graph_db
from backend.data.db import prisma
from backend.data.execution import GraphExecutionEntry
from backend.data.human_review import (
    cancel_pending_reviews_for_execution,
    get_answered_runs_not_resumed,
    get_or_create_human_review,
)
from backend.data.org_credit import OrgCreditModel
from backend.executor import utils as execution_utils
from backend.util.exceptions import NotFoundError
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")

SETTING = "human_in_the_loop_safe_mode"


class Scene(BaseModel):
    """A person's workflow, and one that runs it as a step."""

    person: Account
    org_id: str
    team_id: str
    inner: str
    outer: str

    @property
    def headers(self) -> dict[str, str]:
        return self.person.headers(self.org_id, self.team_id)


class Queue(BaseModel):
    """The runs handed to the executor."""

    entries: list[GraphExecutionEntry] = []

    def next(self) -> GraphExecutionEntry:
        [entry] = self.entries
        self.entries.clear()
        return entry

    def of(self, run: GraphExecutionEntry) -> list[GraphExecutionEntry]:
        """What was handed on for *run*: the regular check picks up others too."""
        return [e for e in self.entries if e.graph_exec_id == run.graph_exec_id]


@pytest.fixture(autouse=True)
def every_run_in_one_round(monkeypatch: pytest.MonkeyPatch) -> None:
    """However many runs other tests left behind, a test's own is picked."""
    monkeypatch.setattr(review_service, "PICK_UPS_AT_ONCE", 10_000)


@pytest.fixture
def queue(mocker: MockerFixture) -> Queue:
    handed = Queue()

    async def publish(*, message: str, **_: Any) -> None:
        handed.entries.append(GraphExecutionEntry.model_validate_json(message))

    mocker.patch.object(OrgCreditModel, "get_credits", AsyncMock(return_value=1000))
    mocker.patch.object(
        execution_utils,
        "get_async_execution_queue",
        AsyncMock(return_value=MagicMock(publish_message=publish)),
    )
    return handed


@pytest_asyncio.fixture(loop_scope="session", params=["personal space", "team"])
async def scene(
    request: pytest.FixtureRequest,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    no_schedules: None,
) -> AsyncIterator[Scene]:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    person = await accounts.personal()
    org_id, team_id = person.org_id, person.team_id
    if request.param == "team":
        org_id, team_id = await accounts.team_org(person)
    made = Scene(person=person, org_id=org_id, team_id=team_id, inner="", outer="")
    clock = graph_db.Node(
        block_id=GetCurrentTimeBlock().id, input_default={"trigger": "now"}
    )
    made.inner = await _workflow(made, clock)
    inside = {
        "user_id": person.user_id,
        "graph_id": made.inner,
        "graph_version": 1,
        "inputs": {},
        "input_schema": {},
        "output_schema": {},
    }
    made.outer = await _workflow(
        made, graph_db.Node(block_id=AgentExecutorBlock().id, input_default=inside)
    )
    try:
        yield made
    finally:
        where = {"userId": person.user_id}
        await prisma.pendinghumanreview.delete_many(where=where)
        await prisma.agentgraphexecution.delete_many(where=where)


@pytest.mark.parametrize(
    ("started", "now", "asks"),
    [
        (True, True, True),
        (True, False, True),
        (False, False, False),
        (False, True, True),
    ],
)
async def test_a_resumed_run_keeps_asking_or_starts_to(
    api: httpx.AsyncClient,
    scene: Scene,
    queue: Queue,
    started: bool,
    now: bool,
    asks: bool,
) -> None:
    await _switch(api, scene, scene.outer, started)
    run = await _start(api, scene, queue)
    assert _asks(run) is started

    await _switch(api, scene, scene.outer, now)
    assert _asks(await _answered(api, scene, queue, run)) is asks

    # Kept from its start, not from the time it was picked up.
    await _switch(api, scene, scene.outer, False)
    assert _asks(await _answered(api, scene, queue, run)) is started


@pytest.mark.parametrize(
    ("started", "now", "asks"),
    [
        (True, True, True),
        (True, False, True),
        (False, False, False),
        (False, True, True),
    ],
)
async def test_a_resumed_sub_workflow_keeps_what_it_took_over(
    api: httpx.AsyncClient,
    scene: Scene,
    queue: Queue,
    monkeypatch: pytest.MonkeyPatch,
    started: bool,
    now: bool,
    asks: bool,
) -> None:
    """From the workflow that runs it. Its own setting is off."""
    await _switch(api, scene, scene.inner, False)
    await _switch(api, scene, scene.outer, started)
    nested = await _nested(scene, queue, monkeypatch, await _start(api, scene, queue))
    assert _asks(nested) is started

    await _switch(api, scene, scene.outer, now)
    assert _asks(await _answered(api, scene, queue, nested)) is asks


async def test_archiving_its_entry_changes_nothing_for_a_paused_run(
    api: httpx.AsyncClient, scene: Scene, queue: Queue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Beside a live entry for another version, which doesn't ask."""
    await _switch(api, scene, scene.inner, False)
    outer = await _start(api, scene, queue)
    nested = await _nested(scene, queue, monkeypatch, outer)
    entry = await prisma.libraryagent.find_first_or_raise(
        where={"agentGraphId": scene.outer}
    )
    owner = {"userId": entry.userId, "ownerType": entry.ownerType}
    place = {"organizationId": scene.org_id, "teamId": scene.team_id}
    newer = {"id": scene.outer, "version": 2, "name": "Outer", "description": ""}
    await prisma.agentgraph.create(data={**newer, **owner, **place})
    await prisma.libraryagent.create(
        data={
            "agentGraphId": scene.outer,
            "agentGraphVersion": 2,
            "settings": SafeJson({SETTING: False}),
            **owner,
            **place,
        }
    )
    await prisma.libraryagent.update(where={"id": entry.id}, data={"isArchived": True})

    assert _asks(await _answered(api, scene, queue, outer)) is True
    assert _asks(await _answered(api, scene, queue, nested)) is True


@pytest.mark.parametrize("now", [True, False])
@pytest.mark.parametrize("elsewhere", [True, False])
async def test_a_run_from_before_goes_by_the_setting_where_it_runs(
    api: httpx.AsyncClient,
    scene: Scene,
    queue: Queue,
    monkeypatch: pytest.MonkeyPatch,
    now: bool,
    elsewhere: bool,
) -> None:
    """Of the run it is nested in too, not by the person's setting for the same
    workflow in another space. It keeps the answer."""
    await _switch(api, scene, scene.inner, False)
    nested = await _nested(scene, queue, monkeypatch, await _start(api, scene, queue))
    await _forget(nested)
    await _switch(api, scene, scene.outer, now)
    if scene.org_id != scene.person.org_id:
        await prisma.libraryagent.create(
            data={
                "userId": scene.person.user_id,
                "agentGraphId": scene.outer,
                "agentGraphVersion": 1,
                "organizationId": scene.person.org_id,
                "teamId": scene.person.team_id,
                "settings": SafeJson({SETTING: elsewhere}),
            }
        )

    assert _asks(await _answered(api, scene, queue, nested)) is now
    assert await _kept(scene, nested) is now


@pytest.mark.parametrize("known", [True, False], ids=["kept", "from before"])
async def test_an_admins_requeue_keeps_it_too(
    api: httpx.AsyncClient, scene: Scene, queue: Queue, known: bool
) -> None:
    run = await _start(api, scene, queue)
    if not known:
        await _forget(run)
    await _switch(api, scene, scene.outer, False)

    await execution_utils.add_graph_execution(
        graph_id=run.graph_id,
        user_id=run.user_id,
        graph_exec_id=run.graph_exec_id,
        bypass_paywall=True,
        admin_requeue=True,
    )

    assert _asks(queue.next()) is known
    assert await _kept(scene, run) is known


@pytest.mark.parametrize("lookup", ["what it started with", "the setting now"])
async def test_a_run_whose_lookup_fails_is_resumed_later_and_once(
    api: httpx.AsyncClient,
    scene: Scene,
    queue: Queue,
    monkeypatch: pytest.MonkeyPatch,
    lookup: str,
) -> None:
    """It never goes on without asking because of an error. It started without, so
    that neither answer is known to be the safe one. The regular check picks it up."""
    await _switch(api, scene, scene.inner, False)
    await _switch(api, scene, scene.outer, False)
    nested = await _nested(scene, queue, monkeypatch, await _start(api, scene, queue))
    broken = AsyncMock(side_effect=RuntimeError("the database is away"))
    with monkeypatch.context() as away:
        if lookup == "the setting now":
            away.setattr(graph_db, "get_graph_settings", broken)
        else:
            away.setattr(execution_db, "get_started_safe_mode", broken)
        await _pause_and_answer(api, scene, nested)
        await _answered_before(nested, timedelta(minutes=5))
        await review_service.resume_answered_runs()

    # The answer and the check, for this run and the workflow around it: other tests
    # may have left some too.
    ours = {nested.graph_exec_id, scene.outer}
    looked_up = [{*c.args, *c.kwargs.values()} & ours for c in broken.await_args_list]
    assert len([each for each in looked_up if each]) == 2
    assert not queue.of(nested)
    assert await _status(nested) == AgentExecutionStatus.REVIEW

    await _switch(api, scene, scene.inner, True)
    # All three have read that it waits before any of them queues it.
    all_read, write = asyncio.Barrier(3), execution_db.update_graph_execution_stats

    async def together(**update: Any) -> Any:
        if update["graph_exec_id"] == nested.graph_exec_id:
            async with asyncio.timeout(30):
                await all_read.wait()
        return await write(**update)

    with monkeypatch.context() as raced:
        queueing = AsyncMock(side_effect=together)
        raced.setattr(execution_db, "update_graph_execution_stats", queueing)
        await asyncio.gather(*(review_service.resume_answered_runs() for _ in range(3)))
    tried = [call.kwargs["graph_exec_id"] for call in queueing.await_args_list]
    assert tried.count(nested.graph_exec_id) == 3
    assert not await _is_found(nested)
    [resumed] = queue.of(nested)
    assert _asks(resumed) is True


@pytest.mark.parametrize("why", ["just answered", "long ago", "one waits", "deleted"])
async def test_the_check_leaves_other_runs_alone(
    api: httpx.AsyncClient,
    scene: Scene,
    queue: Queue,
    monkeypatch: pytest.MonkeyPatch,
    why: str,
) -> None:
    run = await _start(api, scene, queue)
    await _answered_in_vain(api, scene, run, monkeypatch)
    await _answered_before(run, timedelta(minutes=5))
    assert await _is_found(run)

    if why == "just answered":
        await _answered_before(run, timedelta(0))
    if why == "long ago":
        await _answered_before(run, timedelta(days=8))
    if why == "one waits":
        await _pause(scene, run)
    if why == "deleted":
        await prisma.agentgraphexecution.update(
            where={"id": run.graph_exec_id}, data={"isDeleted": True}
        )

    assert not await _is_found(run)
    await review_service.resume_answered_runs()

    assert not queue.of(run)
    assert await _status(run) == AgentExecutionStatus.REVIEW


async def test_with_more_runs_than_fit_each_gets_its_turn(
    api: httpx.AsyncClient,
    scene: Scene,
    queue: Queue,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One that is refused every time doesn't hold up another."""
    # A time of their own keeps the runs of other tests out.
    ago, around = timedelta(days=3), timedelta(minutes=1)
    runs = [await _start(api, scene, queue) for _ in range(2)]
    for run in runs:
        await _answered_in_vain(api, scene, run, monkeypatch)
        await _answered_before(run, ago)

    picked: set[str] = set()
    for _ in range(100):
        [one] = await get_answered_runs_not_resumed(
            answered_for=ago - around, answered_within=ago + around, limit=1
        )
        picked.add(one.id)
        if len(picked) == 2:
            break

    assert picked == {run.graph_exec_id for run in runs}


@pytest.mark.parametrize(
    ("stop", "one_waits"),
    [("fails halfway", True), ("fails halfway", False), ("is done meanwhile", True)],
)
async def test_a_run_somebody_stops_isnt_started_again(
    api: httpx.AsyncClient,
    scene: Scene,
    queue: Queue,
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
    one_waits: bool,
) -> None:
    """Stopping it closes the reviews first. One has its answer, which stays."""
    run = await _start(api, scene, queue)
    await _answered_in_vain(api, scene, run, monkeypatch)
    if one_waits:
        await _pause(scene, run)
    stopping = execution_utils.stop_graph_execution(run.user_id, run.graph_exec_id)
    with monkeypatch.context() as patched:
        patched.setattr(execution_utils, "_publish_cancel", AsyncMock())
        if stop == "fails halfway":
            broken = AsyncMock(side_effect=RuntimeError("the database is away"))
            patched.setattr(execution_db, "update_graph_execution_status", broken)
            with pytest.raises(RuntimeError):
                await stopping
        else:
            await stopping
    await _answered_before(run, timedelta(minutes=5))

    assert not await _is_found(run)
    if stop == "fails halfway":
        await review_service.resume_answered_runs()
    else:
        await review_service._resume(
            run.user_id,
            run.graph_exec_id,
            run.graph_id,
            run.graph_version,
            run_scope=(scene.org_id, scene.team_id),
            organization_id=scene.org_id,
            team_id=scene.team_id,
        )

    assert not queue.of(run)
    ended = AgentExecutionStatus.TERMINATED
    halfway = AgentExecutionStatus.REVIEW
    assert await _status(run) == (halfway if stop == "fails halfway" else ended)
    answered = await prisma.pendinghumanreview.find_many(
        where={"graphExecId": run.graph_exec_id, "status": ReviewStatus.APPROVED}
    )
    assert len(answered) == 1


@pytest.mark.parametrize("meanwhile", ["a stop fails halfway", "it asks again"])
async def test_a_picked_run_is_left_alone_if_that_changed_before_its_turn(
    api: httpx.AsyncClient,
    scene: Scene,
    queue: Queue,
    monkeypatch: pytest.MonkeyPatch,
    meanwhile: str,
) -> None:
    run = await _start(api, scene, queue)
    await _answered_in_vain(api, scene, run, monkeypatch)
    await _answered_before(run, timedelta(minutes=5))
    find = review_service.get_answered_runs_not_resumed
    picked: list[str] = []

    async def then_changed(**asked: Any) -> Any:
        found = await find(**asked)
        if not picked:
            picked.extend(each.id for each in found)
            if meanwhile == "it asks again":
                await _pause(scene, run)
            else:
                await cancel_pending_reviews_for_execution(
                    run.graph_exec_id, run.user_id
                )
        return found

    monkeypatch.setattr(review_service, "get_answered_runs_not_resumed", then_changed)
    await review_service.resume_answered_runs()

    assert run.graph_exec_id in picked
    assert not queue.of(run)
    assert await _status(run) == AgentExecutionStatus.REVIEW


@pytest.mark.parametrize("goes_on", [False, True])
async def test_a_half_ended_run_is_ended_unless_it_just_went_on(
    api: httpx.AsyncClient,
    scene: Scene,
    queue: Queue,
    monkeypatch: pytest.MonkeyPatch,
    goes_on: bool,
) -> None:
    """Its steps were. Queued again, it would finish without the answered one."""
    run = await _start(api, scene, queue)
    await _answered_in_vain(api, scene, run, monkeypatch)
    await _answered_before(run, timedelta(minutes=5))
    await prisma.agentnodeexecution.update_many(
        where={"agentGraphExecutionId": run.graph_exec_id},
        data={"executionStatus": AgentExecutionStatus.TERMINATED},
    )
    await prisma.agentgraphexecution.update(
        where={"id": run.graph_exec_id},
        data={"stats": SafeJson({"is_dry_run": True, "cost": 7})},
    )
    events = MagicMock(publish=AsyncMock())
    monkeypatch.setattr(review_service, "get_async_execution_event_bus", lambda: events)
    read, running = review_service.get_graph_execution, AgentExecutionStatus.RUNNING

    async def then_goes_on(**asked: Any) -> Any:
        stored = await read(**asked)
        if goes_on and asked["execution_id"] == run.graph_exec_id:
            await prisma.agentgraphexecution.update(
                where={"id": run.graph_exec_id}, data={"executionStatus": running}
            )
        return stored

    monkeypatch.setattr(review_service, "get_graph_execution", then_goes_on)
    await review_service.resume_answered_runs()
    await review_service.resume_answered_runs()

    assert not queue.of(run)
    told = [call.args[0] for call in events.publish.await_args_list]
    if goes_on:
        assert run.graph_exec_id not in [each.id for each in told]
        assert await _status(run) == running
        return
    [ended] = [each for each in told if each.id == run.graph_exec_id]
    assert ended.status == AgentExecutionStatus.TERMINATED
    assert "couldn't go on after its last answer" in ended.stats.error
    # The rest is kept, that it was a dry run included.
    assert (ended.is_dry_run, ended.stats.cost) == (True, 7)


async def test_the_api_doesnt_show_it(
    api: httpx.AsyncClient, scene: Scene, queue: Queue
) -> None:
    run = await _start(api, scene, queue)
    assert await _kept(scene, run) is True

    shown = await api.get(
        f"/api/graphs/{run.graph_id}/executions/{run.graph_exec_id}",
        headers=scene.headers,
    )

    assert shown.status_code == 200, shown.text
    assert "safe_mode" not in shown.text and "SafeMode" not in shown.text


async def test_another_persons_run_isnt_read(
    api: httpx.AsyncClient, accounts: Accounts, scene: Scene, queue: Queue
) -> None:
    run = await _start(api, scene, queue)
    other = await accounts.personal()

    with pytest.raises(NotFoundError):
        await execution_db.get_started_safe_mode(other.user_id, run.graph_exec_id)


async def _workflow(scene: Scene, step: graph_db.Node) -> str:
    """One the person made there, with the entry that saving it adds."""
    graph = await graph_db.create_graph(
        graph_db.make_graph_model(
            graph_db.Graph(name="Brief", description="", nodes=[step]),
            scene.person.user_id,
        ),
        scene.person.user_id,
        organization_id=scene.org_id,
        team_id=scene.team_id,
    )
    row = await prisma.agentgraph.find_first_or_raise(where={"id": graph.id})
    await prisma.libraryagent.create(
        data={
            "userId": row.userId,
            "ownerType": row.ownerType,
            "agentGraphId": graph.id,
            "agentGraphVersion": 1,
            "organizationId": scene.org_id,
            "teamId": scene.team_id,
        }
    )
    return graph.id


async def _switch(
    api: httpx.AsyncClient, scene: Scene, graph_id: str, asks: bool
) -> None:
    saved = await api.patch(
        f"/api/graphs/{graph_id}/settings",
        json={SETTING: asks},
        headers=scene.headers,
    )
    assert saved.status_code == 200, saved.text


async def _start(
    api: httpx.AsyncClient, scene: Scene, queue: Queue
) -> GraphExecutionEntry:
    started = await api.post(
        f"/api/graphs/{scene.outer}/execute/1",
        json={"inputs": {}, "credentials_inputs": {}},
        headers=scene.headers,
    )
    assert started.status_code == 200, started.text
    return queue.next()


async def _nested(
    scene: Scene,
    queue: Queue,
    monkeypatch: pytest.MonkeyPatch,
    outer: GraphExecutionEntry,
) -> GraphExecutionEntry:
    """The run that the outer one's step starts."""

    async def finished(*_: Any, **__: Any) -> AsyncIterator[tuple[str, Any]]:
        return
        yield

    monkeypatch.setattr(AgentExecutorBlock, "_run", finished)
    step = await prisma.agentnode.find_first_or_raise(
        where={"agentGraphId": scene.outer}
    )
    async for _ in AgentExecutorBlock().run(
        AgentExecutorBlock.Input.model_validate(step.constantInput),
        graph_exec_id=outer.graph_exec_id,
        execution_context=outer.execution_context,
    ):
        pass
    return queue.next()


async def _answered(
    api: httpx.AsyncClient, scene: Scene, queue: Queue, run: GraphExecutionEntry
) -> GraphExecutionEntry:
    """The run as it goes on after a step of it asked and was answered."""
    await _pause_and_answer(api, scene, run)
    resumed = queue.next()
    assert resumed.graph_exec_id == run.graph_exec_id
    return resumed


async def _answered_in_vain(
    api: httpx.AsyncClient,
    scene: Scene,
    run: GraphExecutionEntry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The answer is saved, but the run isn't queued again."""
    with monkeypatch.context() as broken:
        away = AsyncMock(side_effect=RuntimeError("the database is away"))
        broken.setattr(review_service, "add_graph_execution", away)
        await _pause_and_answer(api, scene, run)
    assert await _status(run) == AgentExecutionStatus.REVIEW


async def _answered_before(run: GraphExecutionEntry, ago: timedelta) -> None:
    await prisma.pendinghumanreview.update_many(
        where={"graphExecId": run.graph_exec_id},
        data={"reviewedAt": datetime.now(timezone.utc) - ago},
    )


async def _is_found(run: GraphExecutionEntry) -> bool:
    """By the query of the regular check, whatever is done with it then."""
    found = await get_answered_runs_not_resumed(
        answered_for=review_service.PICK_UP_AFTER,
        answered_within=review_service.PICK_UP_WITHIN,
        limit=10_000,
    )
    return run.graph_exec_id in [each.id for each in found]


async def _status(run: GraphExecutionEntry) -> AgentExecutionStatus:
    row = await prisma.agentgraphexecution.find_unique_or_raise(
        where={"id": run.graph_exec_id}
    )
    return row.executionStatus


async def _pause_and_answer(
    api: httpx.AsyncClient, scene: Scene, run: GraphExecutionEntry
) -> None:
    """A step of the run asks, as it does when it runs, and gets its answer."""
    review = await _pause(scene, run)
    answer = await api.post(
        "/api/review/action",
        json={"reviews": [{"node_exec_id": review, "approved": True}]},
        headers=scene.headers,
    )
    assert answer.status_code == 200, answer.text


async def _pause(scene: Scene, run: GraphExecutionEntry) -> str:
    """The review that waits for an answer."""
    step = await prisma.agentnodeexecution.create(
        data={
            "agentGraphExecutionId": run.graph_exec_id,
            "agentNodeId": (
                await prisma.agentnode.find_first_or_raise(
                    where={"agentGraphId": run.graph_id}
                )
            ).id,
            "executionStatus": AgentExecutionStatus.REVIEW,
        }
    )
    await prisma.agentgraphexecution.update(
        where={"id": run.graph_exec_id},
        data={"executionStatus": AgentExecutionStatus.REVIEW},
    )
    await get_or_create_human_review(
        user_id=run.user_id,
        node_exec_id=step.id,
        input_data={"brief": "This week"},
        message="Send it?",
        editable=False,
        graph_exec_id=run.graph_exec_id,
        graph_id=run.graph_id,
        graph_version=run.graph_version,
        organization_id=scene.org_id,
        team_id=scene.team_id,
    )
    return step.id


async def _forget(run: GraphExecutionEntry) -> None:
    """As a run queued before runs kept it."""
    await prisma.agentgraphexecution.update(
        where={"id": run.graph_exec_id}, data={"humanInTheLoopSafeMode": None}
    )


async def _kept(scene: Scene, run: GraphExecutionEntry) -> bool | None:
    return await execution_db.get_started_safe_mode(
        scene.person.user_id, run.graph_exec_id
    )


def _asks(run: GraphExecutionEntry) -> bool:
    return run.execution_context.human_in_the_loop_safe_mode
