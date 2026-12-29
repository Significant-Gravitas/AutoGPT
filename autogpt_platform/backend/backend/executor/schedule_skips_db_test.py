"""A schedule whose key was removed is kept, and its owner hears once (#17245).

The schedule stays and skips its runs, and its owner gets one alert. These
fire the stored schedule the way APScheduler does, through the job function,
against the real scheduler service, database and alert engine. Only the email's
delivery is stubbed, so what would be sent is what is checked.
"""

import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from prisma.actions import AgentGraphExecutionActions
from prisma.enums import AlertCause, AlertConditionStatus
from prisma.models import AgentGraphExecution, AlertCondition
from pydantic import SecretStr

from backend.api.features.library.db import get_library_agent_id_by_graph_id
from backend.api.model import CreateGraph
from backend.blocks.allquiet.incidents import AllQuietCreateIncidentBlock
from backend.blocks.branching import ComparisonOperator, ConditionBlock
from backend.blocks.io import AgentInputBlock
from backend.data.alerts import get_briefing_alert_conditions, raise_alert_condition
from backend.data.execution import get_graph_executions, get_schedules_run_since
from backend.data.graph import Graph, GraphModel, Link, Node
from backend.data.model import APIKeyCredentials, CredentialsMetaInput
from backend.data.user import get_or_create_user
from backend.executor import schedule_skips
from backend.executor.scheduler import (
    GraphExecutionJobArgs,
    GraphExecutionJobInfo,
    SchedulerClient,
    _execute_graph,
)
from backend.integrations.credentials_store import IntegrationCredentialsStore
from backend.notifications import alerts as alert_engine
from backend.notifications import briefing_runner
from backend.util.clients import get_scheduler_client
from backend.util.exceptions import NotFoundError
from backend.util.test import SpinTestServer


@pytest.fixture(autouse=True)
def _no_owed_releases():
    """Releases a run here owes are this test's: none is left for the next."""
    with patch.dict(schedule_skips._unreleased, clear=True):
        yield


@pytest.fixture(autouse=True)
def _deadlines_past_a_slow_runner():
    """The notice calls' and the send check's deadlines, at a minute here.
    These tests make real calls to the scheduler and the database, which a
    loaded runner can take seconds over, and a deadline that cut a slow one
    would turn it into a lost answer. ``schedule_skips_test`` and
    ``alerts_test`` check each deadline itself, against a call that never
    answers."""
    with (
        patch.object(schedule_skips, "_NOTICE_CALL_TIMEOUT_S", 60.0),
        patch.object(alert_engine, "CURRENT_CHECK_TIMEOUT_SECONDS", 60),
    ):
        yield


@pytest.mark.asyncio(loop_scope="session")
async def test_the_run_lookup_answers_each_schedule_in_one_read(
    mocker,
    server: SpinTestServer,
):
    """Several schedules in one call, each against its own time, in one
    grouped query: a run after the time counts, one before it doesn't, a
    schedule with no run is no match, and another owner's runs never
    count."""
    async with _a_schedule_on_a_key(server) as (owner, graph, schedule, field, store):
        await _fire(owner, graph)
        [run] = await get_graph_executions(graph_id=graph.id, user_id=owner)
        row = await AgentGraphExecution.prisma().find_unique(where={"id": run.id})
        assert row is not None and row.scheduleId == schedule.id
        started = row.createdAt
        just_before, just_after = (
            started - timedelta(seconds=1),
            started + timedelta(seconds=1),
        )

        grouped = mocker.spy(AgentGraphExecutionActions, "group_by")
        ran = await get_schedules_run_since(
            owner,
            [
                (schedule.id, just_before),
                (schedule.id, just_after),
                ("a-schedule-with-no-runs", just_before),
            ],
        )
        assert grouped.call_count == 1
        elsewhere = await get_schedules_run_since(
            str(uuid.uuid4()), [(schedule.id, just_before)]
        )

    assert ran == [True, False, False]
    assert elsewhere == [False]
    assert await get_schedules_run_since(owner, []) == []


@pytest.mark.asyncio(loop_scope="session")
async def test_a_schedule_whose_key_was_removed_is_kept_and_its_owner_told_once(
    server: SpinTestServer,
):
    async with _a_schedule_on_a_key(server) as (owner, graph, schedule, field, store):
        removed = schedule.input_credentials[field]
        await store.delete_creds_by_id(owner, removed.id)

        # The first run after the removal: no run, the schedule kept.
        await _fire(owner, graph)
        assert [s.id for s in await _schedules(owner, graph)] == [schedule.id]
        assert await get_graph_executions(graph_id=graph.id, user_id=owner) == []

        # One alert reaches its owner, naming the key and opening the schedule.
        [email] = await _flush_alerts(owner)
        # The Library entry in the workspace the schedule runs in.
        library_agent_id = await get_library_agent_id_by_graph_id(
            owner, graph.id, schedule.organization_id or None, schedule.team_id
        )
        assert library_agent_id is not None
        assert email.data.primary.subject == (
            f"{graph.name} is skipping its scheduled runs: the key it used was "
            "removed"
        )
        assert email.data.primary.preheader == (
            "The All Quiet key “Work” that its schedule “Morning run” ran on was "
            "removed."
        )
        assert email.data.primary.cta_url.endswith(
            f"/library/agents/{library_agent_id}"
            f"?activeTab=scheduled&activeItem={schedule.id}"
        )

        # The next run fails the same way and tells them nothing more.
        await _fire(owner, graph)
        assert await _flush_alerts(owner) == []
        assert [row.status for row in await _alerts(owner)] == [
            AlertConditionStatus.SENT
        ]

        # Given another key, the next run starts.
        async with _an_api_key(owner, store, "Spare") as spare:
            await get_scheduler_client().update_execution_schedule(
                schedule_id=schedule.id,
                user_id=owner,
                input_credentials={field: _meta(spare)},
            )
            await _fire(owner, graph)

            [run] = await get_graph_executions(graph_id=graph.id, user_id=owner)
            assert run.trigger_ref == schedule.id
            [edited] = await _schedules(owner, graph)
            assert edited.runs_skipped is None
            # The emailed alert is out of date: no Briefing carries it.
            assert await _carried_by_a_briefing(owner) == []
            assert [row.status for row in await _alerts(owner)] == [
                AlertConditionStatus.RESOLVED
            ]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_key_store_that_cannot_be_read_at_fire_time_tells_no_one(
    server: SpinTestServer,
):
    """The store, or the call to it, fails as the run fires: no key is known
    to be unusable, so the run fails that attempt and the schedule waits for
    its next tick, with no notice and no alert. The key was fine all along:
    once the store answers, the run starts."""
    async with _a_schedule_on_a_key(server) as (owner, graph, schedule, _, _):
        unreachable = ConnectionError("the database manager is unreachable")
        with patch.object(
            IntegrationCredentialsStore,
            "get_all_creds",
            AsyncMock(side_effect=unreachable),
        ):
            await _fire(owner, graph)

        [kept] = await _schedules(owner, graph)
        assert kept.id == schedule.id and kept.runs_skipped is None
        assert await _alerts(owner) == []
        assert await get_graph_executions(graph_id=graph.id, user_id=owner) == []

        await _fire(owner, graph)

        [run] = await get_graph_executions(graph_id=graph.id, user_id=owner)
        assert run.trigger_ref == schedule.id


@pytest.mark.parametrize("confirm", ["answers", "fails", "is never sent"])
@pytest.mark.asyncio(loop_scope="session")
async def test_a_run_that_starts_again_keeps_the_alert_from_being_sent(
    server: SpinTestServer, confirm: str
):
    """The key comes back (added again, say), and the next run starts and
    releases the notice. The alert still waiting out its debounce is never
    sent: the alert pass finds the run, and the notice released, and resolves
    it. So too after a skipped run whose confirm failed, or that the scheduler
    stopped under before its confirm."""
    async with _a_schedule_on_a_key(server) as (owner, graph, schedule, field, store):
        key = schedule.input_credentials[field]
        stored_key = await store.get_creds_by_id(owner, key.id)
        assert stored_key is not None
        await store.delete_creds_by_id(owner, key.id)

        with (
            patch(
                "backend.executor.schedule_skips.get_scheduler_client",
                return_value=_ConfirmLost(get_scheduler_client(), confirm),
            )
            if confirm != "answers"
            else nullcontext()
        ):
            if confirm == "is never sent":
                with pytest.raises(_Stopped):
                    await _fire(owner, graph)
            else:
                await _fire(owner, graph)
        assert [s.id for s in await _schedules(owner, graph)] == [schedule.id]
        [skipped] = await _schedules(owner, graph)
        assert skipped.runs_skipped is not None
        assert skipped.runs_skipped.state == (
            "told" if confirm == "answers" else "raising"
        )
        assert [row.status for row in await _alerts(owner)] == [
            AlertConditionStatus.PENDING
        ]

        await store.add_creds(owner, stored_key)
        await _fire(owner, graph)

        [run] = await get_graph_executions(graph_id=graph.id, user_id=owner)
        assert run.trigger_ref == schedule.id
        [resumed] = await _schedules(owner, graph)
        assert resumed.runs_skipped is not None
        assert resumed.runs_skipped.state == "released"
        assert resumed.skipped_runs is None
        assert await _flush_alerts(owner) == []
        assert [row.status for row in await _alerts(owner)] == [
            AlertConditionStatus.RESOLVED
        ]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_confirm_whose_answers_were_all_lost_still_tells_the_owner(
    server: SpinTestServer,
):
    """The confirm marks the notice told and every answer to it is lost. The
    run leaves its alert, which the notice names, so its owner is emailed
    once, and the next run, failing the same way, tells them nothing more."""
    async with _a_schedule_on_a_key(server) as (owner, graph, schedule, field, store):
        await store.delete_creds_by_id(owner, schedule.input_credentials[field].id)
        with patch(
            "backend.executor.schedule_skips.get_scheduler_client",
            return_value=_ConfirmLost(get_scheduler_client(), "lands"),
        ):
            await _fire(owner, graph)
        [skipped] = await _schedules(owner, graph)
        assert skipped.runs_skipped is not None
        assert skipped.runs_skipped.state == "told"
        assert [row.status for row in await _alerts(owner)] == [
            AlertConditionStatus.PENDING
        ]

        [email] = await _flush_alerts(owner)
        assert email.data.primary.subject.endswith("the key it used was removed")
        await _fire(owner, graph)

        assert await _flush_alerts(owner) == []
        assert [row.status for row in await _alerts(owner)] == [
            AlertConditionStatus.SENT
        ]


@pytest.mark.parametrize(
    "out_of_date", ["for a generation the notice doesn't name", "after a delete"]
)
@pytest.mark.asyncio(loop_scope="session")
async def test_an_alert_raised_out_of_step_with_its_notice_is_never_sent(
    server: SpinTestServer, out_of_date: str
):
    """A raise for a generation the notice doesn't name (one a newer problem
    replaced, say), or one that lands after the schedule was deleted: the
    alert pass asks the scheduler first, resolves the alert, and sends
    nothing about it."""
    async with _a_schedule_on_a_key(server) as (owner, graph, schedule, field, store):
        await store.delete_creds_by_id(owner, schedule.input_credentials[field].id)
        await _fire(owner, graph)
        [told] = await _alerts(owner)
        if out_of_date == "after a delete":
            await get_scheduler_client().delete_schedule(
                schedule_id=schedule.id, user_id=owner
            )
            late_key = told.causeKey
        else:
            late_key = f"schedule_skipped:{schedule.id}:{uuid.uuid4().hex}"
        await raise_alert_condition(
            owner, AlertCause.SCHEDULE_SKIPPED, late_key, dict(told.data)
        )

        emails = await _flush_alerts(owner)

        statuses = {row.causeKey: row.status for row in await _alerts(owner)}
        assert statuses[late_key] == AlertConditionStatus.RESOLVED
        if out_of_date == "after a delete":
            assert emails == []
        else:
            [email] = emails
            assert email.data.also == []
            assert statuses[told.causeKey] == AlertConditionStatus.SENT


@pytest.mark.parametrize("lost", ["mark_runs_skipped", "confirm_runs_skipped"])
@pytest.mark.asyncio(loop_scope="session")
async def test_a_notice_write_whose_answer_is_lost_is_sent_again_by_the_real_client(
    server: SpinTestServer, lost: str
):
    """The write reaches the scheduler and lands, and its answer is lost on
    the way back. The run's own retrying client sends it again; the write
    meets its committed first try and answers as that did, so the run ends as
    one that lost nothing, its owner told once."""
    async with _a_schedule_on_a_key(server) as (owner, graph, schedule, field, store):
        await store.delete_creds_by_id(owner, schedule.input_credentials[field].id)
        post = httpx.AsyncClient.post
        sent: list[str] = []

        async def answer_lost_once(client, url, *args, **kwargs):
            response = await post(client, url, *args, **kwargs)
            if url == lost:
                sent.append(url)
                if len(sent) == 1:
                    raise httpx.ReadTimeout("the answer was lost on the way back")
            return response

        with patch.object(httpx.AsyncClient, "post", answer_lost_once):
            await _fire(owner, graph)

        assert sent == [lost, lost]
        [skipped] = await _schedules(owner, graph)
        assert skipped.runs_skipped is not None
        assert skipped.runs_skipped.state == "told"
        [email] = await _flush_alerts(owner)
        assert email.data.primary.subject.endswith("the key it used was removed")


@pytest.mark.asyncio(loop_scope="session")
async def test_an_alert_a_run_outlived_is_never_sent_though_its_release_was_lost(
    server: SpinTestServer,
):
    """The key comes back and the next fire starts a run, but its release of
    the notice is lost, so the notice still says told. The alert pass finds
    that run in the database, created after the alert: the alert is resolved
    and never sent, and the notice released, as the run would have."""
    async with _a_schedule_on_a_key(server) as (owner, graph, schedule, field, store):
        key = schedule.input_credentials[field]
        stored_key = await store.get_creds_by_id(owner, key.id)
        assert stored_key is not None
        await store.delete_creds_by_id(owner, key.id)
        await _fire(owner, graph)
        await store.add_creds(owner, stored_key)
        with patch(
            "backend.executor.schedule_skips.get_scheduler_client",
            return_value=_ReleaseLost(get_scheduler_client()),
        ):
            await _fire(owner, graph)
        [run] = await get_graph_executions(graph_id=graph.id, user_id=owner)
        [told] = await _schedules(owner, graph)
        assert told.runs_skipped is not None and told.runs_skipped.state == "told"

        assert await _flush_alerts(owner) == []

        assert [row.status for row in await _alerts(owner)] == [
            AlertConditionStatus.RESOLVED
        ]
        [released] = await _schedules(owner, graph)
        assert released.runs_skipped is not None
        assert released.runs_skipped.state == "released"


@pytest.mark.asyncio(loop_scope="session")
async def test_a_problem_back_after_a_run_that_could_not_release_tells_again(
    server: SpinTestServer,
):
    """The owner is emailed about the removed key. It comes back, a run
    starts and its release of the notice is lost; then it is removed again.
    The next skip sends the release that run owes first, so it starts a new
    period, and the owner is emailed about it."""
    async with _a_schedule_on_a_key(server) as (owner, graph, schedule, field, store):
        key = schedule.input_credentials[field]
        stored_key = await store.get_creds_by_id(owner, key.id)
        assert stored_key is not None
        await store.delete_creds_by_id(owner, key.id)
        await _fire(owner, graph)
        [first] = await _flush_alerts(owner)
        await store.add_creds(owner, stored_key)
        with patch(
            "backend.executor.schedule_skips.get_scheduler_client",
            return_value=_ReleaseLost(get_scheduler_client()),
        ):
            await _fire(owner, graph)
        await store.delete_creds_by_id(owner, key.id)

        await _fire(owner, graph)

        [again] = await _flush_alerts(owner)
        assert again.data.primary.subject == first.data.primary.subject
        [skipping] = await _schedules(owner, graph)
        assert skipping.runs_skipped is not None
        assert skipping.runs_skipped.state == "told"
        # The first alert is out of date: the next Briefing carries this one.
        current = f"schedule_skipped:{schedule.id}:{skipping.runs_skipped.generation}"
        assert await _carried_by_a_briefing(owner) == [current]


class _ReleaseLost:
    """The scheduler client, but a run's release of its notice never lands,
    as on a connection lost every time it is sent."""

    def __init__(self, client: SchedulerClient) -> None:
        self.client = client

    async def mark_runs_skipped(self, **kwargs) -> bool:
        return await self.client.mark_runs_skipped(**kwargs)

    async def confirm_runs_skipped(self, **kwargs) -> bool:
        return await self.client.confirm_runs_skipped(**kwargs)

    async def release_runs_skipped(self, **kwargs) -> bool:
        raise ConnectionError("the release was lost on the way")


class _Stopped(BaseException):
    """The scheduler stopping under the run: nothing after it runs."""


class _ConfirmLost:
    """The scheduler client, but every confirm of a notice is lost: it
    ``fails``, as on a dropped connection; it ``is never sent``, as when the
    scheduler stops under the run; or it ``lands``, and every answer to it is
    lost."""

    def __init__(self, client: SchedulerClient, how: str) -> None:
        self.client = client
        self.how = how

    async def mark_runs_skipped(self, **kwargs) -> bool:
        return await self.client.mark_runs_skipped(**kwargs)

    async def confirm_runs_skipped(self, **kwargs) -> bool:
        if self.how == "fails":
            raise ConnectionError("the confirm was lost on the way")
        if self.how == "lands":
            await self.client.confirm_runs_skipped(**kwargs)
            raise ConnectionError("every answer to the confirm was lost")
        raise _Stopped()


@asynccontextmanager
async def _a_schedule_on_a_key(
    server: SpinTestServer,
) -> AsyncIterator[
    tuple[str, GraphModel, GraphExecutionJobInfo, str, IntegrationCredentialsStore]
]:
    """A new owner's daily schedule of a workflow whose step runs on their
    All Quiet key "Work"."""
    # Untimed: the scheduler may still be starting.
    await get_scheduler_client(should_retry=True).health_check_async()
    owner = str(uuid.uuid4())
    await get_or_create_user({"sub": owner, "email": f"{owner}@example.com"})
    store = IntegrationCredentialsStore()
    async with _an_api_key(owner, store, "Work") as key:
        graph = await server.agent_server.test_create_graph(
            create_graph=CreateGraph(graph=_a_gated_key_step()), user_id=owner
        )
        [field] = graph.credentials_input_schema["properties"]
        # Half a day off, so it can't come due before it is paused.
        hour = (datetime.now(timezone.utc).hour + 12) % 24
        schedule = await get_scheduler_client().add_execution_schedule(
            user_id=owner,
            graph_id=graph.id,
            graph_version=graph.version,
            cron=f"0 {hour} * * *",
            input_data={"title": "Checkout is down"},
            input_credentials={field: _meta(key)},
            name="Morning run",
            user_timezone="UTC",
        )
        try:
            # Paused, so the scheduler never fires it: `_fire` is its only run.
            assert await get_scheduler_client().pause_schedule(
                schedule.id, user_id=owner
            )
            yield owner, graph, schedule, field, store
        finally:
            try:
                await get_scheduler_client().delete_schedule(schedule.id, user_id=owner)
            except NotFoundError:
                pass  # A run deleted it already, which these tests fail on.
            finally:
                # The owner's rows stay with the owner, which the shared
                # database keeps: its alerts would outlive the test.
                await AlertCondition.prisma().delete_many(where={"userId": owner})


def _a_gated_key_step() -> Graph:
    """An All Quiet step behind a condition never met: each run passes the
    checks on its key, then ends without calling All Quiet."""
    title = Node(block_id=AgentInputBlock().id, input_default={"name": "title"})
    gate = Node(
        block_id=ConditionBlock().id,
        input_default={"operator": ComparisonOperator.EQUAL.value, "value2": "never"},
    )
    incident = Node(block_id=AllQuietCreateIncidentBlock().id)
    links = [
        Link(
            source_id=title.id,
            sink_id=gate.id,
            source_name="result",
            sink_name="value1",
        ),
        Link(
            source_id=gate.id,
            sink_id=incident.id,
            source_name="yes_output",
            sink_name="title",
        ),
    ]
    return Graph(
        name="Incident on a key",
        description="",
        nodes=[title, gate, incident],
        links=links,
    )


@asynccontextmanager
async def _an_api_key(
    owner: str, store: IntegrationCredentialsStore, title: str
) -> AsyncIterator[APIKeyCredentials]:
    key = APIKeyCredentials(
        id=str(uuid.uuid4()),
        provider="allquiet",
        api_key=SecretStr("not-a-real-key"),
        title=title,
        expires_at=None,
    )
    await store.add_creds(owner, key)
    try:
        yield key
    finally:
        await store.delete_creds_by_id(owner, key.id)


def _meta(key: APIKeyCredentials) -> CredentialsMetaInput:
    return CredentialsMetaInput.model_validate(
        {"id": key.id, "provider": key.provider, "type": key.type, "title": key.title}
    )


async def _schedules(owner: str, graph: GraphModel) -> list[GraphExecutionJobInfo]:
    return [
        schedule
        for schedule in await get_scheduler_client().get_execution_schedules(
            graph_id=graph.id, user_id=owner, include_paused=True
        )
        if isinstance(schedule, GraphExecutionJobInfo)
    ]


async def _fire(owner: str, graph: GraphModel) -> None:
    """Run the stored schedule's job the way APScheduler does: with the
    kwargs it stores, read fresh."""
    [stored] = await _schedules(owner, graph)
    await _execute_graph(
        **stored.model_dump(
            mode="json", include=set(GraphExecutionJobArgs.model_fields)
        )
    )


async def _flush_alerts(owner: str) -> list:
    """The alert pass for one owner, past its debounce: the emails it sends."""
    deliver = AsyncMock(return_value=True)
    await briefing_runner._flush_user_alerts(owner, f"alerts-{uuid.uuid4()}", deliver)
    return [call.args[0] for call in deliver.await_args_list]


async def _carried_by_a_briefing(owner: str) -> list[str]:
    """The owner's alerts their next Briefing would carry: those it hasn't,
    checked by the alert engine right before it builds one, which resolves
    the rest."""
    unbriefed = await get_briefing_alert_conditions(owner)
    return [row.cause_key for row in await alert_engine.still_current(unbriefed)]


async def _alerts(owner: str) -> list[AlertCondition]:
    return await AlertCondition.prisma().find_many(where={"userId": owner})
