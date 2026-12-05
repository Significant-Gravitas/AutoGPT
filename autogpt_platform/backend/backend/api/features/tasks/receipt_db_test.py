"""The trial-end receipt on the Home feed, against the real database: its
counts match the task records over the trial, and it is there only in the
trial's last day, only for an account with tasks on."""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest
from prisma.enums import ExpertTaskStatus
from prisma.models import ChatSession, ExpertTask, ExpertTaskLink

from backend.data import expert_task_reads, expert_tasks
from backend.data.expert_task_fixtures import new_chat, new_expert, task_draft
from backend.executor.scheduler import CopilotTurnJobInfo

from . import receipt, sources
from .receipt_fixtures import OFFER, save_trial

pytestmark = pytest.mark.asyncio(loop_scope="session")

_LAST_DAY = timedelta(hours=6)
# The feed counts the week's finished tasks for everyone; these are the
# receipt's own reads.
_RECEIPT_READS = (
    "count_scheduled_tasks",
    "count_tasks_started",
    "has_tasks",
    "list_finished_since",
    "list_scheduled_tasks",
)


async def _task(
    user_id: str,
    status: ExpertTaskStatus,
    *,
    expert_id: str | None = None,
    title: str = "Plan the trip",
    **fields,
) -> str:
    chat = await new_chat(user_id, expert_id)
    task = await expert_tasks.create_expert_task(
        task_draft(user_id, chat, title=title, expert_id=expert_id)
    )
    await ExpertTask.prisma().update(
        where={"id": task.id}, data={"status": status, **fields}
    )
    return task.id


async def _feed(client_for, user_id: str) -> dict:
    async with client_for(user_id) as client:
        response = await client.get("/api/tasks/home")
    assert response.status_code == 200
    return response.json()


async def test_an_active_week_counts_what_the_task_records_say(
    user_id, other_user_id, client_for, tasks_on
):
    trial = await save_trial(user_id, ends_in=_LAST_DAY)
    assert trial.started_at is not None
    expert = await new_expert(user_id)
    days_in = [trial.started_at + timedelta(days=day) for day in (1, 3, 5)]
    finished = [
        await _task(
            user_id,
            ExpertTaskStatus.DONE,
            expert_id=expert,
            title=f"Week task {n}",
            finishedAt=day,
        )
        for n, day in enumerate(days_in)
    ]
    # Finished before the trial began: not this trial's work.
    await _task(
        user_id,
        ExpertTaskStatus.DONE,
        finishedAt=trial.started_at - timedelta(hours=1),
        createdAt=trial.started_at - timedelta(days=2),
    )
    repeats = await _task(user_id, ExpertTaskStatus.SCHEDULED, title="Daily digest")
    reset = await _task(user_id, ExpertTaskStatus.SCHEDULED, title="Gone")
    await _archive_chat_of(reset, user_id)
    await _task(user_id, ExpertTaskStatus.NEEDS_YOU)
    # Someone else's week is not this one's.
    await _task(other_user_id, ExpertTaskStatus.DONE, finishedAt=days_in[0])
    await _task(other_user_id, ExpertTaskStatus.SCHEDULED)

    feed = await _feed(client_for, user_id)

    shown = feed["receipt"]
    assert shown is not None
    assert shown["finished"] == 3
    assert shown["scheduled"] == 1
    assert shown["started"] == 6
    assert shown["has_had_task"] is True
    # Newest first: the card shows the newest few, the sheet all of them.
    assert [task["id"] for task in shown["finished_tasks"]] == finished[::-1]
    assert [task["title"] for task in shown["finished_tasks"]][0] == "Week task 2"
    assert all(task["expert"]["id"] == expert for task in shown["finished_tasks"])
    assert [task["id"] for task in shown["scheduled_tasks"]] == [repeats]
    assert shown["starter"] is None
    assert _at(shown["ends_at"]) == trial.ends_at
    assert _at(shown["started_at"]) == trial.started_at
    assert shown["duration_days"] == OFFER.duration_days
    assert shown["plan"] == {
        "tier": OFFER.tier,
        "billing_cycle": OFFER.billing_cycle,
        "unit_amount": OFFER.unit_amount,
        "currency": OFFER.currency,
    }


async def test_the_counts_go_past_the_rows_the_receipt_lists(
    user_id, client_for, tasks_on, mocker
):
    mocker.patch.object(receipt, "LISTED", 2)
    trial = await save_trial(user_id, ends_in=_LAST_DAY)
    assert trial.started_at is not None
    ids = [
        await _task(
            user_id,
            ExpertTaskStatus.DONE,
            finishedAt=trial.started_at + timedelta(hours=n + 1),
        )
        for n in range(4)
    ]

    shown = (await _feed(client_for, user_id))["receipt"]

    assert shown["finished"] == 4
    # The newest two, newest first.
    assert [task["id"] for task in shown["finished_tasks"]] == ids[:1:-1]


async def test_an_empty_week_has_zero_counts_and_one_starter_task(
    user_id, client_for, tasks_on
):
    await save_trial(user_id, ends_in=_LAST_DAY)

    feed = await _feed(client_for, user_id)

    shown = feed["receipt"]
    assert shown is not None
    assert (shown["finished"], shown["scheduled"], shown["started"]) == (0, 0, 0)
    assert shown["has_had_task"] is False
    assert shown["finished_tasks"] == [] and shown["scheduled_tasks"] == []
    assert shown["starter"] is not None
    assert shown["starter"]["ask"].startswith("Want me to")


async def test_tasks_from_before_the_trial_are_not_its_work_but_are_had(
    user_id, client_for, tasks_on
):
    trial = await save_trial(user_id, ends_in=_LAST_DAY)
    assert trial.started_at is not None
    await _task(
        user_id,
        ExpertTaskStatus.DONE,
        finishedAt=trial.started_at - timedelta(hours=3),
        createdAt=trial.started_at - timedelta(days=1),
    )

    feed = await _feed(client_for, user_id)

    shown = feed["receipt"]
    assert (shown["finished"], shown["scheduled"], shown["started"]) == (0, 0, 0)
    # The team has had a task, just none during the trial.
    assert shown["has_had_task"] is True
    assert shown["starter"] is not None
    assert feed["finished_this_week"] == 1


async def test_a_trial_whose_only_work_repeats_gets_the_receipt_not_a_starter(
    user_id, client_for, tasks_on
):
    await save_trial(user_id, ends_in=_LAST_DAY)
    digest = await _task(user_id, ExpertTaskStatus.SCHEDULED, title="Daily digest")

    shown = (await _feed(client_for, user_id))["receipt"]

    assert (shown["finished"], shown["scheduled"]) == (0, 1)
    assert [task["id"] for task in shown["scheduled_tasks"]] == [digest]
    assert shown["starter"] is None


async def test_a_repeating_task_says_how_often_it_runs(
    user_id, client_for, tasks_on, mocker
):
    await save_trial(user_id, ends_in=_LAST_DAY)
    digest = await _task(user_id, ExpertTaskStatus.SCHEDULED, title="Daily digest")
    unread = await _task(user_id, ExpertTaskStatus.SCHEDULED, title="Gone quiet")
    await ExpertTaskLink.prisma().create(
        data={"taskId": digest, "kind": "routine", "refId": "routine-digest"}
    )
    await ExpertTaskLink.prisma().create(
        data={"taskId": unread, "kind": "routine", "refId": "routine-gone"}
    )
    _serve_jobs(
        mocker,
        _turn_job(user_id, "job-1", routine_id="routine-digest", cron="0 9 * * 1-5"),
        _turn_job(user_id, "job-2", routine_id="routine-other", cron="0 7 * * *"),
    )

    shown = (await _feed(client_for, user_id))["receipt"]

    rows = {task["id"]: task for task in shown["scheduled_tasks"]}
    assert rows[digest]["crons"] == ["0 9 * * 1-5"]
    assert rows[digest]["timezone"] == "America/New_York"
    assert rows[digest]["next_run_at"] is not None
    # No job of its own: no cadence, never another task's.
    assert rows[unread]["crons"] == []
    assert rows[unread]["timezone"] is None


async def test_a_scheduler_that_cannot_be_read_costs_only_the_cadence(
    user_id, client_for, tasks_on, mocker
):
    await save_trial(user_id, ends_in=_LAST_DAY)
    digest = await _task(user_id, ExpertTaskStatus.SCHEDULED, title="Daily digest")
    client = MagicMock()
    client.get_execution_schedules = AsyncMock(side_effect=RuntimeError("down"))
    mocker.patch.object(sources, "get_scheduler_client", return_value=client)

    shown = (await _feed(client_for, user_id))["receipt"]

    assert shown["scheduled"] == 1
    assert [(task["id"], task["crons"]) for task in shown["scheduled_tasks"]] == [
        (digest, [])
    ]


@pytest.mark.parametrize(
    "ends_in",
    [
        pytest.param(timedelta(hours=25), id="the day before the window"),
        pytest.param(-timedelta(minutes=5), id="after the trial ended"),
    ],
)
async def test_outside_the_last_day_the_feed_has_no_receipt(
    user_id, client_for, tasks_on, ends_in
):
    await save_trial(user_id, ends_in=ends_in)
    await _task(user_id, ExpertTaskStatus.DONE, finishedAt=datetime.now(UTC))

    feed = await _feed(client_for, user_id)

    assert feed["receipt"] is None
    assert feed["finished_this_week"] == 1


async def test_a_cancelled_trial_ends_without_a_receipt(user_id, client_for, tasks_on):
    await save_trial(user_id, ends_in=_LAST_DAY, cancel_at_period_end=True)

    assert (await _feed(client_for, user_id))["receipt"] is None


async def test_an_account_without_a_trial_reads_no_counts(
    user_id, client_for, tasks_on, mocker
):
    counts = [mocker.spy(expert_task_reads, name) for name in _RECEIPT_READS]
    await _task(user_id, ExpertTaskStatus.DONE, finishedAt=datetime.now(UTC))

    feed = await _feed(client_for, user_id)

    assert feed["receipt"] is None
    assert not any(spy.called for spy in counts)


async def test_with_tasks_off_the_trial_is_never_read(
    user_id, client_for, tasks_off, mocker
):
    await save_trial(user_id, ends_in=_LAST_DAY)
    read = mocker.patch.object(
        receipt, "get_subscription_trial", side_effect=AssertionError("read")
    )

    async with client_for(user_id) as client:
        response = await client.get("/api/tasks/home")

    assert response.status_code == 404
    assert not read.called


async def test_a_billing_read_that_fails_costs_the_receipt_not_the_feed(
    user_id, client_for, tasks_on, mocker
):
    await save_trial(user_id, ends_in=_LAST_DAY)
    mocker.patch.object(
        receipt, "get_subscription_trial", side_effect=RuntimeError("down")
    )

    feed = await _feed(client_for, user_id)

    assert feed["receipt"] is None


async def _archive_chat_of(task_id: str, user_id: str) -> None:
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    await ChatSession.prisma().update(
        where={"id": task.session_id}, data={"archivedAt": datetime.now(UTC)}
    )


def _at(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _turn_job(user_id: str, job_id: str, **fields) -> CopilotTurnJobInfo:
    return CopilotTurnJobInfo(
        id=job_id,
        name=job_id,
        user_id=user_id,
        message="Run the digest",
        next_run_time=(datetime.now(UTC) + timedelta(hours=18)).isoformat(),
        timezone="America/New_York",
        **fields,
    )


def _serve_jobs(mocker, *jobs: CopilotTurnJobInfo) -> None:
    client = MagicMock()
    client.get_execution_schedules = AsyncMock(return_value=list(jobs))
    mocker.patch.object(sources, "get_scheduler_client", return_value=client)
