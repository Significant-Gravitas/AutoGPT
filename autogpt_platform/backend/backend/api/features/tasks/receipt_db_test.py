"""The trial-end receipt on the Home feed, against the real database: its
counts match the task records over the trial, and it is there only in the
trial's last day, only for an account with tasks on."""

from datetime import UTC, datetime, timedelta

import pytest
from prisma.enums import ExpertTaskStatus
from prisma.models import ChatSession

from backend.copilot.tasks import keeper
from backend.copilot.tasks.chat_rows_fixtures import (
    SKIP_SETUP,
    assistant_row,
    kickoff_row,
    onboarding_card,
    user_row,
)
from backend.copilot.tasks.keeper_asks_fixtures import turn_ends
from backend.data import expert_task_reads, expert_tasks
from backend.data.expert_task_fixtures import new_chat, new_expert

from . import receipt
from .receipt_fixtures import OFFER, home_feed, save_task, save_trial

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


async def test_an_active_week_counts_what_the_task_records_say(
    user_id, other_user_id, client_for, tasks_on
):
    trial = await save_trial(user_id, ends_in=_LAST_DAY)
    assert trial.started_at is not None
    expert = await new_expert(user_id)
    days_in = [trial.started_at + timedelta(days=day) for day in (1, 3, 5)]
    finished = [
        await save_task(
            user_id,
            ExpertTaskStatus.DONE,
            expert_id=expert,
            title=f"Week task {n}",
            finishedAt=day,
        )
        for n, day in enumerate(days_in)
    ]
    # Finished before the trial began: not this trial's work.
    await save_task(
        user_id,
        ExpertTaskStatus.DONE,
        finishedAt=trial.started_at - timedelta(hours=1),
        createdAt=trial.started_at - timedelta(days=2),
    )
    repeats = await save_task(user_id, ExpertTaskStatus.SCHEDULED, title="Daily digest")
    reset = await save_task(user_id, ExpertTaskStatus.SCHEDULED, title="Gone")
    await _archive_chat_of(reset, user_id)
    await save_task(user_id, ExpertTaskStatus.NEEDS_YOU)
    # Someone else's week is not this one's.
    await save_task(other_user_id, ExpertTaskStatus.DONE, finishedAt=days_in[0])
    await save_task(other_user_id, ExpertTaskStatus.SCHEDULED)

    feed = await home_feed(client_for, user_id)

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
        await save_task(
            user_id,
            ExpertTaskStatus.DONE,
            finishedAt=trial.started_at + timedelta(hours=n + 1),
        )
        for n in range(4)
    ]

    shown = (await home_feed(client_for, user_id))["receipt"]

    assert shown["finished"] == 4
    # The newest two, newest first.
    assert [task["id"] for task in shown["finished_tasks"]] == ids[:1:-1]


async def test_an_empty_week_has_zero_counts_and_one_starter_task(
    user_id, client_for, tasks_on
):
    await save_trial(user_id, ends_in=_LAST_DAY)

    feed = await home_feed(client_for, user_id)

    shown = feed["receipt"]
    assert shown is not None
    assert (shown["finished"], shown["scheduled"], shown["started"]) == (0, 0, 0)
    assert shown["has_had_task"] is False
    assert shown["finished_tasks"] == [] and shown["scheduled_tasks"] == []
    assert shown["starter"] is not None
    assert shown["starter"]["ask"].startswith("Want me to")


async def test_a_skipped_setup_question_is_no_work_of_the_trial(
    user_id, client_for, tasks_on, mocker
):
    """An Expert's opening question the person skipped was never a task:
    the receipt counts it neither as finished nor as started, and does not
    say the team has had a task."""
    mocker.patch.object(keeper, "tasks_enabled", return_value=True)
    await save_trial(user_id, ends_in=_LAST_DAY)
    expert_id = await new_expert(user_id)
    chat_id = await new_chat(user_id, expert_id)
    kickoff = [kickoff_row(0, expert_id), *onboarding_card(1, "card")]
    await turn_ends(user_id, chat_id, 1, kickoff)
    reply = assistant_row(
        4, "No problem. Tell me what you want done and I will start on it."
    )
    await turn_ends(user_id, chat_id, 2, [user_row(3, SKIP_SETUP), reply])

    shown = (await home_feed(client_for, user_id))["receipt"]

    assert (shown["finished"], shown["started"]) == (0, 0)
    assert shown["finished_tasks"] == []
    assert shown["has_had_task"] is False


async def test_tasks_from_before_the_trial_are_not_its_work_but_are_had(
    user_id, client_for, tasks_on
):
    trial = await save_trial(user_id, ends_in=_LAST_DAY)
    assert trial.started_at is not None
    await save_task(
        user_id,
        ExpertTaskStatus.DONE,
        finishedAt=trial.started_at - timedelta(hours=3),
        createdAt=trial.started_at - timedelta(days=1),
    )

    feed = await home_feed(client_for, user_id)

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
    digest = await save_task(user_id, ExpertTaskStatus.SCHEDULED, title="Daily digest")

    shown = (await home_feed(client_for, user_id))["receipt"]

    assert (shown["finished"], shown["scheduled"]) == (0, 1)
    assert [task["id"] for task in shown["scheduled_tasks"]] == [digest]
    assert shown["starter"] is None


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
    await save_task(user_id, ExpertTaskStatus.DONE, finishedAt=datetime.now(UTC))

    feed = await home_feed(client_for, user_id)

    assert feed["receipt"] is None
    assert feed["finished_this_week"] == 1


async def test_a_cancelled_trial_ends_without_a_receipt(user_id, client_for, tasks_on):
    await save_trial(user_id, ends_in=_LAST_DAY, cancel_at_period_end=True)

    assert (await home_feed(client_for, user_id))["receipt"] is None


async def test_an_account_without_a_trial_reads_no_counts(
    user_id, client_for, tasks_on, mocker
):
    counts = [mocker.spy(expert_task_reads, name) for name in _RECEIPT_READS]
    await save_task(user_id, ExpertTaskStatus.DONE, finishedAt=datetime.now(UTC))

    feed = await home_feed(client_for, user_id)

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

    feed = await home_feed(client_for, user_id)

    assert feed["receipt"] is None


async def _archive_chat_of(task_id: str, user_id: str) -> None:
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    await ChatSession.prisma().update(
        where={"id": task.session_id}, data={"archivedAt": datetime.now(UTC)}
    )


def _at(value: str) -> datetime:
    return datetime.fromisoformat(value)
