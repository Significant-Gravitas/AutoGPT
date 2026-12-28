"""How often each of the receipt's repeating tasks runs, against the real
database: from its jobs, and from its routine's own row when the scheduler
cannot be read."""

from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from prisma.enums import ExpertTaskStatus
from prisma.models import ExpertRoutine, ExpertTask, ExpertTaskLink

from backend.api.features.experts import experts_db
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import (
    new_chat,
    new_expert,
    new_team_org,
    task_draft,
)
from backend.data.user import update_user_timezone
from backend.executor.scheduler import CopilotTurnJobInfo
from backend.util.json import SafeJson

from . import view_reads
from .receipt_fixtures import home_feed, save_task, save_trial

pytestmark = pytest.mark.asyncio(loop_scope="session")

_LAST_DAY = timedelta(hours=6)


async def test_a_repeating_task_says_how_often_it_runs(
    user_id, client_for, tasks_on, mocker
):
    await save_trial(user_id, ends_in=_LAST_DAY)
    digest = await save_task(user_id, ExpertTaskStatus.SCHEDULED, title="Digest")
    unread = await save_task(user_id, ExpertTaskStatus.SCHEDULED, title="Gone quiet")
    await _link(digest, "routine", "routine-digest")
    await _link(unread, "routine", "routine-gone")
    _serve_jobs(
        mocker,
        _turn_job(user_id, "job-1", routine_id="routine-digest", cron="0 9 * * 1-5"),
        _turn_job(user_id, "job-2", routine_id="routine-other", cron="0 7 * * *"),
    )

    shown = (await home_feed(client_for, user_id))["receipt"]

    rows = {task["id"]: task for task in shown["scheduled_tasks"]}
    assert rows[digest]["crons"] == ["0 9 * * 1-5"]
    assert rows[digest]["timezone"] == "America/New_York"
    assert rows[digest]["next_run_at"] is not None
    # No job of its own: no cadence, never another task's.
    assert rows[unread]["crons"] == []
    assert rows[unread]["timezone"] is None


async def test_with_the_scheduler_unread_a_routine_still_says_how_often_it_runs(
    user_id, other_user_id, client_for, tasks_on, mocker
):
    await save_trial(user_id, ends_in=_LAST_DAY)
    await update_user_timezone(user_id, "Europe/Madrid")
    expert = await new_expert(user_id)
    digest = await save_task(user_id, ExpertTaskStatus.SCHEDULED, title="Digest")
    report = await save_task(
        user_id, ExpertTaskStatus.SCHEDULED, expert_id=expert, title="Report"
    )
    paused = await save_task(user_id, ExpertTaskStatus.SCHEDULED, title="Paused")
    borrowed = await save_task(user_id, ExpertTaskStatus.SCHEDULED, title="Borrowed")
    check = await save_task(user_id, ExpertTaskStatus.SCHEDULED, title="Check back")
    # Otto's routine, with two fire times: what its jobs were made from.
    await _link(
        digest,
        "routine",
        await _routine(user_id=user_id, crons=["30 13 * * 1-5", "7 9 * * 1-5"]),
    )
    # An Expert's, named on the link as the chat's tool result names it.
    await _link(
        report,
        "routine",
        await _routine(expert_id=expert, crons=["0 10 * * 5"]),
        data={"expert_id": expert},
    )
    # Switched off: it runs nothing, so it says nothing.
    await _link(
        paused,
        "routine",
        await _routine(user_id=user_id, crons=["0 7 * * *"], on=False),
    )
    # Another account's routine is never read by its id alone.
    await _link(
        borrowed, "routine", await _routine(user_id=other_user_id, crons=["0 8 * * *"])
    )
    # A follow-up has no row of its own to read.
    await _link(check, "followup", "schedule-check")
    _scheduler_down(mocker)

    shown = (await home_feed(client_for, user_id))["receipt"]

    assert shown["scheduled"] == 5
    rows = {
        task["id"]: (task["crons"], task["timezone"], task["next_run_at"])
        for task in shown["scheduled_tasks"]
    }
    assert rows == {
        digest: (["30 13 * * 1-5", "7 9 * * 1-5"], "Europe/Madrid", None),
        report: (["0 10 * * 5"], "Europe/Madrid", None),
        paused: ([], None, None),
        borrowed: ([], None, None),
        check: ([], None, None),
    }


async def test_with_the_routines_unread_too_only_the_cadence_is_lost(
    user_id, client_for, tasks_on, mocker
):
    await save_trial(user_id, ends_in=_LAST_DAY)
    digest = await save_task(user_id, ExpertTaskStatus.SCHEDULED, title="Digest")
    await _link(
        digest, "routine", await _routine(user_id=user_id, crons=["0 9 * * 1-5"])
    )
    _scheduler_down(mocker)
    mocker.patch.object(
        experts_db, "list_routines", AsyncMock(side_effect=RuntimeError("down"))
    )

    shown = (await home_feed(client_for, user_id))["receipt"]

    assert shown["scheduled"] == 1
    assert [(task["id"], task["crons"]) for task in shown["scheduled_tasks"]] == [
        (digest, [])
    ]


async def test_a_team_organizations_home_reads_only_the_persons_own_schedules(
    user_id, client_for, tasks_on, mocker
):
    """The tasks are already the workspace's, so their jobs are read as the
    person's own: never every member's schedules in the organization."""
    org_id, team_id = await new_team_org(user_id)
    chat = await new_chat(user_id, organization_id=org_id, team_id=team_id)
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat))
    await ExpertTask.prisma().update(
        where={"id": task.id}, data={"status": ExpertTaskStatus.SCHEDULED}
    )
    await _link(task.id, "routine", "routine-digest")
    client = _serve_jobs(
        mocker,
        _turn_job(user_id, "job-1", routine_id="routine-digest", cron="0 9 * * 1"),
    )

    async with client_for(user_id, org_id) as http:
        response = await http.get("/api/tasks/home")

    assert response.status_code == 200, response.text
    [shown] = response.json()["scheduled"]
    assert shown["id"] == task.id and shown["next_run_at"] is not None
    client.get_execution_schedules.assert_awaited_once_with(user_id=user_id)


async def _routine(
    *,
    crons: list[str],
    user_id: str | None = None,
    expert_id: str | None = None,
    on: bool = True,
) -> str:
    """A routine row, the account's own (*user_id*) or an Expert's."""
    owner: dict[str, Any] = (
        {"expertId": expert_id} if expert_id is not None else {"userId": user_id}
    )
    row = await ExpertRoutine.prisma().create(
        data={
            **owner,
            "title": "Digest",
            "prompt": "Send the digest.",
            "crons": crons,
            "scheduleIds": [f"job-{n}" for n in range(len(crons))] if on else [],
            "enabledAt": datetime.now(UTC) if on else None,
        }
    )
    return row.id


async def _link(
    task_id: str, kind: str, ref_id: str, data: dict[str, Any] | None = None
) -> None:
    await ExpertTaskLink.prisma().create(
        data={
            "taskId": task_id,
            "kind": kind,
            "refId": ref_id,
            **({"data": SafeJson(data)} if data is not None else {}),
        }
    )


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


def _serve_jobs(mocker, *jobs: CopilotTurnJobInfo) -> MagicMock:
    client = MagicMock()
    client.get_execution_schedules = AsyncMock(return_value=list(jobs))
    mocker.patch.object(view_reads, "get_scheduler_client", return_value=client)
    return client


def _scheduler_down(mocker) -> None:
    client = MagicMock()
    client.get_execution_schedules = AsyncMock(side_effect=RuntimeError("down"))
    mocker.patch.object(view_reads, "get_scheduler_client", return_value=client)
