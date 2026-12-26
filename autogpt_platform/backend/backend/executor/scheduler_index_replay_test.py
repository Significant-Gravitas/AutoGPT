"""Recovery after a schedule create ends before its index write."""

import asyncio
from typing import Any
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from apscheduler.jobstores.memory import MemoryJobStore
from apscheduler.schedulers.background import BackgroundScheduler

from backend.executor import scheduler as scheduler_module
from backend.executor.schedule_index import ScheduleIndexEntry
from backend.executor.schedule_index_test_helpers import _scheduler_with_index
from backend.executor.scheduler import Jobstores


@pytest.mark.parametrize(
    "organization_id, team_id, teammate_sees_it",
    [
        pytest.param("personal-org-1", "personal-team-1", False, id="personal"),
        pytest.param("org-1", None, True, id="organization-home"),
        pytest.param("org-1", "team-1", True, id="team"),
    ],
)
def test_replayed_create_restores_the_schedule_to_its_own_workspace(
    organization_id: str, team_id: str | None, teammate_sees_it: bool
) -> None:
    service = _scheduler_with_index()
    service.scheduler = BackgroundScheduler(
        jobstores={Jobstores.EXECUTION.value: MemoryJobStore()}
    )
    service.scheduler.start(paused=True)
    schedule_id = str(uuid4())
    request = _request(schedule_id, organization_id, team_id)

    def listed(user_id: str, org_id: str, *team_ids: str) -> list[str]:
        """The schedules a request from that workspace lists."""
        return [
            job.id
            for job in service.get_graph_execution_schedules(
                user_id=user_id,
                graph_id="graph-1",
                organization_id=org_id,
                team_ids=list(team_ids),
            )
        ]

    own_teams = [team_id] if team_id else []

    try:
        with (
            asyncio.Runner(loop_factory=asyncio.new_event_loop) as runner,
            patch.object(scheduler_module, "run_async", side_effect=runner.run),
            patch.object(
                scheduler_module.execution_utils,
                "validate_and_construct_node_execution_input",
                new_callable=AsyncMock,
            ) as validate,
        ):
            with (
                patch.object(
                    service, "_upsert_schedule_index_row", side_effect=InterruptedError
                ),
                pytest.raises(InterruptedError),
            ):
                service.add_graph_execution_schedule(**request)

            assert listed("user-1", organization_id, *own_teams) == []
            replay = service.add_graph_execution_schedule(**request)

        validate.assert_awaited_once()
        assert replay.id == schedule_id
        assert [job.id for job in service.scheduler.get_jobs()] == [schedule_id]
        assert service._schedule_index_ready
        assert listed("user-1", organization_id, *own_teams) == [schedule_id]
        if teammate_sees_it:
            assert listed("user-2", organization_id, *own_teams) == [schedule_id]
        # Not in another organization, its maker's or not. They list with the
        # schedule's own team, so only the organization tells them apart.
        assert listed("user-1", "org-2", "team-2", *own_teams) == []
        assert listed("user-2", "org-2", "team-2", *own_teams) == []
        # Nor for its maker once they have left the team, nor for someone in the
        # organization who was never in it.
        if team_id:
            assert listed("user-1", organization_id) == []
            assert listed("user-2", organization_id) == []

        # A replay leaves the row alone once there is one.
        index = service._schedule_index
        assert index is not None
        index.upsert(
            ScheduleIndexEntry(
                job_id=schedule_id, user_id="user-1", kind="graph", graph_id="later"
            )
        )
        service.add_graph_execution_schedule(**request)
        assert index.candidate_job_ids(graph_id="later") == [schedule_id]
    finally:
        service.scheduler.shutdown()


def test_a_replay_whose_index_repair_fails_still_answers_and_lists_the_schedule() -> (
    None
):
    """The index only speeds a listing up. Without the row, and unable to write
    it, listings read the job store itself."""
    service = _scheduler_with_index()
    service.scheduler = BackgroundScheduler(
        jobstores={Jobstores.EXECUTION.value: MemoryJobStore()}
    )
    service.scheduler.start(paused=True)
    index = service._schedule_index
    assert index is not None
    schedule_id = str(uuid4())
    request = _request(schedule_id, "org-1", None)

    def listed(organization_id: str) -> list[str]:
        return [
            job.id
            for job in service.get_graph_execution_schedules(
                user_id="user-1",
                graph_id="graph-1",
                organization_id=organization_id,
                team_ids=[],
            )
        ]

    try:
        with (
            asyncio.Runner(loop_factory=asyncio.new_event_loop) as runner,
            patch.object(scheduler_module, "run_async", side_effect=runner.run),
            patch.object(
                scheduler_module.execution_utils,
                "validate_and_construct_node_execution_input",
                new_callable=AsyncMock,
            ),
        ):
            with (
                patch.object(
                    service, "_upsert_schedule_index_row", side_effect=InterruptedError
                ),
                pytest.raises(InterruptedError),
            ):
                service.add_graph_execution_schedule(**request)
            with patch.object(
                index, "insert_if_missing", side_effect=RuntimeError("no index write")
            ) as repair:
                replay = service.add_graph_execution_schedule(**request)

        repair.assert_called_once()
        assert replay.id == schedule_id
        assert index.candidate_job_ids(graph_id="graph-1") == []
        assert listed("org-1") == [schedule_id]
        assert listed("org-2") == []
    finally:
        service.scheduler.shutdown()


def _request(
    schedule_id: str, organization_id: str, team_id: str | None
) -> dict[str, Any]:
    return {
        "schedule_id": schedule_id,
        "user_id": "user-1",
        "graph_id": "graph-1",
        "graph_version": 1,
        "cron": "0 9 * * *",
        "input_data": {},
        "input_credentials": {},
        "name": "Morning run",
        "user_timezone": "UTC",
        "organization_id": organization_id,
        "team_id": team_id,
    }
