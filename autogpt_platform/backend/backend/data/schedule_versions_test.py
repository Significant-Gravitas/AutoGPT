"""The flows, through the app's own routes, are in
``request_path/schedule_follows_a_share_test.py``."""

import asyncio

import pytest
from pytest_mock import MockerFixture

from backend.data import schedule_versions
from backend.data.schedule_versions import ScheduledWorkflow, versions_to_run


@pytest.mark.asyncio
async def test_a_long_list_is_looked_at_a_few_at_a_time(mocker: MockerFixture):
    """And answered in its order, a schedule that is in it twice looked at once."""
    workflows = [
        ScheduledWorkflow(user_id="maker", graph_id=f"graph-{n % 30}", graph_version=1)
        for n in range(40)
    ]
    running = most = looked_at = 0

    async def version_shared(workflow: ScheduledWorkflow) -> int:
        nonlocal running, most, looked_at
        running, looked_at = running + 1, looked_at + 1
        most = max(most, running)
        for _ in range(3):
            await asyncio.sleep(0)
        running -= 1
        return int(workflow.graph_id.removeprefix("graph-"))

    mocker.patch.object(
        schedule_versions,
        "_shared_to_run",
        return_value={(each.graph_id, None) for each in workflows},
    )
    mocker.patch.object(schedule_versions, "_version_shared", version_shared)

    assert await versions_to_run(workflows) == [n % 30 for n in range(40)]
    assert (most, looked_at) == (4, 30)
