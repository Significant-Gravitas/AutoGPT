"""Removing a workflow from a hired expert, against Postgres: the removal's
preset SQL turns off only that graph's presets, and takes their re-hire mark,
so a re-hire running alongside never turns them back on. Another graph's
presets on the same expert are left to the re-hire.

The Redis lease and the Scheduler are boundaries here; the transactions and
the SQL are the real ones."""

from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
import pytest_asyncio

from backend.api.features.experts import experts_db, scheduling
from backend.api.features.orgs.db import create_org
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio


@asynccontextmanager
async def _lease(*_args, **_kwargs):
    yield SimpleNamespace(refresh=AsyncMock(return_value=True))


@pytest_asyncio.fixture
async def hired(mocker):
    """A hired expert with one graph installed, and presets of that graph and
    of another one: archived ones a re-hire would turn back on, and an
    active one."""
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    user = await prisma.user.create(
        data={"id": str(uuid4()), "email": f"{uuid4()}@example.invalid"}
    )
    org = await create_org("Removal", f"org-test-{uuid4()}", user.id)
    graph_ids = []
    for _ in ("installed", "other"):
        graph = await prisma.agentgraph.create(
            data={
                "id": str(uuid4()),
                "version": 1,
                "userId": user.id,
                "organizationId": org.id,
            }
        )
        graph_ids.append(graph.id)
    installed, other = graph_ids
    library_agent = await prisma.libraryagent.create(
        data={
            "userId": user.id,
            "agentGraphId": installed,
            "agentGraphVersion": 1,
            "organizationId": org.id,
        }
    )
    expert = await prisma.expert.create(
        data={
            "name": "Finance",
            "role": "Finance",
            "identity": "Help with finance",
            "ownerUserId": user.id,
            "organizationId": org.id,
        }
    )
    workflow = await prisma.expertworkflow.create(
        data={"expertId": expert.id, "libraryAgentId": library_agent.id}
    )

    async def preset(graph_id: str, *, active: bool, marked: bool) -> str:
        row = await prisma.agentpreset.create(
            data={
                "name": f"{graph_id} preset",
                "description": "",
                "userId": user.id,
                "agentGraphId": graph_id,
                "agentGraphVersion": 1,
                "organizationId": org.id,
                "expertId": expert.id,
                "isActive": active,
                "deactivatedByExpertArchive": marked,
            }
        )
        return row.id

    presets = {
        "installed, archived": await preset(installed, active=False, marked=True),
        "installed, active": await preset(installed, active=True, marked=False),
        "other, archived": await preset(other, active=False, marked=True),
    }

    for module in (experts_db, scheduling):
        mocker.patch.object(module, "workflow_trigger_lock", _lease)
    scheduler = MagicMock(
        get_execution_schedules=AsyncMock(return_value=[]),
        resume_schedule=AsyncMock(),
    )
    mocker.patch.object(scheduling, "get_scheduler_client", return_value=scheduler)
    mocker.patch.object(
        scheduling.routine_jobs, "resume_routines_after_revive", AsyncMock()
    )
    mocker.patch.object(
        experts_db,
        "resolve_private_expert_tenancy",
        AsyncMock(return_value=(org.id, None)),
    )
    try:
        yield SimpleNamespace(
            user_id=user.id,
            expert_id=expert.id,
            workflow_id=workflow.id,
            installed=installed,
            other=other,
            presets=presets,
        )
    finally:
        await prisma.agentpreset.delete_many(where={"userId": user.id})
        await prisma.expert.delete_many(where={"ownerUserId": user.id})
        await prisma.libraryagent.delete_many(where={"userId": user.id})
        await prisma.agentgraph.delete_many(where={"id": {"in": graph_ids}})
        await prisma.user.delete(where={"id": user.id})
        await prisma.organization.delete_many(where={"id": org.id})
        if connected_here:
            await prisma.disconnect()


async def _presets(hired) -> dict[str, tuple[bool, bool]]:
    """Each preset's (isActive, deactivatedByExpertArchive)."""
    rows = {
        row.id: row
        for row in await prisma.agentpreset.find_many(
            where={"id": {"in": list(hired.presets.values())}}
        )
    }
    return {
        name: (rows[preset_id].isActive, rows[preset_id].deactivatedByExpertArchive)
        for name, preset_id in hired.presets.items()
    }


async def test_a_rehire_after_removal_leaves_the_removed_graphs_presets_off(hired):
    stopped = await experts_db.remove_workflow(
        hired.user_id, hired.expert_id, hired.workflow_id
    )

    assert stopped == [f"{hired.installed} preset"]
    assert await _presets(hired) == {
        "installed, archived": (False, False),
        "installed, active": (False, False),
        # Not this workflow's: still the re-hire's to turn back on.
        "other, archived": (False, True),
    }
    assert not await prisma.expertworkflow.find_unique(where={"id": hired.workflow_id})

    await scheduling.reattach_expert_triggers(hired.user_id, hired.expert_id)

    assert await _presets(hired) == {
        "installed, archived": (False, False),
        "installed, active": (False, False),
        "other, archived": (True, False),
    }


async def test_installed_workflow_ids_reads_the_expert_s_installations(hired):
    """The Scheduler's check of a graph's installations, before and after the
    workflow is removed, and for someone who cannot reach the expert."""
    read = experts_db.installed_workflow_ids

    assert await read(hired.user_id, hired.expert_id, hired.installed) == {
        hired.workflow_id
    }
    assert await read(hired.user_id, hired.expert_id, hired.other) == set()
    assert await read(str(uuid4()), hired.expert_id, hired.installed) is None

    await experts_db.remove_workflow(hired.user_id, hired.expert_id, hired.workflow_id)

    assert await read(hired.user_id, hired.expert_id, hired.installed) == set()
