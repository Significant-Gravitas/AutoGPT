"""Removing a workflow from a hired expert, against Postgres: the removal's
preset SQL turns off only that graph's presets, and takes their re-hire mark,
so a re-hire running alongside never turns them back on. Another graph's
presets on the same expert are left to the re-hire.

The Redis lease and the Scheduler are boundaries here; the transactions and
the SQL are the real ones."""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
import pytest_asyncio

from backend.api.features.experts import experts_db, scheduling
from backend.api.features.orgs.db import create_org
from backend.data.db import prisma, transaction
from backend.util.testing import cancel_left_running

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


# A removal cancelled once its unlink is under way restarts the schedules it
# paused only if the unlink did not commit.

_PAUSED = scheduling.RemovalPause("job-1", "removal-1", "gen-1")


async def _undo_waits_on_the_row_lock() -> bool:
    """Whether the undo's read of the installation waits on a row lock."""
    rows = await prisma.query_raw(
        "SELECT count(*)::int AS waiting FROM pg_stat_activity "
        "WHERE wait_event_type = 'Lock' AND query LIKE '%ExpertWorkflow%' "
        "AND query LIKE '%FOR SHARE%'"
    )
    return rows[0]["waiting"] > 0


class _UnlinkRolledBack(Exception):
    pass


@asynccontextmanager
async def _removal_with_pauses(hired):
    """Patch the sweep to record one pause, and the undo and the post-commit
    delete to mocks. Yields (sweep, resume, delete)."""

    async def sweep(*_args, paused, **_kwargs):
        paused.append(_PAUSED)
        return []

    sweep_mock = AsyncMock(side_effect=sweep)
    resume = AsyncMock()
    delete = AsyncMock()
    with (
        patch.object(scheduling, "suspend_workflow_triggers", sweep_mock),
        patch.object(scheduling, "resume_paused_triggers", resume),
        patch.object(scheduling, "delete_workflow_schedule", delete),
    ):
        yield sweep_mock, resume, delete


async def _remove_cancelled_mid_commit(hired, *, commits: bool):
    """Remove the workflow; its caller is cancelled while the unlink's COMMIT
    is in flight. The unlink holds the row until the test sees the undo
    blocked on it, then commits or rolls back.

    Returns (resume, delete, undo_blocked)."""
    unlink_holds_row = asyncio.Event()
    release = asyncio.Event()
    unlink: list[asyncio.Task] = []

    async def unlink_whose_reply_is_lost(user_id, row, graph_id, lock):
        async def commit():
            async with transaction() as tx:
                await tx.expertworkflow.delete(where={"id": row.id})
                unlink_holds_row.set()
                await release.wait()
                if not commits:
                    raise _UnlinkRolledBack

        unlink.append(asyncio.create_task(commit()))
        await unlink_holds_row.wait()
        # The caller is cancelled while the COMMIT is still on its way.
        raise asyncio.CancelledError

    removal: asyncio.Task | None = None
    async with _removal_with_pauses(hired) as (_, resume, delete):
        with patch.object(experts_db, "_unlink_workflow", unlink_whose_reply_is_lost):
            try:
                removal = asyncio.create_task(
                    experts_db.remove_workflow(
                        hired.user_id, hired.expert_id, hired.workflow_id
                    )
                )
                undo_blocked = False
                async with asyncio.timeout(30):
                    await unlink_holds_row.wait()
                    while not (undo_blocked := await _undo_waits_on_the_row_lock()):
                        assert not removal.done(), "the undo decided before the unlink"
                        await asyncio.sleep(0.05)
                # Still blocked: the undo has not decided while the row is held.
                await asyncio.sleep(0.3)
                assert not removal.done()
                resume.assert_not_awaited()
                release.set()
                try:
                    await asyncio.wait_for(unlink[0], timeout=30)
                except _UnlinkRolledBack:
                    pass
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(removal, timeout=30)
            finally:
                # A failed assertion or a timeout must not leave the unlink's
                # transaction holding the row, or the teardown waits on it.
                release.set()
                await cancel_left_running(*unlink, *([removal] if removal else []))
    return resume, delete, undo_blocked


async def test_a_removal_cancelled_while_its_unlink_commits_restarts_nothing(hired):
    """A plain read on another connection would still see the row while the
    unlink's COMMIT is in flight, and restart the removed workflow's jobs.
    The undo's FOR SHARE read blocks until the commit lands,
    then finds the row gone: nothing is resumed, and the paused install job
    keeps its removal mark (neither resumed nor deleted)."""
    resume, delete, undo_blocked = await _remove_cancelled_mid_commit(
        hired, commits=True
    )

    assert undo_blocked
    resume.assert_not_awaited()
    delete.assert_not_awaited()
    assert not await prisma.expertworkflow.find_unique(where={"id": hired.workflow_id})


async def test_a_removal_whose_unlink_rolled_back_restarts_its_pauses(hired):
    """Once the unlink rolls back, the blocked read sees the installation and
    the removal restarts exactly the pauses it made."""
    resume, delete, undo_blocked = await _remove_cancelled_mid_commit(
        hired, commits=False
    )

    assert undo_blocked
    resume.assert_awaited_once()
    assert resume.await_args.args == (hired.user_id, [_PAUSED])
    delete.assert_not_awaited()
    assert await prisma.expertworkflow.find_unique(where={"id": hired.workflow_id})


async def test_a_removal_cancelled_before_its_unlink_restarts_its_pauses(hired):
    """Cancelled after the sweep paused the schedules but before the
    unlink transaction began. Nothing holds the row, so the undo reads it at
    once and restarts the pauses; the workflow stays installed."""
    entered = asyncio.Event()

    async def unlink_never_reached(*_args):
        entered.set()
        await asyncio.Event().wait()

    async with _removal_with_pauses(hired) as (sweep, resume, delete):
        with patch.object(experts_db, "_unlink_workflow", unlink_never_reached):
            removal = asyncio.create_task(
                experts_db.remove_workflow(
                    hired.user_id, hired.expert_id, hired.workflow_id
                )
            )
            try:
                async with asyncio.timeout(30):
                    await entered.wait()
                removal.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(removal, timeout=30)
            finally:
                await cancel_left_running(removal)

    sweep.assert_awaited_once()
    resume.assert_awaited_once()
    assert resume.await_args.args == (hired.user_id, [_PAUSED])
    delete.assert_not_awaited()
    assert await prisma.expertworkflow.find_unique(where={"id": hired.workflow_id})
