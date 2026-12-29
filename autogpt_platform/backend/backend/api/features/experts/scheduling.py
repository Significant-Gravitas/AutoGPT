"""Expert schedule/trigger lifecycle and the weekly credit guardrail.

Owns everything that connects an Expert to the scheduler and to her
AgentPresets: install-time schedule creation, detach-on-archive and
reattach-on-revive, budget pause/resume with an audit trail, and the
run-time budget gate every expert-attributed execution passes through.
Split out of ``experts_db`` to keep both files within the size guideline.
"""

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, NamedTuple

import prisma.models
import prisma.types
from prisma import Prisma
from prisma.enums import OwnerType

from backend.api.features.experts import routine_jobs
from backend.api.features.experts.errors import (
    BudgetResetFailedError,
    ExpertScheduleCleanupError,
)
from backend.api.features.experts.models import Expert, ExpertDetachPreview
from backend.api.features.orgs.rollout import team_expert_chats_enabled
from backend.copilot import db as chat_db
from backend.copilot.dream.registry import sync_expert_scope
from backend.data.db import transaction
from backend.data.db_accessors import experts_db as expert_data
from backend.data.expert_access import (
    owned_rows_where,
    owner_access_where,
    team_expert_at_work_where,
)
from backend.data.expert_spend import (
    SpendWindow,
    get_reset_count,
    get_spend,
    get_weekly_spend,
    reset_weekly_spend,
    spend_now,
    window_end,
    window_start,
)
from backend.data.expert_workflow_lock import workflow_trigger_lock
from backend.data.model import CredentialsMetaInput
from backend.data.tenancy import agent_graph_attachment_barrier
from backend.data.user import get_user_by_id
from backend.executor.scheduler_models import GraphExecutionJobInfo
from backend.util.clients import get_scheduler_client
from backend.util.exceptions import (
    ConflictError,
    ExpertRunPausedError,
    NotFoundError,
    ScheduleCreatorAccessRevoked,
)
from backend.util.settings import Settings
from backend.util.timezone_utils import get_user_timezone_or_utc

if TYPE_CHECKING:
    from backend.data.graph import GraphModel
    from backend.executor.cluster_lock import AsyncClusterLock

logger = logging.getLogger(__name__)
settings = Settings()

# Documented in docs/platform/rate-limits.md: update it with any change here.
_BUDGET_WARN_FRACTION = 0.8
# Namespace for deterministic post ids: one warning / one pause message per
# expert per ISO week, deduplicated by append_expert_run_message.
_POST_NAMESPACE = uuid.UUID("6f9c1f6e-8f4b-4c6e-9be1-a1b2c3d4e5f6")


def effective_weekly_budget(row: prisma.models.Expert) -> int | None:
    """The budget the guardrail enforces: the expert's own, else the
    platform default. ``None`` = guardrail disabled (value <= 0)."""
    budget = (
        row.weeklyBudget
        if row.weeklyBudget is not None
        else settings.config.expert_weekly_credit_budget_default
    )
    return budget if budget > 0 else None


def _optional_cap(value: object) -> int | None:
    return value if isinstance(value, int) and value > 0 else None


def effective_daily_budget(row: prisma.models.Expert) -> int | None:
    """The optional per-day cap, or None when the owner set none."""
    return _optional_cap(row.dailyBudget)


def effective_five_hour_budget(row: prisma.models.Expert) -> int | None:
    """The optional per-5-hour cap, or None when the owner set none."""
    return _optional_cap(row.fiveHourBudget)


async def create_workflow_schedule(
    workflow_row_id: str,
    expert_id: str,
    user_id: str,
    cron: str,
    graph_id: str,
    graph_version: int,
    name: str,
    user_timezone: str,
) -> bool:
    """Create the attributed schedule for an expert workflow and record its
    id on the ExpertWorkflow row.

    The graph's credential inputs are filled from what the expert may use.
    Failure is non-fatal and expected for agents that need credentials the
    user hasn't connected yet: the cadence stays on the row with a null
    ``scheduleId``, surfacing the workflow as "needs setup" instead of
    silently dropping the roster's intent.

    A graph that still needs user-supplied input gets no schedule at all,
    for the same reason: a surprise run whose input node yields nothing is
    worse than no run, and the missing fields are named on the setup card.

    The workflow's attachment lock is held while its graph and credentials
    are read, and while the schedule is recorded: never across the call to
    the scheduler, which checks the owner's access itself just before it
    writes the job (`add_graph_execution_schedule`). So a grant, a transfer
    or a membership change never waits for the scheduler.
    """
    try:
        async with agent_graph_attachment_barrier(graph_id):
            graph = await _load_workflow_graph(
                user_id, expert_id, graph_id, graph_version
            )
            input_credentials: dict[str, CredentialsMetaInput] = {}
            if graph is not None:
                if missing := unsatisfied_required_inputs(graph):
                    logger.info(
                        f"Schedule for expert #{expert_id} workflow "
                        f"#{workflow_row_id} not created (needs input): "
                        f"{', '.join(missing)}"
                    )
                    return False
                input_credentials = await _resolve_workflow_credentials(
                    user_id, expert_id, graph
                )
        schedule = await get_scheduler_client().add_execution_schedule(
            user_id=user_id,
            graph_id=graph_id,
            graph_version=graph_version,
            name=name,
            cron=cron,
            input_data={},
            input_credentials=input_credentials,
            user_timezone=user_timezone,
            expert_id=expert_id,
        )
    except ScheduleCreatorAccessRevoked as e:
        # The scheduler's own check of the owner's access refused it
        # (`add_graph_execution_schedule`): access lost, not setup to finish.
        logger.info(
            f"Schedule for expert #{expert_id} workflow #{workflow_row_id} "
            f"not created (access refused): {e}"
        )
        return False
    except ConflictError as e:
        # The expert's schedules were changing (a removal held its lease, or
        # another holder kept it past the create's short wait). Nothing
        # retries on its own: the row keeps its cadence and no schedule id,
        # so it stays listed as needing its schedule, and the next pending
        # pass (``create_pending_workflow_schedules``, after a credential
        # grant) creates it.
        logger.warning(
            f"Schedule for expert #{expert_id} workflow #{workflow_row_id} "
            f"not created (schedules changing; left without a schedule until "
            f"the next credential grant): {e}"
        )
        return False
    except Exception as e:
        logger.warning(
            f"Schedule for expert #{expert_id} workflow #{workflow_row_id} "
            f"not created (needs setup): {type(e).__name__}: {e}"
        )
        return False
    try:
        # Guarded write makes registration idempotent: only the first
        # concurrent registration claims the row; any loser's job is a
        # duplicate that must be deleted, never left firing twice. The lock is
        # taken again for the record only, never across the scheduler call.
        async with agent_graph_attachment_barrier(graph_id):
            updated = await prisma.models.ExpertWorkflow.prisma().update_many(
                where={"id": workflow_row_id, "scheduleId": None},
                data={"scheduleId": schedule.id},
            )
    except Exception as e:
        logger.warning(
            f"Failed to record schedule #{schedule.id} on workflow "
            f"#{workflow_row_id}; deleting it: {type(e).__name__}: {e}"
        )
        await _delete_schedule_best_effort(schedule.id, user_id, expert_id)
        return False
    if updated == 0:
        logger.info(
            f"Workflow #{workflow_row_id} already has a schedule; deleting "
            f"duplicate registration #{schedule.id}"
        )
        await _delete_schedule_best_effort(schedule.id, user_id, expert_id)
        return False
    return True


def unsatisfied_required_inputs(graph: "GraphModel") -> list[str]:
    """Graph inputs a schedule would have to supply and cannot.

    ``input_schema.required`` is exactly the set of graph inputs carrying no
    default value, and an install-time schedule passes no input data.
    """
    schema = graph.input_schema
    properties: dict = schema.get("properties", {})
    return [
        properties.get(name, {}).get("title") or name
        for name in schema.get("required", [])
    ]


async def _load_workflow_graph(
    user_id: str, expert_id: str, graph_id: str, graph_version: int
) -> "GraphModel | None":
    # Imported here: graph loading pulls in the executor, which imports this
    # package at module load.
    from backend.data.graph import get_graph

    # The expert's workflows are in the library of the organization it works
    # in, which a read outside that organization doesn't find.
    organization_id, _team_id = await expert_data().resolve_private_expert_tenancy(
        user_id, expert_id
    )
    return await get_graph(
        graph_id,
        graph_version,
        user_id,
        include_subgraphs=True,
        organization_id=organization_id,
    )


async def _resolve_workflow_credentials(
    user_id: str, expert_id: str, graph: "GraphModel"
) -> dict[str, CredentialsMetaInput]:
    """The graph's credential inputs, filled from the expert's allow-list.

    Partial on purpose: a field nothing matches is left out, and the scheduler
    then rejects the schedule for the same reason a run would, which is what
    keeps the workflow in "needs setup".
    """
    # Imported here: the matcher lives beside the executor, which imports this
    # package at module load.
    from backend.copilot.tools.utils import match_user_credentials_to_graph

    organization_id, _team_id = await expert_data().resolve_private_expert_tenancy(
        user_id, expert_id
    )
    matched, _missing = await match_user_credentials_to_graph(
        user_id, graph, expert_id, organization_id=organization_id
    )
    return matched


async def create_pending_workflow_schedules(user_id: str, expert_id: str) -> int:
    """Retry schedule creation for the expert's workflows still missing one.

    Called after a credential grant, the usual thing that unblocks them.
    Returns how many schedules were created.

    The expert is matched on its owner as well as its id, so a caller that
    forgets to check ownership first gets nothing rather than someone else's
    schedules.
    """
    rows = await prisma.models.ExpertWorkflow.prisma().find_many(
        where={
            "expertId": expert_id,
            "scheduleId": None,
            "Expert": {"is": owned_rows_where(user_id)},
        },
        include={"LibraryAgent": True, "StoreListingVersion": True},
    )
    pending = [row for row in rows if row.scheduleCron and row.LibraryAgent]
    if not pending:
        return 0
    user = await get_user_by_id(user_id)
    user_timezone = get_user_timezone_or_utc(user.timezone if user else None)
    created = 0
    for row in pending:
        library_agent = row.LibraryAgent
        assert library_agent is not None and row.scheduleCron is not None
        listing = row.StoreListingVersion
        created += await create_workflow_schedule(
            workflow_row_id=row.id,
            expert_id=expert_id,
            user_id=user_id,
            cron=row.scheduleCron,
            graph_id=library_agent.agentGraphId,
            graph_version=library_agent.agentGraphVersion,
            name=listing.name if listing else "Expert workflow",
            user_timezone=user_timezone,
        )
    return created


async def delete_workflow_schedule(
    schedule_id: str,
    user_id: str,
    expert_id: str,
    *,
    removal_id: str,
    graph_id: str | None,
    generation: str | None,
) -> None:
    """Drop the install-time schedule of a workflow removed from an expert.

    Removal pauses it before the unlink, so a failure here leaves it paused,
    and ``_delete_schedule_best_effort`` logs it by id. This runs after the
    unlink commits, when the id may already name a newer job, so the
    Scheduler deletes only the paused job of *graph_id* and *generation*
    that carries no receipt but this removal's *removal_id*."""
    await _delete_schedule_best_effort(
        schedule_id,
        user_id,
        expert_id,
        paused_by_removal=removal_id,
        graph_id=graph_id,
        generation=generation,
    )


async def _delete_schedule_best_effort(
    schedule_id: str,
    user_id: str,
    expert_id: str,
    *,
    paused_by_removal: str | None = None,
    graph_id: str | None = None,
    generation: str | None = None,
) -> bool:
    """Never leave a schedule firing with no row pointing at it. One
    immediate retry covers transient RPC blips; a persistent failure is
    logged loudly by id. A surviving orphan is not invisible: it stays
    expert-attributed, so it shows up in the detach preview and is paused
    by the archive detach sweep."""
    last_error: Exception | None = None
    for _attempt in range(2):
        try:
            if paused_by_removal is None:
                await get_scheduler_client().delete_schedule(
                    schedule_id, user_id=user_id
                )
            else:
                await get_scheduler_client().delete_schedule(
                    schedule_id,
                    user_id=user_id,
                    paused_by_removal=paused_by_removal,
                    graph_id=graph_id,
                    generation=generation,
                )
            return True
        except NotFoundError:
            return True
        except Exception as cleanup_error:
            last_error = cleanup_error
    logger.error(
        f"Orphaned schedule #{schedule_id} for expert #{expert_id} "
        f"could not be deleted: {type(last_error).__name__}: {last_error}"
    )
    return False


async def _get_expert_schedules(
    user_id: str, expert_id: str, *, include_paused: bool = False
) -> list:
    schedules = await get_scheduler_client().get_execution_schedules(
        user_id=user_id, kind="graph", include_paused=include_paused
    )
    return [s for s in schedules if s.kind == "graph" and s.expert_id == expert_id]


async def get_detach_preview(user_id: str, expert_id: str) -> ExpertDetachPreview:
    """What archiving this expert would pause — drives the confirm dialog
    so triggers are never silently orphaned or silently kept firing."""
    schedules = await _get_expert_schedules(user_id, expert_id)
    presets = await prisma.models.AgentPreset.prisma().find_many(
        where={
            "expertId": expert_id,
            "userId": user_id,
            "isDeleted": False,
            "isActive": True,
        }
    )
    return ExpertDetachPreview(
        schedule_names=[s.name or s.cron for s in schedules],
        trigger_names=[p.name for p in presets],
    )


async def detach_expert_triggers(user_id: str, expert_id: str) -> None:
    """Deactivate the expert's presets and pause her schedules.

    Called on archive. Preset deactivation is the loud guard against
    orphaned webhook firing; the run-time gate (``enforce_expert_run_budget``
    refusing archived/paused experts) is the backstop for anything missed.

    Schedules are paused, never deleted. Pausing keeps the trigger, inputs
    and credentials on the job, so ``reattach_expert_triggers`` can restore
    the exact schedule on re-hire — and it treats every schedule the same
    whether the roster template seeded it or the user created it themselves
    through the scheduling UI or chat. Deleting used to lose the latter set
    permanently, because only template-seeded cadences are recoverable from
    ``ExpertWorkflow.scheduleCron``.

    Each pause marks its job as the archive's (``paused_by_expert_archive``),
    so re-hire resumes exactly these. Only running schedules are listed, so
    one the user had paused is never marked and stays paused.
    """
    # Only presets this flow turns off are marked, so re-hire restores
    # exactly them — one the user had deliberately disabled before archiving
    # must not come back firing on its own.
    await prisma.models.AgentPreset.prisma().update_many(
        where={
            "expertId": expert_id,
            "userId": user_id,
            "isDeleted": False,
            "isActive": True,
        },
        data={"isActive": False, "deactivatedByExpertArchive": True},
    )
    # Routines are copilot-turn schedules, which `_get_expert_schedules` does
    # not see (it is graph-only), so they need their own pass. Without it an
    # archived expert's routines keep their next run time, re-arm on every
    # tick, and stay listed as scheduled chats for an expert the owner let go.
    await routine_jobs.pause_routines_for_archive(user_id, expert_id)
    scheduler = get_scheduler_client()
    for schedule in await _get_expert_schedules(user_id, expert_id):
        try:
            await scheduler.pause_schedule(
                schedule.id, user_id=user_id, for_expert_archive=True
            )
        except Exception as e:
            # A schedule that refuses to pause keeps firing, so the run-time
            # gate is what actually stops it. Log by id so the survivor is
            # findable; it stays expert-attributed and a later detach retries.
            logger.warning(
                f"Failed to pause schedule #{schedule.id} while detaching "
                f"expert #{expert_id}: {type(e).__name__}: {e}"
            )


# How long a cancelled removal waits for a pause already sent. The wait bounds
# only the reply: a pause written later than this finds the undo's record and
# changes nothing.
_PAUSE_SETTLE_SECONDS = 5


class RemovalPause(NamedTuple):
    """One pause a workflow removal made, kept in memory so the removal can
    undo it or delete the job afterwards. The receipt stored on the job
    itself is ``WorkflowRemovalReceipt``."""

    schedule_id: str
    # The receipt the pause left on the job; only this id undoes it.
    removal_id: str
    # The paused job's generation, so a newer job reusing the id is left alone.
    generation: str | None


async def suspend_workflow_triggers(
    user_id: str,
    expert_id: str,
    graph_id: str | None,
    *,
    lock: "AsyncClusterLock",
    paused: list[RemovalPause],
    install_schedule_id: str | None = None,
    workflow_id: str | None = None,
) -> list[str]:
    """Pause every schedule of a workflow being removed, and name the ones
    the expert made itself.

    ``ExpertWorkflow.scheduleId`` records only the install-time schedule. A
    cron the expert made through ``run_agent`` is stored separately, so
    without this an uninstalled workflow keeps firing under the expert's
    attribution and spending the owner's money. Paused rather than deleted,
    because a schedule the user made themselves is theirs to keep.

    A pause can be undone, so removal pauses before it unlinks and calls
    ``resume_paused_triggers`` with *paused* if the unlink does not commit.
    Each attempt has a unique receipt, so undo is safe even when the
    reply is lost or the user had paused the job already. The install-time
    schedule is paused but not named: removal deletes it after the unlink.
    Each entry of *paused* also names the generation of the job it paused:
    the Scheduler refuses a pause, or that later delete, against a newer job
    reusing the id. The install-time job is marked, so no generic resume
    restarts it once the unlink commits. Each pause names *workflow_id*, the
    installation being removed, so a retry takes over only the receipts of
    earlier attempts on it, never one a committed removal of another
    installation of the graph left behind.

    A paused schedule still marked for re-hire loses the mark, so a re-hire
    after the removal cannot restart it. Webhooks are not touched here:
    ``remove_workflow`` deactivates them in its unlink transaction.
    """
    stopped: list[str] = []
    try:
        removal = _RemovalPauses(user_id, lock, paused, workflow_id)
        # By id: a schedule stored before expert attribution is not listed.
        if install_schedule_id:
            install_job = await _graph_schedule(user_id, install_schedule_id)
            if install_job is not None:
                await removal.pause(
                    install_schedule_id, install_job.generation, install=True
                )
        if graph_id is None:
            return stopped
        for schedule in await _get_expert_schedules(
            user_id, expert_id, include_paused=True
        ):
            if schedule.graph_id != graph_id or schedule.id == install_schedule_id:
                continue
            # Paused ones too: an earlier attempt's pause may still be in
            # effect with its undo on the way. Pausing again takes its receipt
            # over, so that undo can't restart the job once this one commits.
            # A job someone else paused, or another installation's removal,
            # is left as it is.
            if await removal.pause(schedule.id, schedule.generation):
                stopped.append(schedule.name or schedule.cron or schedule.id)
    except ConflictError:
        raise
    except Exception as exc:
        raise ExpertScheduleCleanupError(
            "The workflow's schedules could not be paused. Retry removal."
        ) from exc
    return stopped


async def _graph_schedule(
    user_id: str, schedule_id: str
) -> GraphExecutionJobInfo | None:
    """The graph schedule under *schedule_id*, or None when there is none.

    An install-time schedule is a graph job; nothing else under its id is a
    workflow's to pause."""
    try:
        job = await get_scheduler_client().get_execution_schedule(
            schedule_id, user_id=user_id
        )
    except NotFoundError:
        return None
    return job if isinstance(job, GraphExecutionJobInfo) else None


class _RemovalPauses:
    """One removal's pauses, each recorded in *paused* with its own receipt
    before it is sent, so the removal can undo every pause that may have
    landed."""

    def __init__(
        self,
        user_id: str,
        lock: "AsyncClusterLock",
        paused: list[RemovalPause],
        workflow_id: str | None,
    ):
        self._user_id = user_id
        self._lock = lock
        self._paused = paused
        self._workflow_id = workflow_id
        self._scheduler = get_scheduler_client()

    async def pause(
        self, schedule_id: str, generation: str | None, install: bool = False
    ) -> bool:
        if not await self._lock.refresh():
            raise ConflictError("Workflow removal lost its lock. Please retry.")
        removal_id = uuid.uuid4().hex
        self._paused.append(RemovalPause(schedule_id, removal_id, generation))
        pending = asyncio.ensure_future(
            self._scheduler.pause_schedule(
                schedule_id,
                user_id=self._user_id,
                removal_id=removal_id,
                generation=generation,
                removing_install=install,
                removal_workflow=self._workflow_id,
            )
        )
        try:
            return await asyncio.shield(pending)
        except asyncio.CancelledError:
            # Give an in-flight write time to finish. Even if its reply
            # never arrives, undo can check the receipt in the job store,
            # and an undo that arrives first leaves a record there that
            # makes this pause a no-op when it lands.
            try:
                await asyncio.wait_for(pending, timeout=_PAUSE_SETTLE_SECONDS)
            except Exception:
                logger.warning("Pause reply unavailable during workflow removal")
            raise
        except NotFoundError:
            # Concurrent deletion already stopped this trigger, or the id
            # now names a newer job, which is left alone.
            self._paused.pop()
            return False


async def resume_paused_triggers(
    user_id: str,
    attempts: list[RemovalPause],
    *,
    lock: "AsyncClusterLock",
) -> None:
    """Undo only writes made by this removal, while it still owns the lease."""
    scheduler = get_scheduler_client()
    for schedule_id, removal_id, _generation in attempts:
        if not await lock.refresh():
            logger.warning("Skipping rollback after losing the workflow removal lease")
            return
        try:
            await scheduler.resume_schedule(
                schedule_id, user_id=user_id, undo_removal=removal_id
            )
        except Exception as e:
            # The workflow is still installed, so the owner can resume it
            # from the Team page.
            logger.warning(
                f"Could not resume schedule #{schedule_id} after a failed "
                f"workflow removal: {type(e).__name__}: {e}"
            )


async def reattach_expert_triggers(
    user_id: str, expert_id: str, *, lease: "AsyncClusterLock | None" = None
) -> None:
    """Reverse of ``detach_expert_triggers``, for re-hire revival:
    reactivate the presets archiving deactivated (never ones the user had
    turned off themselves) and resume the schedules archiving paused.

    Only schedules marked ``paused_by_expert_archive`` resume, whoever
    created them; an unmarked paused schedule stays paused. APScheduler
    recomputes the next fire from the trigger, so a long-archived expert
    resumes at her next cadence rather than replaying every run she missed.

    Runs under the expert's ``workflow_trigger_lock``. A caller that already
    holds it passes it as *lease*, as re-hire does: it takes the lease
    before lifting the pause, so a removal holding it refuses the re-hire
    before any counter is reset.
    """
    # Local import avoids the experts_db -> scheduling module cycle. Re-hire
    # may happen after a personal-org conversion, so restoring a trigger also
    # moves its preset to the active owner's current private tenancy.
    from backend.api.features.experts.experts_db import resolve_private_expert_tenancy

    organization_id, team_id = await resolve_private_expert_tenancy(user_id, expert_id)
    if lease is not None:
        await _reattach_expert_triggers(user_id, expert_id, organization_id, team_id)
        return
    # Under the lease removal holds from its sweep to its unlink, so no
    # trigger restored here appears after removal has stopped its workflow.
    async with workflow_trigger_lock(user_id, expert_id):
        await _reattach_expert_triggers(user_id, expert_id, organization_id, team_id)


async def _reattach_expert_triggers(
    user_id: str, expert_id: str, organization_id: str, team_id: str | None
) -> None:
    await prisma.models.AgentPreset.prisma().update_many(
        where={
            "expertId": expert_id,
            "userId": user_id,
            "isDeleted": False,
            "deactivatedByExpertArchive": True,
        },
        data={
            "isActive": True,
            "deactivatedByExpertArchive": False,
            "organizationId": organization_id,
            "teamId": team_id,
        },
    )
    # Scoped to the routines archiving paused, never one the owner had already
    # switched off — the same distinction `deactivatedByExpertArchive` draws
    # for presets just above.
    await routine_jobs.resume_routines_after_revive(user_id, expert_id)
    scheduler = get_scheduler_client()
    for schedule in await _get_expert_schedules(
        user_id, expert_id, include_paused=True
    ):
        try:
            await scheduler.resume_schedule(
                schedule.id, user_id=user_id, only_if_paused_by_expert_archive=True
            )
        except Exception as e:
            logger.warning(
                f"Failed to resume schedule #{schedule.id} while reviving "
                f"expert #{expert_id}: {type(e).__name__}: {e}"
            )


async def resume_expert_workflow_schedule(
    user_id: str, expert: Expert, workflow_id: str, schedule_id: str, fingerprint: str
) -> None:
    """Resume the schedule the owner saw, if it is still unchanged.

    *fingerprint* is the one the schedule listing gave the owner. The
    scheduler compares it with its own stored job, so the request never
    carries the configuration itself."""
    if not any(w.id == workflow_id for w in expert.workflows):
        raise NotFoundError("Schedule not found")
    await get_scheduler_client().resume_expert_schedule(
        user_id=user_id,
        expert_id=expert.id,
        workflow_id=workflow_id,
        schedule_id=schedule_id,
        fingerprint=fingerprint,
    )


async def pause_expert_schedules(user_id: str, expert_id: str, reason: str) -> bool:
    """Pause the expert's scheduled/triggered runs (chat is untouched) and
    log the pause. Returns False when already paused (no double events).
    Its memory crons (nightly dream) and weekly community rebuild pause with
    them; that part is bounded by the registry deadline and fails soft.

    Refuses archived experts so a pause can't silently mutate a row the rest
    of the API reports as not-found; the archive flow itself pauses BEFORE
    flipping ``isArchived`` (see ``experts_db.archive_expert``)."""
    updated = await prisma.models.Expert.prisma().update_many(
        where={
            "id": expert_id,
            **owner_access_where(user_id),
            "isArchived": False,
            "schedulesPausedAt": None,
        },
        data={"schedulesPausedAt": datetime.now(timezone.utc)},
    )
    if updated == 0:
        return False
    await prisma.models.ExpertPauseEvent.prisma().create(
        data={"expertId": expert_id, "reason": reason}
    )
    await sync_expert_scope(user_id, expert_id, active=False)
    return True


# has_open_weekly_budget_pause finds a weekly-budget pause by this prefix,
# in pause rows already stored as well as new ones. Changing it would leave
# every stored weekly pause one the weekly Reset can't lift.
WEEKLY_PAUSE_REASON_PREFIX = "Weekly credit budget reached"


async def has_open_weekly_budget_pause(
    expert_id: str, client: Prisma | None = None
) -> bool:
    """True when the expert's open pause was caused by the weekly budget (as
    opposed to a manual pause), the only pause a weekly-counter reset can
    safely lift."""
    event = await prisma.models.ExpertPauseEvent.prisma(client).find_first(
        where={"expertId": expert_id, "clearedAt": None},
        order={"createdAt": "desc"},
    )
    return event is not None and event.reason.startswith(WEEKLY_PAUSE_REASON_PREFIX)


async def resume_expert_schedules(
    user_id: str, expert_id: str, reset_all_windows: bool = True
) -> bool:
    """One-click reversal of a pause; stamps the open pause event.

    Also forgives the tracked spend (every window) unless
    ``reset_all_windows`` is False: after a budget pause the counter still
    reads >= budget, so without the reset the very next fire would re-pause
    her and Resume would be a no-op until the ISO week rolls over. Resuming
    is the user explicitly accepting more spend this week — the durable
    billing ledger is untouched, only the guardrail's counter restarts. The
    weekly Reset button passes ``reset_all_windows=False`` because it has
    already restarted the weekly counter and must leave the daily and 5-hour
    counters alone.

    The counters are reset before anything else changes, each one tried even
    when another fails. If any of them could not be reset, the pause stays as
    it is (its column, its open events and the memory crons) and
    ``BudgetResetFailedError`` tells the owner to try again: a counter left
    full would otherwise stop the runs the owner was just told can start.

    Refuses archived experts: resuming one would un-pause schedules for an
    expert every other surface 404s on (the route would then report 404
    anyway, AFTER the mutation already landed). Revival goes through the
    re-hire flow, which clears ``isArchived`` before resuming.

    The expert's memory crons resume with the schedules (registered if the
    expert never had any); that part is bounded by the registry deadline
    and fails soft."""
    owned: prisma.types.ExpertWhereInput = {
        "id": expert_id,
        **owner_access_where(user_id),
        "isArchived": False,
    }
    if reset_all_windows:
        # Only the owner's own expert gets its counters reset.
        if await prisma.models.Expert.prisma().find_first(where=owned) is None:
            return False
        if not await reset_weekly_spend(expert_id):
            raise BudgetResetFailedError(expert_id)
    updated = await prisma.models.Expert.prisma().update_many(
        where=owned, data={"schedulesPausedAt": None}
    )
    if updated == 0:
        return False
    await prisma.models.ExpertPauseEvent.prisma().update_many(
        where={"expertId": expert_id, "clearedAt": None},
        data={"clearedAt": datetime.now(timezone.utc)},
    )
    await sync_expert_scope(user_id, expert_id, active=True)
    return True


async def enforce_expert_run_budget(
    user_id: str, expert_id: str, *, short_windows: bool = True
) -> None:
    """Run-start gate for expert-attributed executions: schedules, triggers,
    and agent runs launched from an expert's chat (``run_agent`` passes the
    session's expert_id). Chat turns are not executions, nor is ``run_block``, but a
    paid block of a team's expert asks this too, and so does each run of its routines.

    Raises ExpertRunPausedError when the expert is archived, paused, has
    hit her weekly credit budget — breaching pauses her and posts an
    in-thread message — or has spent a daily or 5-hour limit, which only
    blocks the run. Approaching the budget posts a once-per-week warning.

    A spent daily or 5-hour limit stops new runs only. A run already started,
    resumed after its review or requeued, passes ``short_windows=False``: the
    weekly budget and a pause still stop it, but those limits don't hold it up.

    An expert a team owns has the same limits, for the runs of all its members
    together (`_enforce_team_budget`).

    The spend read is a snapshot, not an atomic reservation: N runs firing
    in the same instant can each pass the check before any of them meters
    cost. That overshoot is bounded by per-run cost × concurrent firings,
    the next gate check pauses her, and the durable wallet (credit system)
    is charged correctly regardless — this gate is a churn guardrail, not
    the billing ledger, so the simpler check is the deliberate trade-off.
    """
    expert = await prisma.models.Expert.prisma().find_first(
        where={
            "id": expert_id,
            "OR": [owner_access_where(user_id), team_expert_at_work_where(user_id)],
        }
    )
    if expert is None:
        raise ExpertRunPausedError("Expert is unavailable.", expert_id)
    if expert.ownerType == OwnerType.TEAM:
        await _enforce_team_budget(expert, short_windows=short_windows)
        return
    if expert.isArchived:
        raise ExpertRunPausedError(
            f"{expert.name} is archived; her schedules do not run.", expert_id
        )
    if expert.schedulesPausedAt is not None:
        raise ExpertRunPausedError(f"{expert.name}'s schedules are paused.", expert_id)
    # The weekly budget first: its breach pauses the schedules until the
    # owner resumes them, which a spent daily or 5-hour limit, lifting on its
    # own, must not hide.
    await _enforce_weekly_budget(user_id, expert)
    if short_windows:
        await _enforce_short_windows(user_id, expert)


async def _enforce_weekly_budget(user_id: str, expert: prisma.models.Expert) -> None:
    budget = effective_weekly_budget(expert)
    if budget is None:
        return
    spent = await get_weekly_spend(expert.id)
    if spent >= budget:
        await pause_expert_schedules(
            user_id,
            expert.id,
            reason=f"{WEEKLY_PAUSE_REASON_PREFIX} ({spent}/{budget})",
        )
        await _post_budget_message(user_id, expert, spent, budget, breached=True)
        raise ExpertRunPausedError(
            f"{expert.name} hit her weekly credit budget ({spent}/{budget}); "
            "schedules are paused until you resume them.",
            expert.id,
        )
    if spent >= int(budget * _BUDGET_WARN_FRACTION):
        await _post_budget_message(user_id, expert, spent, budget, breached=False)


async def refuse_while_team_expert_is_stopped(user_id: str, expert_id: str) -> None:
    """Raise what a run of the team's expert that is resumed now would be refused
    with, for whoever is about to use up the one signal that resumes it. Nothing
    for an expert of the person's own, or one they can't work with any more.

    Raises:
        ExpertRunPausedError: it is paused, or switched off for *user_id*.
    """
    expert = await prisma.models.Expert.prisma().find_first(
        where={
            "id": expert_id,
            "ownerType": OwnerType.TEAM,
            **team_expert_at_work_where(user_id),
        }
    )
    if expert is not None:
        await refuse_while_team_experts_are_off(user_id, expert_id)
        await _enforce_team_budget(expert, short_windows=False)


async def refuse_while_team_experts_are_off(user_id: str, expert_id: str) -> None:
    """A run of a team's expert that waited goes on only where a chat with one would
    (`team_expert_chats_enabled`).

    Raises:
        ExpertRunPausedError: they are switched off for *user_id*, or whether they
            are can't be read.
    """
    if not await team_expert_chats_enabled(user_id):
        raise ExpertRunPausedError(
            "The team's expert isn't available to you right now.", expert_id
        )


async def _enforce_team_budget(
    expert: prisma.models.Expert, *, short_windows: bool
) -> None:
    """The limits of an expert a team owns. Its runs are its members', so one
    who starts a run may be refused for what the others spent, and reaching the
    weekly budget pauses it for them all. The refusal says so in the chat that
    asked; no message goes to anybody else's."""
    if expert.schedulesPausedAt is not None:
        raise ExpertRunPausedError(
            f"{expert.name} is paused. {_MANAGERS} can resume it.", expert.id
        )
    budget = effective_weekly_budget(expert)
    if budget is not None and (spent := await get_weekly_spend(expert.id)) >= budget:
        await _pause_team_expert(
            expert, f"{WEEKLY_PAUSE_REASON_PREFIX} ({spent}/{budget})"
        )
        raise ExpertRunPausedError(
            f"{expert.name} has used its credits for this week ({spent}/{budget}), "
            f"so it is paused. {_MANAGERS} can resume it.",
            expert.id,
        )
    if not short_windows:
        return
    if (past := await short_window_used_up(expert)) is not None:
        window, spent, cap = past
        raise ExpertRunPausedError(
            f"{expert.name} has used its {_WINDOW_LABELS[window]} credits "
            f"({spent}/{cap}). New runs can start again at "
            f"{window_end(window):%H:%M} UTC, or once someone who manages "
            "the team's experts resets the limit.",
            expert.id,
        )


async def short_window_used_up(
    expert: prisma.models.Expert,
) -> tuple[SpendWindow, int, int] | None:
    """The daily or 5-hour limit it has used up, with what it spent and the limit."""
    now = spend_now()
    for window, cap in _short_caps(expert):
        spent = await get_spend(expert.id, window, now)
        if spent >= cap:
            return window, spent, cap
    return None


_MANAGERS = "Someone who manages the team's experts"


async def _pause_team_expert(expert: prisma.models.Expert, reason: str) -> None:
    """Pause it, unless it already is, with the record of why. No audit row: one
    names who acted, and nobody did."""
    async with transaction() as tx:
        paused = await tx.expert.update_many(
            where={
                "id": expert.id,
                "ownerType": OwnerType.TEAM,
                "isArchived": False,
                "schedulesPausedAt": None,
            },
            data={"schedulesPausedAt": datetime.now(timezone.utc)},
        )
        if paused == 0:
            return
        await tx.expertpauseevent.create(data={"expertId": expert.id, "reason": reason})


def _short_caps(expert: prisma.models.Expert) -> list[tuple[SpendWindow, int]]:
    """The daily and 5-hour limits it has."""
    caps: list[tuple[SpendWindow, int | None]] = [
        ("fivehour", effective_five_hour_budget(expert)),
        ("day", effective_daily_budget(expert)),
    ]
    return [(window, cap) for window, cap in caps if cap is not None]


_WINDOW_LABELS: dict[SpendWindow, str] = {
    "day": "daily",
    "fivehour": "5-hour",
}


async def _enforce_short_windows(user_id: str, expert: prisma.models.Expert) -> None:
    """Block a new run when a daily or 5-hour cap is spent. These caps never
    pause the schedules: the counter restarts on its own when the window
    rolls over, so runs resume then (or at once on the owner's reset), and
    the blocked fires are simply skipped. A run already started isn't
    checked here. One thread message per window, and one more each time the
    owner resets it.

    The spend and the message read one clock, taken before the reads, so a
    read that runs past the end of a window is reported as that window's."""
    now = spend_now()
    for window, cap in _short_caps(expert):
        spent = await get_spend(expert.id, window, now)
        if spent < cap:
            continue
        await _post_window_message(user_id, expert, window, spent, cap, now)
        label = _WINDOW_LABELS[window]
        raise ExpertRunPausedError(
            f"{expert.name} hit her {label} credit limit ({spent}/{cap}); "
            "new runs can start again when it resets.",
            expert.id,
        )


async def _post_window_message(
    user_id: str,
    expert: prisma.models.Expert,
    window: SpendWindow,
    spent: int,
    cap: int,
    now: datetime,
) -> None:
    """Tell the owner a short limit stopped a run, in the window *now* falls
    in, the one its spend was read from. Deduped via the deterministic
    message id: once per expert per window, and once more each time the
    owner resets it there, so a limit reset and used up again in the same
    window is said again. Never raises."""
    if expert.organizationId is None:
        return
    label = _WINDOW_LABELS[window]
    bucket = window_start(window, now).isoformat()
    resets_so_far = await get_reset_count(expert.id, window, now)
    message_id = str(
        uuid.uuid5(
            _POST_NAMESPACE,
            f"budget-{window}:{expert.id}:{bucket}:{resets_so_far}",
        )
    )
    resets = window_end(window, now).strftime("%H:%M UTC")
    content = (
        f"I've reached my {label} credit limit ({spent} of {cap} credits), "
        f"so new runs are skipped until it resets at {resets}. You can also "
        "reset it on my page, which you can open from the Team page."
    )
    try:
        await chat_db.append_expert_run_message(
            user_id=user_id,
            expert_id=expert.id,
            content=content,
            message_id=message_id,
            organization_id=expert.organizationId,
            team_id=expert.teamId,
        )
    except Exception as e:
        logger.warning(
            f"Failed to post {window} limit message for expert #{expert.id}: "
            f"{type(e).__name__}: {e}"
        )


async def _post_budget_message(
    user_id: str,
    expert: prisma.models.Expert,
    spent: int,
    budget: int,
    breached: bool,
) -> None:
    """Post the warning/pause message into the expert's thread. Deduped to
    once per expert per week per kind via the deterministic message id.
    Never raises — a failed post must not affect the run decision."""
    if expert.organizationId is None:
        return
    year, week, _ = datetime.now(timezone.utc).isocalendar()
    kind = "pause" if breached else "warn"
    message_id = str(
        uuid.uuid5(_POST_NAMESPACE, f"budget-{kind}:{expert.id}:{year}-W{week:02d}")
    )
    if breached:
        content = (
            f"I've hit my weekly credit budget ({spent} of {budget} credits), "
            "so my scheduled runs and triggers are paused for now. Chat with "
            "me anytime — and you can resume my schedules from the Team page "
            "whenever you're ready."
        )
    else:
        content = (
            f"Heads up — I've used {spent} of my {budget} weekly credits. "
            "If I reach the cap, my scheduled runs pause until you raise it "
            "or resume me from the Team page."
        )
    try:
        await chat_db.append_expert_run_message(
            user_id=user_id,
            expert_id=expert.id,
            content=content,
            message_id=message_id,
            organization_id=expert.organizationId,
            team_id=expert.teamId,
        )
    except Exception as e:
        logger.warning(
            f"Failed to post budget {kind} message for expert #{expert.id}: "
            f"{type(e).__name__}: {e}"
        )
