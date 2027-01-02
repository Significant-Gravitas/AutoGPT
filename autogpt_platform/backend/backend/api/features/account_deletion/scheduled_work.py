"""Stop a closing account's scheduled, triggered and running work."""

import asyncio
import contextlib
import logging

from prisma.models import AgentNode, AgentPreset, ChatSession
from prisma.types import ChatSessionWhereInput

from backend.api.features.account_deletion.autopilot_work import (
    cancel_autopilot_turns,
    unlink_chat_platforms,
)
from backend.api.features.account_deletion.best_effort import (
    attempt_step,
    log_step_failure,
)
from backend.data.execution import (
    ExecutionStatus,
    get_graph_execution_ids,
    get_graph_execution_status,
)
from backend.data.graph import set_node_webhook
from backend.executor.scheduler import SchedulerClient
from backend.executor.utils import (
    STATUS_POLL_SECONDS,
    send_graph_execution_cancels,
    stop_graph_execution,
)
from backend.util.clients import get_scheduler_client
from backend.util.concurrency import gather_bounded

logger = logging.getLogger(__name__)

# How long a stop waits for its run to end; every cancel has gone out by then.
# Listed runs don't cascade, as a child run is listed too; one found later does.
STOP_WAIT_TIMEOUT_SECONDS = 1.0
# How many of the user's runs are stopped at a time.
STOP_CONCURRENCY = 4
# How long, in all, the second lookup waits for runs whose stops timed out to end,
# so a child one of them was starting is listed by then.
LATE_CHILD_WAIT_SECONDS = 5.0
# The most the run stops add to the request, under the web proxy's 30 s limit;
# past it the remaining waits are skipped, the cancels having gone out first.
RUN_STOPS_DEADLINE_SECONDS = 20.0

# No executor holds such a run, so it ignores a cancel; its stop ends it at once.
_IDLE_STATUSES = [
    ExecutionStatus.INCOMPLETE,
    ExecutionStatus.QUEUED,
    ExecutionStatus.REVIEW,
]
_UNFINISHED_STATUSES = [*_IDLE_STATUSES, ExecutionStatus.RUNNING]


async def stop_user_work(user_id: str) -> None:
    """Stop everything that can start or keep doing work for the user.

    In order, so nothing new starts after its kind is listed:
    1. What starts work without a login: every schedule, the webhook
       triggers, and the chat links that start AutoPilot turns.
    2. AutoPilot turns, queued then running (they can start runs).
    3. Unfinished graph runs.

    Residual gaps: a schedule fire or webhook delivery already under way can
    still add a run or turn; a turn dispatched but not yet picked up by an
    executor misses its cancel; a run can start an AutoPilot turn (AutoPilot
    block) between steps 2 and 3; until the account is closed, a request
    from the user's own session can start work too; and a schedule or trigger
    whose removal failed is not retried here (the erasure reruns this). Once
    the account is closed, the gates of runs, AutoPilot turns, webhook
    deliveries and memory crons (``is_user_refused``) refuse it anyway, so a
    leftover can't start work.

    Best effort: each call that fails is logged and the rest still run, and
    this never raises, so the account can still be closed. Every call is
    bounded in time: it waits up to 5 s for running AutoPilot turns to end,
    and with every service hung it returns in about a minute, plus at most
    ``RUN_STOPS_DEADLINE_SECONDS`` for stopping its unfinished runs.
    """
    if not user_id:
        # An empty id would turn the run listing into "every user's runs".
        logger.error("Account deletion stopped no work: no user id was given")
        return
    await asyncio.gather(
        _remove_schedules(user_id),
        _stop_webhook_triggers(user_id),
        unlink_chat_platforms(user_id),
    )
    await cancel_autopilot_turns(user_id)
    await _stop_unfinished_runs(user_id)


async def stop_member_work_in_org(
    user_id: str, organization_id: str, team_id: str | None = None
) -> None:
    """Remove the schedules of a member leaving one organization, or one of
    its teams (*team_id*), and stop the Otto turns of their chats there.
    Their work elsewhere goes on; their runs there are stopped by the
    removal (`orgs.member_runs`).

    Their webhook triggers and chat links need nothing: with the membership
    suspended, no run or turn of theirs can start in the organization. Best
    effort, as `stop_user_work`; the removal then refuses while a schedule of
    theirs is left there.
    """
    try:
        scheduler = get_scheduler_client()
    except Exception as e:
        log_step_failure("reach the scheduler", user_id, e)
    else:
        await _remove_listed_schedules(scheduler, user_id, organization_id, team_id)
    where: ChatSessionWhereInput = {
        "userId": user_id,
        "organizationId": organization_id,
    }
    if team_id is not None:
        where["teamId"] = team_id
    chats = await attempt_step(
        "list chats in the organization",
        user_id,
        ChatSession.prisma().find_many(where=where),
    )
    await cancel_autopilot_turns(user_id, {chat.id for chat in chats or []})


async def _remove_schedules(user_id: str) -> None:
    try:
        scheduler = get_scheduler_client()
    except Exception as e:
        log_step_failure("reach the scheduler", user_id, e)
        return
    await asyncio.gather(
        _remove_listed_schedules(scheduler, user_id),
        attempt_step(
            "remove the morning briefing",
            user_id,
            scheduler.remove_morning_briefing_schedule(user_id=user_id),
        ),
    )
    # The memory crons (nightly batch, skill learning) stay registered: their
    # gate (is_user_refused) skips a closed account, and they resume on their
    # own if it is kept. The erasure removes them. Community rebuilds run from
    # the hourly sweep, whose owner check refuses a closed account too.


async def _remove_listed_schedules(
    scheduler: SchedulerClient,
    user_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> None:
    """Graph and copilot-turn schedules, paused ones (a fired expert's)
    included; with *organization_id*, only those of that organization (and
    of *team_id* there, when given)."""
    schedules = await attempt_step(
        "list schedules",
        user_id,
        scheduler.get_execution_schedules(user_id=user_id, include_paused=True),
    )
    if organization_id is not None:
        schedules = [
            schedule
            for schedule in schedules or []
            if (schedule.organization_id or None) == organization_id
            and (team_id is None or schedule.team_id == team_id)
        ]
    # By job id, not schedule_id: a legacy job has no schedule_id in its args.
    await asyncio.gather(
        *(
            attempt_step(
                f"delete schedule #{schedule.id}",
                user_id,
                scheduler.delete_schedule(schedule_id=schedule.id, user_id=user_id),
            )
            for schedule in schedules or []
        )
    )


async def _stop_webhook_triggers(user_id: str) -> None:
    """Stop the user's webhooks from starting runs.

    A delivery to a webhook's ingress URL needs no login. Disconnecting the
    user's apps removes the webhooks registered with those credentials; this
    also covers the credential-free ones (the generic webhook block, Compass,
    AllQuiet) and any the disconnect missed. The webhooks themselves are left
    for data erasure.
    """
    await asyncio.gather(
        attempt_step("switch off presets", user_id, _deactivate_presets(user_id)),
        _detach_triggered_nodes(user_id),
    )


async def _deactivate_presets(user_id: str) -> int:
    # The switch the expert archive flips: a webhook skips an inactive preset.
    return await AgentPreset.prisma().update_many(
        where={"userId": user_id, "isActive": True},
        data={"isActive": False},
    )


async def _detach_triggered_nodes(user_id: str) -> None:
    """Legacy triggered nodes (migrated to presets at startup, but still run
    by the webhook ingress) have no on/off switch, so they are detached."""
    nodes = await attempt_step(
        "list webhook-triggered nodes",
        user_id,
        AgentNode.prisma().find_many(where={"Webhook": {"is": {"userId": user_id}}}),
    )
    await asyncio.gather(
        *(
            attempt_step(
                f"detach node #{node.id} from its webhook",
                user_id,
                set_node_webhook(node.id, None),
            )
            for node in nodes or []
        )
    )


async def _stop_unfinished_runs(user_id: str) -> None:
    listed: set[str] = set()
    ended: set[str] = set()
    try:
        async with asyncio.timeout(RUN_STOPS_DEADLINE_SECONDS):
            # Idle runs first, listed before the running ones so none slips between.
            idle = await _list_runs(user_id, _IDLE_STATUSES)
            listed.update(idle)
            running = [
                r
                for r in await _list_runs(user_id, [ExecutionStatus.RUNNING])
                if r not in listed
            ]
            listed.update(running)
            await send_graph_execution_cancels(running)
            # An idle run can start before its stop, so its stop can be slow too.
            slow = await _stop_runs(user_id, idle, ended)
            slow += await _stop_runs(user_id, running, ended)
            if not listed:
                return
            await attempt_step(
                "wait for slow runs to end", user_id, _await_end(user_id, slow)
            )
            # A run stopped while it started a child run left the child out of the
            # list; the wait above gives the run time to end, so this lookup can find it.
            # A listed run whose stop failed isn't retried; only unlisted runs are.
            late = [
                r
                for r in await _list_runs(user_id, _UNFINISHED_STATUSES)
                if r not in listed
            ]
            listed.update(late)
            await send_graph_execution_cancels(late)
            await _stop_runs(user_id, late, ended, cascade=True)
    except TimeoutError:
        logger.warning(
            f"Account deletion stopped waiting on the runs of user {user_id} after "
            f"{RUN_STOPS_DEADLINE_SECONDS:.0f}s, with the stops of "
            f"{len(listed - ended)} of its {len(listed)} runs unfinished"
        )


async def _list_runs(user_id: str, statuses: list[ExecutionStatus]) -> list[str]:
    run_ids = await attempt_step(
        "list unfinished runs",
        user_id,
        get_graph_execution_ids(user_id=user_id, statuses=statuses),
    )
    return run_ids or []


async def _stop_runs(
    user_id: str, run_ids: list[str], ended: set[str], cascade: bool = False
) -> list[str]:
    """Stop the runs, and return those still running when their stop gave up."""

    # Built once it has a slot, so a deadline before that leaves no stop unawaited.
    async def stop(run_id: str) -> bool | None:
        done = await attempt_step(
            f"stop run #{run_id}", user_id, _stop_run(user_id, run_id, cascade)
        )
        ended.add(run_id)
        return done

    results = await gather_bounded(
        (stop(run_id) for run_id in run_ids), STOP_CONCURRENCY
    )
    return [run_id for run_id, done in zip(run_ids, results) if done is False]


async def _await_end(user_id: str, run_ids: list[str]) -> None:
    with contextlib.suppress(TimeoutError):
        async with asyncio.timeout(LATE_CHILD_WAIT_SECONDS):
            for run_id in run_ids:
                while await _is_unfinished(user_id, run_id):
                    await asyncio.sleep(STATUS_POLL_SECONDS)


async def _is_unfinished(user_id: str, run_id: str) -> bool:
    status = await get_graph_execution_status(user_id=user_id, execution_id=run_id)
    return status in _UNFINISHED_STATUSES


async def _stop_run(user_id: str, run_id: str, cascade: bool) -> bool:
    try:
        await stop_graph_execution(
            user_id=user_id,
            graph_exec_id=run_id,
            wait_timeout=STOP_WAIT_TIMEOUT_SECONDS,
            cascade=cascade,
        )
    except TimeoutError:
        logger.warning(
            f"Account deletion sent a stop to run #{run_id} of user {user_id}, "
            f"which had not stopped after {STOP_WAIT_TIMEOUT_SECONDS:.0f}s"
        )
        return False
    return True
