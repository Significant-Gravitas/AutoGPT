"""The runs a member has going in an org, stopped when they leave it."""

import asyncio
import logging

from backend.api.features.account_deletion.scheduled_work import (
    RUN_STOPS_DEADLINE_SECONDS,
)
from backend.data import execution as execution_db
from backend.data.execution import ExecutionStatus
from backend.executor.utils import (
    CHILD_STOP_WAIT_SECONDS,
    send_graph_execution_cancels,
    stop_graph_execution,
)
from backend.util.concurrency import gather_bounded

logger = logging.getLogger(__name__)

# A run in any of these hasn't finished: it's waiting in the queue or for
# input, running, or paused for a review.
UNFINISHED_STATUSES = [
    ExecutionStatus.QUEUED,
    ExecutionStatus.INCOMPLETE,
    ExecutionStatus.RUNNING,
    ExecutionStatus.REVIEW,
]

# How many of the member's runs are stopped at a time.
STOP_CONCURRENCY = 4


async def stop_member_runs(
    org_id: str, user_id: str, team_id: str | None = None
) -> None:
    """Stop the runs ``user_id`` started in ``org_id`` (in ``team_id`` there,
    when given) that haven't finished.

    Called as they are removed from the org, before their runs there are
    deleted: a run they started while they were a member is stopped rather
    than left running, billed to the org. That includes runs they deleted
    from their history, as deleting a run doesn't stop it. Nothing here
    fails the removal: a lookup or a stop that fails is logged, and the runs
    the other lookup found are still stopped. The removal waits for the runs
    to end for ``RUN_STOPS_DEADLINE_SECONDS`` at most, as account deletion
    does: every run has been sent its cancel by then, and the runs not yet
    seen to end are logged.
    """
    logger.info(
        f"Stopping the runs of user {user_id}, who was removed from org {org_id}"
    )
    unconfirmed: set[str] = set()
    deadline = asyncio.timeout(RUN_STOPS_DEADLINE_SECONDS)
    try:
        async with deadline:
            listed = await _stop_listed_runs(org_id, user_id, team_id, unconfirmed)
    except TimeoutError:
        if not deadline.expired():
            raise
        logger.warning(
            f"Stopped waiting after {RUN_STOPS_DEADLINE_SECONDS:.0f}s on the runs "
            f"of user {user_id}, who was removed from org {org_id}: their cancels "
            f"went out, but {len(unconfirmed)} weren't seen to end: "
            f"{', '.join(sorted(unconfirmed)) or 'none listed yet'}"
        )
        return
    logger.info(
        f"Finished stopping the {listed} listed runs, and their children, of user "
        f"{user_id}, who was removed from org {org_id}"
    )


async def _stop_listed_runs(
    org_id: str, user_id: str, team_id: str | None, unconfirmed: set[str]
) -> int:
    """List the member's unfinished runs, send each its cancel, then wait, a few
    at a time, for them and their unfinished children to end. *unconfirmed*
    holds each run not yet seen to end. Returns how many runs it listed."""
    visible, deleted = await asyncio.gather(
        _unfinished_runs(org_id, user_id, team_id, deleted=False),
        _unfinished_runs(org_id, user_id, team_id, deleted=True),
    )
    # Every cancel goes out first: the slots below bound only the waits for runs
    # to end. A deleted run gets its cancel and nothing more: a stop can't read
    # it to wait for it, and nothing resumes a deleted run.
    await send_graph_execution_cancels([*visible, *deleted])
    unconfirmed.update(visible)
    await gather_bounded(
        (_stop(org_id, user_id, run_id, unconfirmed) for run_id in visible),
        STOP_CONCURRENCY,
    )
    # Then each run's unfinished children: one in no lookup (started as its parent
    # stopped, or given the member's own org once they left) or whose stop failed.
    await gather_bounded(
        (
            _stop_unfinished_children(org_id, user_id, run_id, unconfirmed)
            for run_id in [*visible, *deleted]
        ),
        STOP_CONCURRENCY,
    )
    return len(visible) + len(deleted)


async def _unfinished_runs(
    org_id: str, user_id: str, team_id: str | None, deleted: bool
) -> list[str]:
    try:
        return await execution_db.get_graph_execution_ids(
            user_id=user_id,
            organization_id=org_id,
            team_id=team_id,
            statuses=UNFINISHED_STATUSES,
            deleted=deleted,
        )
    except Exception:
        logger.warning(
            f"Couldn't look up the {'deleted ' if deleted else ''}runs of user "
            f"{user_id}, who was removed from org {org_id}, to stop them",
            exc_info=True,
        )
        return []


async def _stop_unfinished_children(
    org_id: str, user_id: str, run_id: str, unconfirmed: set[str]
) -> None:
    try:
        children = await execution_db.get_unfinished_child_graph_execution_ids(
            run_id, user_id=user_id
        )
    except Exception:
        logger.warning(
            f"Couldn't look up the child runs of run #{run_id} of user {user_id}, "
            f"who was removed from org {org_id}, to stop them",
            exc_info=True,
        )
        return
    await send_graph_execution_cancels(children)
    unconfirmed.update(children)
    for child_id in children:
        await _stop(
            org_id,
            user_id,
            child_id,
            unconfirmed,
            wait_timeout=CHILD_STOP_WAIT_SECONDS,
            cascade=True,
        )


async def _stop(
    org_id: str,
    user_id: str,
    graph_exec_id: str,
    unconfirmed: set[str],
    wait_timeout: float = 15.0,
    cascade: bool = False,
) -> None:
    try:
        await stop_graph_execution(
            user_id=user_id,
            graph_exec_id=graph_exec_id,
            wait_timeout=wait_timeout,
            cascade=cascade,
        )
    except Exception:
        logger.warning(
            f"Couldn't stop run #{graph_exec_id} of user {user_id}, "
            f"who was removed from org {org_id}",
            exc_info=True,
        )
        return
    unconfirmed.discard(graph_exec_id)
