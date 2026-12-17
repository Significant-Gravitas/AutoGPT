"""The runs a member has going in an org, stopped when they leave it."""

import asyncio
import logging

from backend.data import execution as execution_db
from backend.data.execution import ExecutionStatus
from backend.executor.utils import send_graph_execution_cancel, stop_graph_execution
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


async def stop_member_runs(org_id: str, user_id: str) -> None:
    """Stop the runs ``user_id`` started in ``org_id`` that haven't finished.

    Called after the response once they've been removed from the org: a run
    they started while they were a member is stopped there rather than left
    running, billed to the org. That includes runs they deleted from their
    history, as deleting a run doesn't stop it. The removal has already
    happened, so nothing here fails it: a lookup or a stop that fails is
    logged, and the runs the other lookup found are still stopped.
    """
    logger.info(
        f"Stopping the runs of user {user_id}, who was removed from org {org_id}"
    )
    visible, deleted = await asyncio.gather(
        _unfinished_runs(org_id, user_id, deleted=False),
        _unfinished_runs(org_id, user_id, deleted=True),
    )
    # Every cancel goes out first: the slots below bound only the waits for runs to end.
    await _send_cancels(org_id, user_id, [*visible, *deleted])
    await gather_bounded(
        [
            *(_stop(org_id, user_id, run_id) for run_id in visible),
            # Lookups skip deleted runs, so a deleted one's stop can only send
            # its cancel, not wait to see it end. That's enough: only a running
            # one would carry on, since a deleted run is never resumed.
            *(_stop(org_id, user_id, run_id, wait_timeout=0) for run_id in deleted),
        ],
        STOP_CONCURRENCY,
    )
    # Then each run's unfinished children: one in no lookup (started as its parent
    # stopped, or given the member's own org once they left) or whose stop failed.
    await gather_bounded(
        (
            _stop_unfinished_children(org_id, user_id, run_id)
            for run_id in [*visible, *deleted]
        ),
        STOP_CONCURRENCY,
    )
    logger.info(
        f"Finished stopping the {len(visible) + len(deleted)} listed runs, and their "
        f"children, of user {user_id}, "
        f"who was removed from org {org_id}"
    )


async def _unfinished_runs(org_id: str, user_id: str, deleted: bool) -> list[str]:
    try:
        return await execution_db.get_graph_execution_ids(
            user_id=user_id,
            organization_id=org_id,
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


async def _stop_unfinished_children(org_id: str, user_id: str, run_id: str) -> None:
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
    await _send_cancels(org_id, user_id, children)
    for child_id in children:
        await _stop(org_id, user_id, child_id, cascade=True)


async def _send_cancels(org_id: str, user_id: str, run_ids: list[str]) -> None:
    for run_id in run_ids:
        try:
            await send_graph_execution_cancel(graph_exec_id=run_id)
        except Exception:
            logger.warning(
                f"Couldn't send the cancel to run #{run_id} of user {user_id}, "
                f"who was removed from org {org_id}; its stop sends it again",
                exc_info=True,
            )


async def _stop(
    org_id: str,
    user_id: str,
    graph_exec_id: str,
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
