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
# The most the last pass takes, which sends the unfinished children of every
# listed run their cancels once the waits are over, run out or not.
CHILD_CANCELS_TIMEOUT_SECONDS = 5.0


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
    the other lookup found are still stopped.

    Every run is sent its cancel before any wait, and so is each unfinished
    child of a run once the waits are over; those are never cut off. The
    waits are: they end ``RUN_STOPS_DEADLINE_SECONDS`` after this starts, as
    account deletion's do, so the lookups and the first cancels come out of
    that time, and the runs not seen to end by then are logged. The stops
    take at most ``RUN_STOPS_DEADLINE_SECONDS`` plus
    ``CHILD_CANCELS_TIMEOUT_SECONDS`` (25 s) whenever the lookups and the
    first cancels end within the deadline; the cancels give up after
    ``CANCELS_TIMEOUT_SECONDS``.
    """
    logger.info(
        f"Stopping the runs of user {user_id}, who was removed from org {org_id}"
    )
    started = asyncio.get_running_loop().time()
    visible, deleted = await asyncio.gather(
        _unfinished_runs(org_id, user_id, team_id, deleted=False),
        _unfinished_runs(org_id, user_id, team_id, deleted=True),
    )
    listed = [*visible, *deleted]
    # A deleted run gets its cancel and nothing more: a stop can't read it to
    # wait for it, and nothing resumes a deleted run.
    listed_cancelled = await send_graph_execution_cancels(listed)
    unconfirmed = set(visible)
    # The waits get what is left of the deadline, which may be nothing.
    deadline = asyncio.timeout_at(started + RUN_STOPS_DEADLINE_SECONDS)
    try:
        async with deadline:
            await _wait_for_runs(org_id, user_id, visible, listed, unconfirmed)
    except TimeoutError:
        if not deadline.expired():
            raise
    # Run out or not, a child the waits didn't reach, started as its parent
    # stopped or in no lookup, is sent its cancel.
    children_cancelled = await _cancel_unfinished_children(org_id, user_id, listed)
    if deadline.expired():
        logger.warning(
            f"Stopped waiting after {RUN_STOPS_DEADLINE_SECONDS:.0f}s on the runs "
            f"of user {user_id}, who was removed from org {org_id}. "
            + _cancels_sent(listed_cancelled, children_cancelled)
            + f"; {len(unconfirmed)} weren't seen to end: "
            + ", ".join(sorted(unconfirmed))
        )
        return
    logger.info(
        f"Finished stopping the {len(listed)} listed runs, and their children, of "
        f"user {user_id}, who was removed from org {org_id}"
    )


def _cancels_sent(listed: bool, children: bool) -> str:
    """The deadline warning's account of the cancels: only those known to have
    gone out. Deleted runs and the children's last pass get no stop to send
    theirs again, so a failed send isn't covered; it was logged as it failed."""
    if listed and children:
        return "Every listed run was sent its cancel, and so was each unfinished child"
    if listed:
        return "Every listed run was sent its cancel"
    if children:
        return "Each unfinished child was sent its cancel, but not every listed run"
    return "Not every listed run was sent its cancel"


async def _wait_for_runs(
    org_id: str,
    user_id: str,
    visible: list[str],
    listed: list[str],
    unconfirmed: set[str],
) -> None:
    """Wait, a few at a time, for the *visible* runs to end, then for each
    listed run's unfinished children: one in no lookup (started as its parent
    stopped, or given the member's own org once they left) or whose stop
    failed. *unconfirmed* holds each run not yet seen to end."""
    await gather_bounded(
        (_stop(org_id, user_id, run_id, unconfirmed) for run_id in visible),
        STOP_CONCURRENCY,
    )
    await gather_bounded(
        (
            _stop_unfinished_children(org_id, user_id, run_id, unconfirmed)
            for run_id in listed
        ),
        STOP_CONCURRENCY,
    )


async def _cancel_unfinished_children(
    org_id: str, user_id: str, runs: list[str]
) -> bool:
    """Send each unfinished child of *runs* its cancel, without waiting for it
    to end, within ``CHILD_CANCELS_TIMEOUT_SECONDS``; whether every lookup
    answered and every cancel was sent by then."""

    async def cancel_children_of(run_id: str) -> bool:
        children = await _unfinished_children(org_id, user_id, run_id)
        if children is None:
            return False
        return await send_graph_execution_cancels(children)

    try:
        async with asyncio.timeout(CHILD_CANCELS_TIMEOUT_SECONDS):
            sent = await gather_bounded(
                (cancel_children_of(run_id) for run_id in runs), STOP_CONCURRENCY
            )
    except TimeoutError:
        logger.warning(
            f"Couldn't send every unfinished child of the runs of user {user_id}, "
            f"who was removed from org {org_id}, its cancel within "
            f"{CHILD_CANCELS_TIMEOUT_SECONDS:.0f}s"
        )
        return False
    return all(sent)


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


async def _unfinished_children(
    org_id: str, user_id: str, run_id: str
) -> list[str] | None:
    """The unfinished children of *run_id*, or None when the lookup failed,
    which is logged."""
    try:
        return await execution_db.get_unfinished_child_graph_execution_ids(
            run_id, user_id=user_id
        )
    except Exception:
        logger.warning(
            f"Couldn't look up the child runs of run #{run_id} of user {user_id}, "
            f"who was removed from org {org_id}, to stop them",
            exc_info=True,
        )
        return None


async def _stop_unfinished_children(
    org_id: str, user_id: str, run_id: str, unconfirmed: set[str]
) -> None:
    children = await _unfinished_children(org_id, user_id, run_id) or []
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
