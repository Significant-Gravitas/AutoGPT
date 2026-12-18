"""Starts the runs collection rules claimed. Every ``RULE_DISPATCH_SECONDS`` the
scheduler asks the store for the changes waiting on a rule and starts one run
per match, as the rule's owner, recording whether it started."""

import logging
import time

from backend.data.collections.rule_model import RuleStart
from backend.data.execution import ExecutionTrigger
from backend.data.model import CredentialsMetaInput
from backend.executor import utils as execution_utils
from backend.util.clients import get_database_manager_async_client
from backend.util.exceptions import (
    ExpertRunPausedError,
    GraphNotFoundError,
    GraphNotInLibraryError,
    GraphValidationError,
    InsufficientBalanceError,
    UserBannedError,
    UserPaywalledError,
)

logger = logging.getLogger(__name__)

RULE_DISPATCH_SECONDS = 15
# The pass looks for runs whose start was lost this often, not every 15 seconds.
LOST_START_SWEEP_SECONDS = 300
EXPERT_PAUSED = "Its expert was paused or archived, so it didn't run"
_next_sweep = 0.0


async def start_rule_runs() -> int:
    """Start the runs claimed since the last pass; how many were claimed."""
    global _next_sweep
    db = get_database_manager_async_client()
    if time.monotonic() >= _next_sweep:
        _next_sweep = time.monotonic() + LOST_START_SWEEP_SECONDS
        await _restart_lost_starts()
    starts = await db.claim_rule_starts()
    for start in starts:
        # A start whose result could not be recorded has still run, or failed, once.
        try:
            await _start(start)
        except Exception as e:
            logger.warning(f"Rule {start.rule_id}'s start went unrecorded: {e!r}")
    return len(starts)


async def start_date_rule_runs() -> int:
    """Start the runs date rules claimed in their owners' mornings."""
    db = get_database_manager_async_client()
    # Date runs a crash lost in an earlier pass; only this job, hourly, sweeps them.
    await _restart_lost_starts(dated=True)
    starts = await db.claim_date_rule_starts()
    for start in starts:
        # Every claim is committed and its day checked, so a run whose record fails
        # must not leave the rest of the morning's runs unstarted.
        try:
            await _start(start)
        except Exception:
            logger.exception(f"Rule {start.rule_id}'s run couldn't be recorded")
    return len(starts)


async def _restart_lost_starts(dated: bool = False) -> None:
    """Start the claimed runs a crash never started. Each job runs one pass at a
    time, so none of its own claims is still starting in this process."""
    db = get_database_manager_async_client()
    try:
        lost = await db.restart_lost_rule_starts(dated=dated)
    except Exception:
        logger.exception("Couldn't look for rule runs whose start was lost")
        return
    for start in lost:
        try:
            await _start(start)
        except Exception as e:
            logger.warning(f"Rule {start.rule_id}'s start went unrecorded: {e!r}")


async def _start(start: RuleStart) -> None:
    db = get_database_manager_async_client()
    try:
        run = await execution_utils.add_graph_execution(
            graph_id=start.graph_id,
            user_id=start.user_id,
            graph_version=start.graph_version,
            inputs=start.inputs,
            graph_credentials_inputs={
                name: CredentialsMetaInput.model_validate(meta)
                for name, meta in start.credentials.items()
            },
            trigger=ExecutionTrigger.COLLECTION,
            trigger_ref=start.fire_id,
            expert_id=start.expert_id,
            organization_id=start.organization_id,
            team_id=start.team_id,
        )
    except ExpertRunPausedError as e:
        # Skipped as the expert's schedules are, and no failure of the rule's own.
        logger.info(f"Rule {start.rule_id} skipped a run, its expert paused: {e}")
        await db.rule_start_failed(start.fire_id, EXPERT_PAUSED, counted=False)
        return
    # One rule's failed start must not hold up the rest of the batch.
    except Exception as e:
        logger.warning(f"Rule {start.rule_id} could not start its run: {e!r}")
        await db.rule_start_failed(start.fire_id, _reason(e))
        return
    await db.rule_started(start.fire_id, run.id)


def _reason(error: Exception) -> str:
    """What the owner reads on a paused rule, in our own words: an error's text
    can quote the row, and an unknown one the backend's internals."""
    if isinstance(error, (GraphNotFoundError, GraphNotInLibraryError)):
        return "The workflow is no longer in your library"
    if isinstance(error, InsufficientBalanceError):
        return "Not enough credits to run it"
    if isinstance(error, (UserPaywalledError, UserBannedError)):
        return "Your account can't run workflows right now"
    if isinstance(error, GraphValidationError):
        return "The workflow refused the row"
    return "The run couldn't start"
