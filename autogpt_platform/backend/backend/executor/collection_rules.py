"""Starts the runs collection rules claimed. Every ``RULE_DISPATCH_SECONDS`` the
scheduler asks the store for the changes waiting on a rule and starts one run
per match, as the rule's owner, recording whether it started."""

import logging

from backend.data.collections.rule_model import RuleStart
from backend.data.execution import ExecutionTrigger
from backend.data.model import CredentialsMetaInput
from backend.executor import utils as execution_utils
from backend.util.clients import get_database_manager_async_client
from backend.util.exceptions import (
    GraphNotFoundError,
    GraphNotInLibraryError,
    GraphValidationError,
    InsufficientBalanceError,
    UserBannedError,
    UserPaywalledError,
)

logger = logging.getLogger(__name__)

RULE_DISPATCH_SECONDS = 15


async def start_rule_runs() -> int:
    """Start the runs claimed since the last pass; how many were claimed."""
    db = get_database_manager_async_client()
    starts = await db.claim_rule_starts()
    for start in starts:
        await _start(start)
    return len(starts)


async def start_date_rule_runs() -> int:
    """Start the runs date rules claimed in their owners' mornings."""
    db = get_database_manager_async_client()
    starts = await db.claim_date_rule_starts()
    for start in starts:
        await _start(start)
    return len(starts)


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
            organization_id=start.organization_id,
            team_id=start.team_id,
        )
    # One rule's failed start must not hold up the rest of the batch.
    except Exception as e:
        logger.warning(f"Rule {start.rule_id} could not start its run: {e!r}")
        await db.rule_start_failed(start.fire_id, _reason(e))
        return
    await db.rule_started(start.fire_id, run.id)


def _reason(error: Exception) -> str:
    """What the owner reads on a paused rule; an unknown error says nothing of
    the backend's internals."""
    if isinstance(error, (GraphNotFoundError, GraphNotInLibraryError)):
        return "The workflow is no longer in your library"
    if isinstance(error, InsufficientBalanceError):
        return "Not enough credits to run it"
    if isinstance(error, (UserPaywalledError, UserBannedError)):
        return "Your account can't run workflows right now"
    if isinstance(error, GraphValidationError):
        return f"The workflow refused the row: {error}"
    return "The run couldn't start"
