"""A retry key for an MCP call that starts a paid run.

A timed-out call says nothing about whether its run started, so without a key
the only safe retry is no retry. REST's run routes take an `Idempotency-Key`
header (`idempotency.py`); an MCP call has no headers of its own, so
`run_agent` takes `idempotency_key` as an argument the server adds to its
schema (`mcp_calls.SERVER_ARGUMENTS`) and handles here, before the tool runs.

The key means what the header does, in the same store: the first call holds
it, a repeat gets back the run the first call started, a repeat while that
call is still running is refused, and the key sent with other arguments is
refused. Refusals come back as the tool's own error JSON.
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Awaitable, Callable, Protocol

import anyio
from fastapi import HTTPException
from pydantic import BaseModel, ValidationError
from starlette import status

from backend.api.features.library import db as library_db
from backend.copilot.tools.models import (
    ErrorResponse,
    ExecutionStartedResponse,
    ResponseType,
    ToolResponseBase,
    answering_external_caller,
)
from backend.data import execution as execution_db
from backend.executor.run_started import reporting_started_runs

from .idempotency import MAX_KEY_LENGTH, RunClaim, claim_key, request_fingerprint
from .mcp_calls import RETRY_KEY, starts_a_paid_run

logger = logging.getLogger(__name__)


class ToolReply(BaseModel):
    """What a tool call answers: the tool's JSON, and whether it failed."""

    text: str
    is_error: bool = False


class Tenant(Protocol):
    """Whose run a key claims: the credential's user, organization and team."""

    client_id: str
    organization_id: str
    team_id: str | None


def retry_key(value: Any) -> str | None:
    """The key a call sent, or None for none; a blank value is no key.

    Raises ValueError for one that isn't a string of at most MAX_KEY_LENGTH.
    """
    if value is None:
        return None
    if not isinstance(value, str) or len(value) > MAX_KEY_LENGTH:
        raise ValueError(
            f"{RETRY_KEY} must be a string of at most {MAX_KEY_LENGTH} characters"
        )
    return value.strip() or None


async def run_with_retry_key(
    tool_name: str,
    args: dict[str, Any],
    sent_key: Any,
    tenant: Tenant,
    run: Callable[[], Awaitable[ToolReply]],
) -> ToolReply:
    """Run the call under the key it sent, or answer it from the run the key
    started. Called after the caller's permissions are checked, so a malformed
    key never hides a permission refusal.

    Only a call that starts a paid run takes the key: a schedule is safe to
    repeat already, since the duplicate check returns the existing schedule.
    Arguments the tool's model refuses still claim the key; the tool refuses
    them and queues nothing, which frees it.
    """
    try:
        key = retry_key(sent_key)
    except ValueError as e:
        return _error(str(e), "idempotency_key_invalid")
    if not starts_a_paid_run(tool_name, args):
        return await run()
    claim = RunClaim(
        key=key,
        user_id=tenant.client_id,
        organization_id=tenant.organization_id,
        team_id=tenant.team_id,
        fingerprint=request_fingerprint(tool=tool_name, arguments=args),
    )
    async with _settling(claim) as settling:
        if key is None:
            return await _run_recorded(claim, run, settling)
        return await _keyed_run(claim, key, tenant, run, settling)


@asynccontextmanager
async def _settling(claim: RunClaim) -> AsyncIterator[anyio.CancelScope]:
    """A paid run's call, shielded from its client's disconnect until the run
    is recorded, then its key freed if it recorded none.

    SDK 2 cancels the call of a client that disconnects, where SDK 1 let it
    finish. Cut off halfway, a call could leave a run half started, or its key
    held with no run, refusing the retry as in flight until the key expires,
    or freed with the run already queued, so the retry starts it again. A call
    that fails or is cancelled once its run is recorded keeps the key.
    """
    with anyio.CancelScope(shield=True) as scope:
        try:
            yield scope
        finally:
            await claim.release()  # a no-op once a run was recorded


async def _keyed_run(
    claim: RunClaim,
    key: str,
    tenant: Tenant,
    run: Callable[[], Awaitable[ToolReply]],
    settling: anyio.CancelScope,
) -> ToolReply:
    """The call under the key it sent: refused, answered from the run the key
    already names, or run with its run recorded against the key."""
    try:
        await claim_key(claim)
    except HTTPException as e:
        return _refusal(_REFUSALS.get(e.status_code, _UNAVAILABLE), key)
    if claim.existing_run_id is None:
        return await _run_recorded(claim, run, settling)
    try:
        return await _replay(claim.existing_run_id, tenant)
    except Exception:
        # As for the tool itself: the caller gets no internal error text.
        logger.exception("Could not read back the run a retry key started")
        return _refusal(_UNAVAILABLE, key)


async def _run_recorded(
    claim: RunClaim,
    run: Callable[[], Awaitable[ToolReply]],
    settling: anyio.CancelScope,
) -> ToolReply:
    """The call, with its run recorded against the key the moment it is queued.

    A reply naming a run the hook didn't report is recorded too, so a run
    started outside the hook still keeps its key. Once the run is recorded it
    needs nothing more from the call, so `settling` stops shielding it, and a
    client that has gone can end the rest, such as a wait for the run's result.
    """

    async def record(run_id: str) -> None:
        if claim.run_id is not None:
            return  # the key stays on the first run the call queued
        claim.run_id = run_id  # the run's key from here, however the call ends
        # Shielded: a write cut off by a cancelled call would leave the key on
        # no run, refusing every retry as in flight until it expires.
        await asyncio.shield(claim.record(run_id))
        settling.shield = False

    with reporting_started_runs(record):
        reply = await run()
    if claim.run_id is None and (run_id := _started_run(reply)):
        await record(run_id)
    return reply


def _started_run(reply: ToolReply) -> str | None:
    """The run a successful reply says the call started, if it names one."""
    if reply.is_error:
        return None
    try:
        started = ExecutionStartedResponse.model_validate_json(reply.text)
    except ValidationError:
        return None
    if started.type != ResponseType.EXECUTION_STARTED:
        return None
    return started.execution_id or None


_REFUSALS = {
    status.HTTP_409_CONFLICT: (
        "idempotency_key_in_flight",
        "A call with {key} is still running. Retry once it finishes. If this "
        "persists, the first call may have started a run it couldn't record: "
        "ask the user to check the workflow's runs in AutoGPT before you use a "
        "new key, so the run isn't started twice.",
    ),
    status.HTTP_422_UNPROCESSABLE_CONTENT: (
        "idempotency_key_reused",
        "{key} was already used for a call with other arguments. Use a new "
        "value for a new call.",
    ),
}
_UNAVAILABLE = (
    "idempotency_unavailable",
    "Can't check {key} right now, so nothing was started. Retry shortly.",
)


def _refusal(refusal: tuple[str, str], key: str) -> ToolReply:
    code, message = refusal
    return _error(message.format(key=f"{RETRY_KEY} '{key}'"), code)


async def _replay(run_id: str, tenant: Tenant) -> ToolReply:
    """The answer the first call gave, with the run's status as it is now."""
    run = await execution_db.get_graph_execution(
        user_id=tenant.client_id,
        execution_id=run_id,
        organization_id=tenant.organization_id,
    )
    if run is None:
        return _error(
            f"The run this {RETRY_KEY} started, {run_id}, no longer exists.",
            "execution_not_found",
        )
    # The entry the first call ran, found the way `run_agent` finds it: a live
    # one first, then an archived one, and never one in another organization.
    agent = await library_db.get_library_agent_by_graph_id(
        tenant.client_id, run.graph_id
    ) or await library_db.get_library_agent_by_graph_id(
        tenant.client_id, run.graph_id, include_archived=True
    )
    if agent and agent.organization_id not in (None, tenant.organization_id):
        agent = None
    started = ExecutionStartedResponse(
        message=(
            f"A call with this {RETRY_KEY} already started run {run_id}, so it "
            "wasn't started again. Read its results with view_agent_output."
        ),
        execution_id=run_id,
        graph_id=run.graph_id,
        graph_name=agent.name if agent else run.graph_id,
        library_agent_id=agent.id if agent else None,
        library_agent_link=f"/library/agents/{agent.id}" if agent else None,
        status=run.status.value,
        session_id=None,
    )
    return ToolReply(text=_as_text(started))


def _error(message: str, code: str) -> ToolReply:
    reply = ErrorResponse(message=message, error=code, session_id=None)
    return ToolReply(text=_as_text(reply), is_error=True)


def _as_text(reply: ToolResponseBase) -> str:
    """A reply as an MCP caller gets a tool's: its JSON, without a session."""
    with answering_external_caller(True):
        return reply.model_dump_json(exclude_none=True)
