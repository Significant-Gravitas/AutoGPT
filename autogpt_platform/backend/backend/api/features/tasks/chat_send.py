"""Send a message into a chat as the customer's, from the server, the way the
chat API does: the same input cleanup and admission (paywall, allowance,
connection), the user message saved inside the turn slot, then the turn.
While a turn already runs in the chat the message waits for it as the
customer's next message; at the running cap it joins the turn queue. Used
when a click on a task card says "yes" to a step the Expert offered, when a
task moves to another Expert, and when a question is answered on Home (its
row marked as answered there).

The text is written by the model, not typed by the person, so it gets the
chat API's cleanup: server-only blocks are removed before it is saved,
because the saved row is replayed as history on later turns."""

import logging
from typing import Any

from autogpt_libs.auth.models import RequestContext
from fastapi import HTTPException

from backend.api.features.chat.routes import (
    _validate_and_get_writable_session,
    enforce_platform_allowance,
)
from backend.copilot import db as chat_db
from backend.copilot import turn_queue
from backend.copilot.active_turns import (
    ConcurrentTurnLimitError,
    get_inflight_turn_limit,
    inflight_turn_limit_message,
)
from backend.copilot.executor.utils import schedule_chat_turn
from backend.copilot.model import ChatSessionInfo
from backend.copilot.pending_message_helpers import queue_user_message
from backend.copilot.rate_limit import enforce_payment_paywall
from backend.copilot.service import EmptyUserMessage, normalise_user_message
from backend.copilot.session_permissions import resolve_session_permissions
from backend.integrations.codex.access import enforce_codex_access_http

logger = logging.getLogger(__name__)


async def send_to_chat(
    *,
    user_id: str,
    session_id: str,
    message: str,
    message_id: str,
    ctx: RequestContext,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Send *message* (saved under *message_id*, with *metadata* on its row)
    to the user's chat. Raises HTTPException as the chat API would: 404 for
    a chat that is not theirs, 422 when nothing is left of the message once
    cleaned, 402/429 when they may not start a turn, 409 when it cannot be
    delivered. Sending the same *message_id* again after a failed start
    starts the saved message's turn."""
    try:
        message = normalise_user_message(message)
    except EmptyUserMessage as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    session = await _validate_and_get_writable_session(session_id, user_id)
    await _admit(session, user_id)
    try:
        turn_id = await _start_turn(
            session, user_id, message, message_id, ctx, metadata=metadata
        )
    except turn_queue.SessionNotIdle:
        turn_id = None
    except ConcurrentTurnLimitError:
        await _enqueue(user_id, session, message, message_id, metadata)
        return
    if turn_id is None:
        await _deliver_without_a_new_turn(
            session, user_id, message, message_id, ctx, metadata
        )


async def _admit(session: ChatSessionInfo, user_id: str) -> None:
    route = session.metadata.llm_auth_provider
    if route == "platform":
        await enforce_payment_paywall(user_id)
        await enforce_platform_allowance(user_id)
    elif route == "codex":
        await enforce_codex_access_http(user_id)
    elif route == "microsoft_365_copilot":
        # Microsoft 365 Copilot answers plain messages with none of the
        # Expert's tools: it could not do the step.
        raise HTTPException(status_code=409, detail="unsupported_connection")


async def _start_turn(
    session: ChatSessionInfo,
    user_id: str,
    message: str,
    message_id: str,
    ctx: RequestContext,
    *,
    already_saved: bool = False,
    metadata: dict[str, Any] | None = None,
) -> str | None:
    """Save the message and start its turn; None when the chat is busy or the
    message was saved before."""
    return await schedule_chat_turn(
        session_id=session.session_id,
        user_id=user_id,
        message=message,
        message_id=message_id,
        message_metadata=metadata,
        message_already_persisted=already_saved,
        require_fresh_slot=True,
        dedupe_content=False,
        expert_id=session.expert_id,
        session_origin=session.metadata.origin,
        session_source_platform=session.metadata.source_platform,
        organization_id=session.organization_id or ctx.org_id,
        team_id=session.team_id if session.organization_id else ctx.team_id,
        llm_auth_provider=session.metadata.llm_auth_provider,
        llm_credential_id=session.metadata.llm_credential_id,
        permissions=resolve_session_permissions(session),
    )


async def _deliver_without_a_new_turn(
    session: ChatSessionInfo,
    user_id: str,
    message: str,
    message_id: str,
    ctx: RequestContext,
    metadata: dict[str, Any] | None,
) -> None:
    """No turn started. A message saved by an earlier try that could not
    start its turn gets that turn now (one already answered is done); any
    other waits for the turn running in the chat as its next message."""
    replied = await chat_db.chat_message_has_assistant_reply(
        message_id, session.session_id
    )
    if replied is True:
        return
    if replied is False:
        await _start_saved(session, user_id, message, message_id, ctx)
        return
    queued = await queue_user_message(
        session_id=session.session_id,
        message=message,
        require_turn_in_flight=True,
        metadata=metadata,
        message_id=message_id,
    )
    if not queued.turn_in_flight:
        raise HTTPException(status_code=409, detail="turn_in_progress")


async def _start_saved(
    session: ChatSessionInfo,
    user_id: str,
    message: str,
    message_id: str,
    ctx: RequestContext,
) -> None:
    try:
        turn_id = await _start_turn(
            session, user_id, message, message_id, ctx, already_saved=True
        )
    except ConcurrentTurnLimitError as exc:
        cap = get_inflight_turn_limit()
        raise HTTPException(
            status_code=429, detail=inflight_turn_limit_message(cap)
        ) from exc
    if turn_id is None:
        raise HTTPException(status_code=409, detail="turn_in_progress")


async def _enqueue(
    user_id: str,
    session: ChatSessionInfo,
    message: str,
    message_id: str,
    metadata: dict[str, Any] | None,
) -> None:
    """At the running cap, the message waits in the turn queue."""
    cap = get_inflight_turn_limit()
    permissions = resolve_session_permissions(session)
    try:
        await turn_queue.try_enqueue_turn(
            user_id=user_id,
            inflight_cap=cap,
            session_id=session.session_id,
            message=message,
            message_id=message_id,
            message_metadata=metadata,
            llm_auth_provider=session.metadata.llm_auth_provider,
            llm_credential_id=session.metadata.llm_credential_id,
            permissions=(
                permissions.model_dump(exclude_none=True) if permissions else None
            ),
        )
    except turn_queue.InflightCapExceeded as exc:
        raise HTTPException(
            status_code=429, detail=inflight_turn_limit_message(cap)
        ) from exc
