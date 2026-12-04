"""Send a message into a chat as the customer's, from the server, the way the
chat API does: the same admission (paywall, allowance, connection), the user
message saved inside the turn slot, then the turn. While a turn already runs
in the chat the message waits for it as the customer's next message; at the
running cap it joins the turn queue. Used when a click on a task card says
"yes" to a step the Expert offered."""

import logging

from autogpt_libs.auth.models import RequestContext
from fastapi import HTTPException

from backend.api.features.chat.routes import (
    _validate_and_get_writable_session,
    enforce_platform_allowance,
)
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
) -> None:
    """Send *message* (saved under *message_id*) to the user's chat. Raises
    HTTPException as the chat API would: 404 for a chat that is not theirs,
    402/429 when they may not start a turn, 409 when it cannot be delivered."""
    session = await _validate_and_get_writable_session(session_id, user_id)
    await _admit(session, user_id)
    permissions = resolve_session_permissions(session)
    try:
        turn_id = await schedule_chat_turn(
            session_id=session_id,
            user_id=user_id,
            message=message,
            message_id=message_id,
            require_fresh_slot=True,
            dedupe_content=False,
            expert_id=session.expert_id,
            session_origin=session.metadata.origin,
            session_source_platform=session.metadata.source_platform,
            organization_id=session.organization_id or ctx.org_id,
            team_id=session.team_id if session.organization_id else ctx.team_id,
            llm_auth_provider=session.metadata.llm_auth_provider,
            llm_credential_id=session.metadata.llm_credential_id,
            permissions=permissions,
        )
    except turn_queue.SessionNotIdle:
        turn_id = None
    except ConcurrentTurnLimitError:
        await _enqueue(user_id, session, message, message_id)
        return
    if turn_id is not None:
        return
    queued = await queue_user_message(
        session_id=session_id,
        message=message,
        require_turn_in_flight=True,
        message_id=message_id,
    )
    if not queued.turn_in_flight:
        raise HTTPException(status_code=409, detail="turn_in_progress")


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


async def _enqueue(
    user_id: str, session: ChatSessionInfo, message: str, message_id: str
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
