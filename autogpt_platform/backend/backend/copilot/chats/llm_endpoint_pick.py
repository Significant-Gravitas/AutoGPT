"""The registered LLM endpoint a send picks for its chat."""

from typing import NamedTuple

from fastapi import HTTPException

from backend.copilot.chats.admission import chat_service_degraded
from backend.copilot.chats.models import OutgoingMessage
from backend.copilot.chats.team_expert import MODEL_IS_FIXED
from backend.copilot.llm_endpoints import (
    LlmEndpointChoiceError,
    resolve_llm_endpoint_choice,
)
from backend.copilot.model import ChatSessionInfo, update_session_llm_endpoint
from backend.copilot.onboarding_interview import (
    INTERVIEW_NO_CONNECTION_CHANGE,
    is_onboarding_interview,
)
from backend.util.exceptions import RedisError


class LlmEndpointPick(NamedTuple):
    """What to save on the chat; both None goes back to the default."""

    endpoint_id: str | None
    model: str | None


def check_llm_endpoint_pick(
    session: ChatSessionInfo,
    user_id: str,
    request: OutgoingMessage,
    *,
    turn_in_flight: bool,
) -> LlmEndpointPick | None:
    """The pick *request* asks the chat to save, or None when there is none.

    Not sent (the field is unset) keeps the chat's current choice; ``null``
    goes back to the deployment's default transport. A turn that is already
    queued or running reads the chat's endpoint when it starts, so a change
    is refused while one is in flight rather than redirecting that turn.

    Writes nothing, so a send refused later leaves the chat as it was.
    """
    if "llm_endpoint_id" not in request.model_fields_set:
        return None
    meta = session.metadata
    if session.user_id != user_id:
        # A participant of a shared chat may send, but the connection is the
        # owner's to choose: the write is owner-only. A pick that matches what
        # the chat already uses changes nothing, so it passes.
        if request.llm_endpoint_id == meta.llm_endpoint_id and (
            request.llm_endpoint_id is None
            or request.llm_endpoint_model in (None, meta.llm_endpoint_model)
        ):
            return None
        raise HTTPException(status_code=403, detail="llm_endpoint_owner_only")
    if request.llm_endpoint_id is None:
        if meta.llm_endpoint_id is None:
            # Nothing to change, but a reset whose cache write failed left the
            # old endpoint cached; a retry writes it again.
            return None if turn_in_flight else LlmEndpointPick(None, None)
        pick = LlmEndpointPick(None, None)
    else:
        pick = _resolve(session, request.llm_endpoint_id, request.llm_endpoint_model)
        # The database can already name this pair while Redis still holds the
        # previous one, so a repeated pick is written again.
        if pick == (meta.llm_endpoint_id, meta.llm_endpoint_model):
            return pick
    if turn_in_flight:
        raise HTTPException(
            status_code=409, detail="llm_endpoint_change_while_turn_in_flight"
        )
    return pick


def _resolve(
    session: ChatSessionInfo, endpoint_id: str, model: str | None
) -> LlmEndpointPick:
    # An onboarding interview and a team's expert run on their own route and
    # cannot be pointed elsewhere; resetting an existing pick stays available.
    if is_onboarding_interview(session):
        raise HTTPException(status_code=409, detail=INTERVIEW_NO_CONNECTION_CHANGE)
    if session.metadata.team_expert:
        raise HTTPException(status_code=409, detail=MODEL_IS_FIXED)
    provider = session.metadata.llm_auth_provider
    if provider != "platform":
        raise HTTPException(
            status_code=422, detail=f"llm_endpoint_unsupported_with_{provider}"
        )
    try:
        endpoint, chosen = resolve_llm_endpoint_choice(endpoint_id, model)
    except LlmEndpointChoiceError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return LlmEndpointPick(endpoint.id, chosen)


async def save_llm_endpoint_pick(
    session: ChatSessionInfo, user_id: str, pick: LlmEndpointPick | None
) -> None:
    """Persist a checked pick before the turn is scheduled."""
    if pick is None:
        return
    try:
        saved = await update_session_llm_endpoint(session.session_id, user_id, *pick)
    except RedisError as exc:
        raise chat_service_degraded() from exc
    if not saved:
        raise HTTPException(status_code=404, detail="Session not found")
    session.metadata.llm_endpoint_id, session.metadata.llm_endpoint_model = pick
