"""Starting an admitted message's turn, or queueing it behind the user's
running-turn cap."""

import logging
from uuid import uuid4

from fastapi import HTTPException

from backend.api.features.onboarding_dump.interview import (
    enforce_onboarding_interview_allowance,
)
from backend.copilot import stream_registry, turn_queue
from backend.copilot.active_turns import (
    ConcurrentTurnLimitError,
    ExpertAdmitLockTimeout,
    get_inflight_turn_limit,
    inflight_turn_limit_message,
)
from backend.copilot.at_reset import cancel_resume_at_reset_in_background
from backend.copilot.chats import admission
from backend.copilot.chats.attempt import SendAttempt
from backend.copilot.chats.models import SendOutcome
from backend.copilot.executor.utils import schedule_chat_turn
from backend.copilot.limit_tracking import track_turn_cap
from backend.copilot.onboarding_interview import analytics_surface
from backend.copilot.pending_message_helpers import (
    StreamRegistryUnavailable,
    client_message_in_progress_error,
    wait_for_next_turn,
)
from backend.copilot.pending_messages import (
    ClientMessageClaim,
    accept_client_message,
    claim_client_message,
    release_client_message,
)
from backend.copilot.response_model import StreamStatus
from backend.data.db_accessors import LiveResourceAccessRevoked

logger = logging.getLogger(__name__)


async def start_turn(attempt: SendAttempt) -> SendOutcome:
    """Schedule the message's turn, once the send has claimed its client
    message id.

    The client key is claimed before the turn can go in flight. From then on
    a retransmit takes the queue branch, where the PK cannot catch it: the
    row may not be written yet, and a queued copy never gets this id. A copy
    that finds the key reserved waits for this request's outcome, so it is
    never told a send was taken that is then refused.
    """
    claim = _Claim(attempt.chat_id, attempt.client_message_id)
    await claim.take()
    turn_id: str | None = None
    queued_behind_cap = False
    try:
        if claim.state != "accepted":
            turn_id = await _schedule(attempt)
    except turn_queue.SessionNotIdle as exc:
        await claim.release()
        if await _follows_the_next_turn(attempt):
            return SendOutcome(delivery="follow_up", chat=attempt.session)
        raise HTTPException(
            status_code=409,
            detail="Another reply started while this message was being sent. "
            "Please send this message again.",
        ) from exc
    except ExpertAdmitLockTimeout as exc:
        # Contention, not the running cap: refused rather than queued.
        await claim.release()
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ConcurrentTurnLimitError as exc:
        await _queue_behind_cap(attempt, claim, exc)
        queued_behind_cap = True
    except BaseException:
        await claim.release()
        raise
    if queued_behind_cap:
        if attempt.interview_plan is not None:
            await admission.record_interview_turn_started(
                attempt.caller.user_id, attempt.chat_id, attempt.interview_plan
            )
        return SendOutcome(delivery="queued", chat=attempt.session)
    await claim.accept()
    return await _announce(attempt, turn_id)


async def _schedule(attempt: SendAttempt) -> str | None:
    """Store the message and dispatch its turn: the turn's id, or None when
    the message is a duplicate of one already stored.

    Atomically appending the message before the turn can go in flight avoids
    a race where a session read sees the turn running but not its message.
    ``schedule_chat_turn`` returns None when it detects a duplicate (the
    trailing-same-role check, or a ``ChatMessage.id`` collision on a
    client-supplied id), and the caller then follows the turn in flight.
    """
    request, user_id = attempt.request, attempt.caller.user_id
    if attempt.interview_plan is not None:
        # Charged once the key is this request's, so a retransmit the
        # claim turned away costs nothing, and a refusal here releases
        # the key.
        await enforce_onboarding_interview_allowance(user_id)
    session = attempt.session
    return await schedule_chat_turn(
        session_id=attempt.chat_id,
        user_id=user_id,
        message=attempt.message,
        message_id=attempt.message_id,
        # The id already stops a retransmit; matching on text as well would
        # drop a resend after a turn stopped before it wrote a reply.
        dedupe_content=attempt.client_message_id is None,
        message_metadata=attempt.message_metadata,
        message_already_persisted=attempt.resume_kickoff,
        is_user_message=request.is_user_message,
        expert_id=session.expert_id,
        session_origin=session.metadata.origin,
        session_source_platform=session.metadata.source_platform,
        session_surface=analytics_surface(session),
        context=request.context,
        voice=request.voice,
        file_ids=attempt.file_ids,
        organization_id=attempt.organization_id,
        team_id=attempt.team_id,
        model=request.model,
        llm_auth_provider=session.metadata.llm_auth_provider,
        llm_credential_id=session.metadata.llm_credential_id,
        permissions=attempt.permissions,
        request_arrival_at=attempt.arrived_at,
        impersonated=attempt.caller.impersonated,
        slot_user_id=session.user_id,
    )


async def _follows_the_next_turn(attempt: SendAttempt) -> bool:
    """The turn a Stop held this message for gave way to another send's:
    follow that one."""
    try:
        return (
            attempt.stopped_turn_held
            and await wait_for_next_turn(attempt.chat_id)
            and await attempt.queue_follow_up()
        )
    except StreamRegistryUnavailable as degraded:
        raise admission.chat_service_degraded() from degraded


async def _queue_behind_cap(
    attempt: SendAttempt, claim: "_Claim", refusal: ConcurrentTurnLimitError
) -> None:
    """Queue the turn for a free running slot, or refuse it past the cap."""
    request, user_id = attempt.request, attempt.caller.user_id
    session = attempt.session
    if attempt.resume_kickoff:
        track_turn_cap(user_id, refusal, surface="chat", outcome="refused")
        raise HTTPException(status_code=429, detail=str(refusal)) from refusal
    if session.user_id != user_id:
        # The cap was its creator's, and the queue below only promotes a
        # turn into its own sender's chats, so this one is refused instead.
        track_turn_cap(user_id, refusal, surface="chat", outcome="refused")
        await claim.release()
        raise HTTPException(
            status_code=429,
            detail="The person who started this chat has too many chats "
            "running right now. Send this again in a moment.",
        ) from refusal
    # Soft running cap (default 5) hit. Fall through to the queue:
    # if total in-flight (running + queued) is still under the hard
    # cap (default 15), persist the user's message and flip the
    # session ``idle`` → ``queued`` so the slot-free hook can promote
    # it later. Past the hard cap the user is blocked at HTTP 429.
    inflight_cap = get_inflight_turn_limit()
    try:
        await turn_queue.try_enqueue_turn(
            user_id=user_id,
            inflight_cap=inflight_cap,
            session_id=attempt.chat_id,
            organization_id=session.organization_id,
            team_id=session.team_id,
            message=attempt.message,
            message_id=attempt.message_id,
            message_metadata=attempt.message_metadata,
            is_user_message=request.is_user_message,
            author_user_id=user_id if request.is_user_message else None,
            context=request.context,
            file_ids=attempt.file_ids,
            model=request.model,
            llm_auth_provider=session.metadata.llm_auth_provider,
            llm_credential_id=session.metadata.llm_credential_id,
            permissions=(
                attempt.permissions.model_dump(exclude_none=True)
                if attempt.permissions
                else None
            ),
            request_arrival_at=attempt.arrived_at,
            impersonated=attempt.caller.impersonated,
        )
    except turn_queue.InflightCapExceeded as cap_exc:
        track_turn_cap(user_id, cap_exc, surface="chat", outcome="refused")
        await claim.release()
        raise HTTPException(
            status_code=429,
            detail=inflight_turn_limit_message(inflight_cap),
        )
    except LiveResourceAccessRevoked as exc:
        await claim.release()
        raise HTTPException(status_code=404, detail="Session not found") from exc
    except BaseException:
        # Raised inside the caller's handler, so its own BaseException
        # clause never sees it.
        await claim.release()
        raise
    await claim.accept()
    track_turn_cap(user_id, refusal, surface="chat", outcome="queued")
    logger.info(
        f"[STREAM] Queued turn for session={attempt.chat_id} "
        f"(running cap reached; inflight cap={inflight_cap})"
    )


async def _announce(attempt: SendAttempt, turn_id: str | None) -> SendOutcome:
    """Tell the new turn's stream the message arrived; a duplicate follows
    the turn already running."""
    if turn_id is None:
        logger.info(
            f"[STREAM] Duplicate message detected for session {attempt.chat_id}, "
            "skipping enqueue"
        )
        return SendOutcome(delivery="duplicate", chat=attempt.session)
    # First chunk on the turn stream: gives the SSE subscriber an
    # immediate status to render while the turn waits for an executor
    # pickup — otherwise the user stares at a bare loader until setup
    # completes.
    try:
        await stream_registry.publish_chunk(
            turn_id,
            StreamStatus(message="Message received…"),
            session_id=attempt.chat_id,
        )
    except Exception:
        logger.warning("[STREAM] Failed to publish initial status chunk", exc_info=True)
    user_id = attempt.caller.user_id
    if attempt.request.is_user_message:
        # The user carried the chat on, so a pending "Resume at reset"
        # would repeat their turn.
        cancel_resume_at_reset_in_background(attempt.chat_id, user_id)
    if attempt.interview_plan is not None:
        await admission.record_interview_turn_started(
            user_id, attempt.chat_id, attempt.interview_plan
        )
    return SendOutcome(delivery="started", chat=attempt.session, turn_id=turn_id)


class _Claim:
    """The send's claim on its client message id, when it carries one."""

    def __init__(self, chat_id: str, client_message_id: str | None) -> None:
        self.chat_id = chat_id
        self.client_message_id = client_message_id
        self.owner = uuid4().hex
        self.state: ClientMessageClaim | None = None

    async def take(self) -> None:
        if self.client_message_id is not None:
            self.state = await claim_client_message(
                self.chat_id, self.client_message_id, self.owner
            )
        if self.state == "reserved":
            raise client_message_in_progress_error()

    async def release(self) -> None:
        if self.state == "claimed" and self.client_message_id is not None:
            await release_client_message(
                self.chat_id, self.client_message_id, self.owner
            )

    async def accept(self) -> None:
        if self.state == "claimed" and self.client_message_id is not None:
            await accept_client_message(
                self.chat_id, self.client_message_id, self.owner
            )
