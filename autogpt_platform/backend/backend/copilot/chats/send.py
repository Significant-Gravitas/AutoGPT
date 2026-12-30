"""Sending a message to a chat: whether it is admitted, and where it goes."""

import asyncio
import logging
import time

from fastapi import HTTPException

from backend.api.features.chat.admission import admit_chat_turn
from backend.api.features.onboarding_dump.interview import (
    admit_onboarding_interview_turn,
)
from backend.copilot.briefing import scheduling as briefing_scheduling
from backend.copilot.chats import admission
from backend.copilot.chats.attempt import SendAttempt
from backend.copilot.chats.dispatch import start_turn
from backend.copilot.chats.llm_endpoint_pick import (
    LlmEndpointPick,
    check_llm_endpoint_pick,
    save_llm_endpoint_pick,
)
from backend.copilot.chats.models import ChatCaller, OutgoingMessage, SendOutcome
from backend.copilot.chats.sessions import get_writable_chat
from backend.copilot.expert_kickoff import (
    expert_kickoff_message_id,
    expert_kickoff_metadata,
    scoped_client_message_id,
)
from backend.copilot.gate.card_approval import record_card_decisions
from backend.copilot.model import ChatSessionInfo
from backend.copilot.onboarding_interview import (
    InterviewTurnPlan,
    is_onboarding_interview,
)
from backend.copilot.pending_message_helpers import (
    StreamRegistryUnavailable,
    is_turn_in_flight,
    resolve_attachments_for_http,
    wait_for_stopped_turn,
)
from backend.copilot.pending_message_receipts import (
    PendingMessageReceiptUnavailable,
    pending_message_was_received,
)
from backend.copilot.service import EmptyUserMessage, normalise_user_message
from backend.copilot.session_permissions import resolve_session_permissions
from backend.copilot.trial_reads import sharing_trial_reads
from backend.data.workspace import build_files_block
from backend.data.workspace_folder import resolve_attachable_workspace_folders
from backend.integrations.codex.access import enforce_codex_access_http
from backend.util.background import spawn_background_task

logger = logging.getLogger(__name__)


# The paywall and the rate-limit checks below each read a trial user's
# subscription trial; inside one send they share one read.
@sharing_trial_reads
async def send_message(
    caller: ChatCaller,
    chat_id: str,
    request: OutgoingMessage,
    *,
    arrived_at: float | None = None,
) -> SendOutcome:
    """Admit *request* to the chat *chat_id*, the caller's or a multiplayer
    chat they are in, in the workspace they act from; then start its turn,
    add it to the running turn as a follow-up, or queue its turn behind the
    running-turn cap of the chat's creator.

    *arrived_at* is the wall-clock time the message reached the platform,
    taken by the caller before anything else; it defaults to now.

    A refused message raises what the web chat answers with: an
    ``HTTPException``, or a ``NotFoundError`` or ``UserPaywalledError``,
    which the app turns into a 404 and a 402.
    """
    if arrived_at is None:
        arrived_at = time.time()
    started = time.perf_counter()
    attempt = await _admit(caller, chat_id, request, arrived_at)
    endpoint_pick = None
    if attempt.outcome is None:
        await _ignore_answered_resend(attempt)
        # Refused before anything is queued; saved only once the send is taken.
        endpoint_pick = await _check_endpoint_pick(attempt)
        await _follow_running_turn(attempt)
    if attempt.outcome is not None:
        await save_llm_endpoint_pick(attempt.session, caller.user_id, endpoint_pick)
        return attempt.outcome

    # Permission resolution is only needed below for the actual turn — keep
    # it after the queue-fall-through so a queued mid-turn request returns
    # without paying the work.
    attempt.permissions = resolve_session_permissions(attempt.session)
    validated_ms = (time.perf_counter() - started) * 1000
    logger.info(
        f"[TIMING] session validated in {validated_ms:.1f}ms",
        extra={"json_fields": {**_log_meta(attempt), "duration_ms": validated_ms}},
    )

    # Subscription-backed Codex turns do not spend platform model dollars, so
    # neither the platform paywall nor its USD usage windows apply. Admission,
    # pending-message frequency, and concurrent-turn caps remain enforced by
    # the shared scheduling path below.
    if caller.user_id and attempt.platform_billed and attempt.interview_plan is None:
        await admission.enforce_platform_allowance(
            caller.user_id, attempt.session.organization_id
        )

    await _attach_files(attempt)
    await save_llm_endpoint_pick(attempt.session, caller.user_id, endpoint_pick)
    return await start_turn(attempt)


async def _admit(
    caller: ChatCaller, chat_id: str, request: OutgoingMessage, arrived_at: float
) -> SendAttempt:
    """Check the chat and the message, beside two reads started up front:
    the paywall's, and whether a turn is running.

    The chat check refuses a chat outside the caller's organization, so the
    organization the paywall's reads warm is the chat's whenever the turn
    goes ahead."""
    paywall_reads = asyncio.create_task(
        admission.read_paywall_state(caller.user_id, caller.organization_id),
        name=f"chat-paywall-reads-{chat_id[:12]}",
    )
    in_flight_read = (
        asyncio.create_task(
            is_turn_in_flight(chat_id), name=f"chat-in-flight-{chat_id[:12]}"
        )
        if request.is_user_message and request.message
        else None
    )
    early_reads = (
        (paywall_reads, in_flight_read)
        if in_flight_read is not None
        else (paywall_reads,)
    )
    try:
        attempt = await _checked(caller, chat_id, request, arrived_at)
        await _read_running_turn(attempt, in_flight_read)
        return attempt
    finally:
        for read in early_reads:
            if not read.done():
                read.cancel()
        if in_flight_read is None:
            await asyncio.gather(paywall_reads, return_exceptions=True)
        else:
            await asyncio.gather(paywall_reads, in_flight_read, return_exceptions=True)


async def _checked(
    caller: ChatCaller, chat_id: str, request: OutgoingMessage, arrived_at: float
) -> SendAttempt:
    """The checks every message passes, in order; the running turn's state
    is read only after them."""
    user_id = caller.user_id
    session = await get_writable_chat(chat_id, user_id, caller, participants=True)
    message = _normalised(request)
    interview_plan: InterviewTurnPlan | None = None
    if is_onboarding_interview(session):
        interview_plan, request = await _admit_interview_turn(session, user_id, request)
    await admission.apply_autopilot_mode(session, user_id, request.autopilot_mode)

    await admission.enforce_model_entitlement(request.model, session, user_id)
    _register_morning_briefing(user_id)
    await _check_plan(session, user_id, interview_plan)

    if request.is_user_message:
        # The only writer of card approvals: a model can add chat rows, not requests.
        await record_card_decisions(user_id, chat_id, message)
    attempt = SendAttempt(
        caller,
        chat_id,
        request,
        session,
        arrived_at=arrived_at,
        message=message,
        interview_plan=interview_plan,
    )
    await _identify(attempt)
    return attempt


def _normalised(request: OutgoingMessage) -> str:
    if not request.is_user_message:
        return request.message
    # The same input normalisation as the engines' own, applied before the
    # message is stored or queued: the stored row is replayed as history on
    # later turns, past the engines' entry sanitising. It runs before anything
    # is written, so a refused message changes nothing.
    try:
        return normalise_user_message(request.message)
    except EmptyUserMessage as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


async def _admit_interview_turn(
    session: ChatSessionInfo, user_id: str, request: OutgoingMessage
) -> tuple[InterviewTurnPlan, OutgoingMessage]:
    # An onboarding interview admits its own turns, in place of the paywall
    # and allowance checks, and charges its own budget when the turn is
    # dispatched.
    plan = await admit_onboarding_interview_turn(
        session,
        user_id,
        is_user_message=request.is_user_message,
        expert_kickoff=request.expert_kickoff,
        has_attachments=bool(request.file_ids or request.folder_ids),
    )
    # The interview runs on its own fast route and in its own typed style,
    # before anyone has a plan: the request's model tier, voice mode and
    # approval mode are not the interview's to change, and its turns carry
    # no page context.
    narrowed = request.model_copy(
        update={"model": None, "voice": False, "autopilot_mode": None, "context": None}
    )
    return plan, narrowed


def _register_morning_briefing(user_id: str) -> None:
    # Fire-and-forget; per-user Redis dedup inside the helper provides
    # cross-process / cross-restart idempotency. Same pattern as
    # graphiti/ingest.py's ensure_scope_scheduled registration.
    #
    # Spawned through the shared helper: the loop only holds a weak
    # reference, so an unretained task can be GC'd mid-flight — leaving the
    # Redis marker unwritten and making every subsequent turn redo the whole
    # registration.
    spawn_background_task(
        briefing_scheduling.ensure_morning_briefing_scheduled(user_id),
        name=f"morning-briefing-register-{user_id[:12]}",
    )


async def _check_plan(
    session: ChatSessionInfo, user_id: str, interview_plan: InterviewTurnPlan | None
) -> None:
    """The plan of the organization the chat runs in, which a chat that
    needs none of its own still needs not to have ended; then a ChatGPT
    plan for a Codex chat."""
    await admit_chat_turn(
        user_id,
        session.organization_id,
        route=session.metadata.llm_auth_provider,
        action="send messages",
        interview=interview_plan is not None,
    )
    if session.metadata.llm_auth_provider == "codex":
        await enforce_codex_access_http(user_id)


async def _identify(attempt: SendAttempt) -> None:
    """The message's id, and the organization and team its turn runs in."""
    request, session = attempt.request, attempt.session
    user_id, chat_id = attempt.caller.user_id, attempt.chat_id
    if request.message_id:
        attempt.message_id = scoped_client_message_id(
            user_id, chat_id, request.message_id
        )
    if request.expert_kickoff:
        if not request.is_user_message or not attempt.message.strip():
            raise HTTPException(
                status_code=422,
                detail="expert_kickoff requires a non-empty user message",
            )
        if session.expert_id is None:
            raise HTTPException(
                status_code=422,
                detail="expert_kickoff requires an expert-scoped session",
            )
        attempt.message_id = expert_kickoff_message_id(
            user_id, chat_id, session.expert_id
        )
        attempt.message_metadata = expert_kickoff_metadata(session.expert_id)
        attempt.kickoff_has_reply = await admission.message_reply_status(
            attempt.message_id, chat_id
        )
    # The kickoff owns a server-derived id and its own replay handling.
    attempt.client_message_id = None if request.expert_kickoff else attempt.message_id
    # Session-anchored tenancy: the ChatSession row is the authoritative
    # org/team for every turn in it — a user whose active header org
    # differs still charges/attributes turns to the session's org.
    attempt.organization_id = session.organization_id
    attempt.team_id = session.team_id


async def _read_running_turn(
    attempt: SendAttempt, in_flight_read: asyncio.Task[bool] | None
) -> None:
    """Whether this send was already queued as a follow-up, and whether a
    turn is running."""
    try:
        if attempt.request.is_user_message and await pending_message_was_received(
            attempt.chat_id, attempt.message_id
        ):
            attempt.outcome = SendOutcome(delivery="follow_up", chat=attempt.session)
            return
        attempt.turn_in_flight = in_flight_read is not None and await in_flight_read
    except (StreamRegistryUnavailable, PendingMessageReceiptUnavailable) as exc:
        # Same fail-closed mapping as the RateLimitUnavailable branch of the
        # allowance check: the pre-flight chain runs is_turn_in_flight BEFORE
        # check_rate_limit, so a Redis brown-out at this step would otherwise
        # surface as a raw 500 instead of the polished 503 + Retry-After.
        raise admission.chat_service_degraded() from exc


async def _ignore_answered_resend(attempt: SendAttempt) -> None:
    """A resend of a message that already has its reply joins no running turn."""
    if (
        attempt.turn_in_flight
        and attempt.message_id is not None
        and not attempt.request.expert_kickoff
        and await admission.message_reply_status(attempt.message_id, attempt.chat_id)
        is not None
    ):
        attempt.turn_in_flight = False


async def _check_endpoint_pick(attempt: SendAttempt) -> LlmEndpointPick | None:
    request = attempt.request
    turn_in_flight = attempt.turn_in_flight
    # The early read covers a user message with text only; a change of
    # endpoint must not redirect a running turn whatever carries it.
    if "llm_endpoint_id" in request.model_fields_set and not (
        request.is_user_message and request.message
    ):
        try:
            turn_in_flight = await is_turn_in_flight(attempt.chat_id)
        except StreamRegistryUnavailable as exc:
            raise admission.chat_service_degraded() from exc
    return check_llm_endpoint_pick(
        attempt.session,
        attempt.caller.user_id,
        request,
        turn_in_flight=turn_in_flight,
    )


async def _follow_running_turn(attempt: SendAttempt) -> None:
    """Add the message to the running turn as a follow-up, or wait out a
    turn the user just stopped so the message starts the next one."""
    try:
        if attempt.turn_in_flight:
            await _join_running_turn(attempt)
        else:
            # A Stop's cancel can end the turn before its executor lets go of it.
            attempt.stopped_turn_held = await wait_for_stopped_turn(attempt.chat_id)
    except StreamRegistryUnavailable as exc:
        raise admission.chat_service_degraded() from exc
    if attempt.outcome is None and attempt.request.expert_kickoff:
        _settle_kickoff(attempt)


async def _join_running_turn(attempt: SendAttempt) -> None:
    if attempt.request.expert_kickoff:
        if attempt.kickoff_has_reply is not None:
            attempt.outcome = SendOutcome(delivery="kickoff_sent", chat=attempt.session)
            return
        raise HTTPException(
            status_code=409,
            detail="expert kickoff requires an idle session",
        )
    if attempt.session.is_multiplayer:
        await admission.refuse_someone_elses_turn(
            attempt.session, attempt.caller.user_id
        )
    # A turn the user stopped takes no follow-ups: this message is the next
    # turn, or a follow-up again if the Stop's hold lapses with the turn alive.
    for _ in range(2):
        if await attempt.queue_follow_up():
            attempt.outcome = SendOutcome(delivery="follow_up", chat=attempt.session)
            return
        if not await wait_for_stopped_turn(attempt.chat_id):
            break
        attempt.stopped_turn_held = True


def _settle_kickoff(attempt: SendAttempt) -> None:
    """A kickoff already stored is answered, or is dispatched again from its
    stored row."""
    if attempt.kickoff_has_reply is None:
        return
    if attempt.kickoff_has_reply:
        attempt.outcome = SendOutcome(delivery="kickoff_sent", chat=attempt.session)
    else:
        attempt.resume_kickoff = True


async def _attach_files(attempt: SendAttempt) -> None:
    """Name the attached files and folders in the message.

    Only validated, workspace-scoped file IDs go on to the turn. Expert chats
    may only attach files from the expert's own conversations; anything else
    is a 400 rather than a silent drop.
    """
    request, user_id = attempt.request, attempt.caller.user_id
    if not (request.file_ids or request.folder_ids):
        return
    files = await resolve_attachments_for_http(
        user_id,
        request.file_ids or [],
        session_id=attempt.chat_id,
        expert_id=attempt.session.expert_id,
        organization_id=attempt.organization_id,
        team_id=attempt.team_id,
    )
    folders = await resolve_attachable_workspace_folders(
        user_id,
        request.folder_ids or [],
        expert_id=attempt.session.expert_id,
        organization_id=attempt.organization_id,
        team_id=attempt.team_id,
    )
    attempt.file_ids = [wf.id for wf in files] or None
    attempt.message += build_files_block(files, folders)


def _log_meta(attempt: SendAttempt) -> dict[str, str]:
    return {
        "component": "ChatStream",
        "session_id": attempt.chat_id,
        "user_id": attempt.caller.user_id,
    }
