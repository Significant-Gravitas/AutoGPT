"""Starting a voice call for the onboarding interview, and the call after.

The REST API decides who may call; the relay (``backend.voice_relay``) runs
the call. A start answers with the relay's socket, a signed, single-use start
token naming the person and the call, which the relay trusts without a
platform session, and the call's LiveKit room, which carries its audio, with
the browser's token for it. In order, it checks:

- the voice flag: 404 when it is off for the person or cannot be read;
- that this deployment can carry a call: a relay to call, the key its start
  tokens are signed with, and a LiveKit project; 503 when it cannot;
- that the person's interview is not over: 409. A person has one interview,
  typed or spoken, found on their onboarding row: it is over once the typed
  interview is, or once a call's words became its take (naming that call);
- that the person has no call live already: 409 naming the live call. A
  call whose pod died, or that ended without freeing the person's lock,
  holds nobody back once it no longer runs (``locks.call_is_live``);
- that a relay sweeps the call rooms lately (``locks.rooms_swept``), so the
  room this start opens is closed in the end, even if its call never starts:
  503 with ``Retry-After``;
- the platform's daily voice budget and its live-call ceiling: 503 with
  ``Retry-After``;
- what the person's account has left of its voice budget, on every tier:
  429 with the code ``voice_budget_spent`` and no ``Retry-After`` once too
  little is left for a call, as no wait brings it back. Read, not written:
  each call's meter adds what the call and its transcript spend, and the
  relay caps the call at what is left once it is ready.

The checks' reads are independent and run side by side, each in a span of
its own under the start's span in its trace; their refusals are still made in
this order, and none of them costs the person anything. A start that passes
them is counted on the person's start budget (``VOICE_INTERVIEW_HOURLY_STARTS``
and ``VOICE_INTERVIEW_DAILY_STARTS``, every tier): one past it is a 429 with
``Retry-After``. Then it registers the call's room (``locks.register_room``),
a 503 when it cannot, and mints the browser's token for it
(``rooms.person_token``); the relay closes the room (``room_reaper``). The
start replaces the person's earlier one whose call never began, whose room
the next sweep closes (``locks.replace_start``). The start token carries the
call's ending, the profile card for every call
(``interview_endings.VOICE_ENDING``), to the relay, which reads no flags.
The relay records the call on the person's onboarding row once the call
starts, and its record in Redis for a day, with the ending on it for the
hand-off, and makes its
transcript of record once it ends. Then the person's own routes read the
call's state (:func:`call_status`, :func:`latest_call`, which name where a
live call is rejoined), which also starts the call's hand-off here once it is
owed one (``voice_handoff``), finish it, hand it off again or correct its
take (:func:`finish_call`), and end a call of theirs live elsewhere, or one whose
start they gave up on (:func:`end_call`). Another person's call is 404 on
every one of them.
"""

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable
from datetime import UTC, datetime
from typing import TypeVar

import sentry_sdk
from fastapi import BackgroundTasks, HTTPException
from prisma.enums import BrainDumpInputMode, BrainDumpStatus
from prometheus_client import Counter

from backend.api.features.onboarding_dump import quality
from backend.api.features.onboarding_dump.interview import (
    LaterCallUnsettled,
    StartOver,
    apply_start_over,
    call_that_took_the_interview,
    call_words,
    correct_the_take,
    interview_enabled,
    interview_recording_id,
    read_start_over,
    superseded_take,
    take_stands_on,
    take_words,
    with_corrections,
)
from backend.api.features.onboarding_dump.interview_endings import VOICE_ENDING
from backend.api.features.onboarding_dump.models import (
    MAX_TAKE_CORRECTIONS,
    ConfirmedProfile,
    FinalizeResponse,
    VoiceCallCaps,
    VoiceCallRoom,
    VoiceCallStartResponse,
    VoiceCallStatusResponse,
)
from backend.api.features.onboarding_dump.rate_limit import (
    enforce_voice_call_budget,
    enforce_voice_start_budget,
)
from backend.api.features.onboarding_dump.voice_handoff import (
    HANDOFF_CLAIM_TTL_S,
    HandOffClaim,
    LostClaim,
    hand_off_call,
    owed,
    settle_if_owed,
    settle_the_take_before,
)
from backend.copilot.onboarding_interview import (
    INTERVIEW_CLOSED,
    find_onboarding_interview_session,
    interview_is_over,
)
from backend.copilot.onboarding_interview_voice import call_language
from backend.data.onboarding import get_onboarding_voice_call_id
from backend.data.redis_client import AsyncRedisClient, get_redis_async
from backend.util.background import spawn_background_task
from backend.util.feature_flag import Flag, evaluate_feature_flag
from backend.util.settings import AppEnvironment, Settings
from backend.voice_relay import locks, rooms, tokens
from backend.voice_relay.config import CAPS, TOKEN_TTL_S
from backend.voice_relay.locks import CallRecord

logger = logging.getLogger(__name__)
settings = Settings()

T = TypeVar("T")

REDIS_TIMEOUT_S = 0.25
# How long to wait before trying again: while the platform is at its live-call
# ceiling or no relay sweeps the rooms, and while voice cannot be served at
# all.
BUSY_RETRY_AFTER_S = 30
UNAVAILABLE_RETRY_AFTER_S = 300

CALL_IN_PROGRESS = locks.CALL_IN_PROGRESS
# Why a finish is refused: the call's words are not ready for a hand-off (the
# call is live, or its transcript is still being made), or another finish of
# the same call is handing them off.
CALL_NOT_READY = "call_not_ready"
NO_SUCH_CALL = "No such voice call"
# Answers on the words, which another hand-off of the same words would only
# repeat: the person calls again or types instead.
_VERDICTS = frozenset({quality.NO_USABLE_SPEECH, quality.INSUFFICIENT_CONTENT})

ABANDONED_STARTS = Counter(
    "voice_interview_abandoned_starts_total",
    "Voice call starts ended by the browser before the call started: its "
    "join of the call's room failed or took too long, or the person chose "
    "to type instead while it joined",
)


async def start_voice_call(
    user_id: str,
    *,
    start_over: str | None = None,
    language: str | None = None,
) -> VoiceCallStartResponse:
    """Start a voice call for *user_id*'s onboarding interview. Every call
    ends on the profile card, which its start token carries
    (``interview_endings.VOICE_ENDING``).

    *start_over* names the closed interview the person asked to set aside
    (``interview.read_start_over``). While it is still the person's closed
    interview, that is no refusal: once every other check passes, the start
    is counted and its room registered, it is set aside
    (``interview.apply_start_over``) and the call starts a fresh one.

    *language* is the browser's language tag; the start token carries the
    language the call starts in (``onboarding_interview_voice.call_language``).

    Raises:
        HTTPException: 404, 409, 429 or 503, as the module describes.
    """
    with sentry_sdk.start_span(op="voice.call.start", name="Start a voice call"):
        return await _start_voice_call(user_id, start_over, language)


async def _start_voice_call(
    user_id: str,
    start_over: str | None = None,
    language: str | None = None,
) -> VoiceCallStartResponse:
    # Read side by side; refused in the module's order.
    enabled, (plan, refusals) = await asyncio.gather(
        _timed("flag", _voice_enabled(user_id)),
        _refusals(
            _timed("interview", _interview_read(user_id, start_over)),
            _timed("calls", _refusal(_refuse_on_calls(user_id))),
            _timed("budget", _refusal(enforce_voice_call_budget(user_id))),
        ),
    )
    if not enabled:
        raise HTTPException(status_code=404, detail="Feature not available")
    relay_url = relay_socket_url()
    project = rooms.livekit_project(settings)
    if relay_url is None or project is None or not tokens.is_configured():
        raise _unavailable(
            "Voice calls are not available right now.", UNAVAILABLE_RETRY_AFTER_S
        )
    for refusal in refusals:
        if refusal is not None:
            raise refusal
    # Counted only for a start that is going ahead: each opens a room.
    await _timed("starts", enforce_voice_start_budget(user_id))
    redis = await _bounded(get_redis_async())
    call_id = tokens.new_call_id()
    # The room is registered before its token is minted, so every room a
    # token can open is closed in the end, and this start replaces the
    # person's earlier one whose call never began.
    await asyncio.gather(
        _timed(
            "register",
            _bounded(locks.register_room(redis, call_id, user_id, time.time())),
        ),
        _timed("replace", _bounded(locks.replace_start(redis, user_id, call_id))),
    )
    # Last of all, so a start refused above sets nothing aside. A room
    # registered for a start-over refused here never gets a token, and is
    # closed at the sweep as any start that never began.
    if plan is not None:
        await _timed("start_over", apply_start_over(user_id, plan))
    return VoiceCallStartResponse(
        call_id=call_id,
        relay_url=relay_url,
        token=tokens.mint_start(
            user_id,
            call_id,
            ending=VOICE_ENDING.value,
            language=call_language(language),
        ),
        expires_in=TOKEN_TTL_S,
        room=VoiceCallRoom(
            url=project.url,
            token=rooms.person_token(user_id=user_id, call_id=call_id, project=project),
        ),
        caps=VoiceCallCaps.model_validate(CAPS.as_message()),
    )


def voice_configured() -> bool:
    """Whether this deployment can carry a voice call: a relay to call, the
    key its start tokens are signed with, and a LiveKit project."""
    return (
        relay_socket_url() is not None
        and tokens.is_configured()
        and rooms.livekit_project(settings) is not None
    )


async def voice_available(user_id: str) -> bool:
    """Whether the step may offer *user_id* a call: this deployment can carry
    one, with a Gemini key for its relay, and voice is on for them."""
    if not voice_configured() or not settings.secrets.gemini_api_key:
        return False
    return await _voice_enabled(user_id)


def relay_socket_url() -> str | None:
    """The relay's call socket as the browser reaches it, or None when this
    deployment has none. Plain ``ws://`` only for a local install."""
    base = settings.config.voice_relay_public_url.strip().rstrip("/")
    if base.startswith("wss://"):
        return f"{base}/call"
    if base.startswith("ws://") and settings.config.app_env == AppEnvironment.LOCAL:
        return f"{base}/call"
    return None


async def _voice_enabled(user_id: str) -> bool:
    """Whether a call may start for the person: the onboarding interview and
    its voice flag both on, and neither when a flag cannot be read."""
    if not await interview_enabled(user_id):
        return False
    try:
        enabled, _ = await evaluate_feature_flag(
            Flag.ONBOARDING_INTERVIEW_VOICE, user_id, default=False
        )
    except Exception:
        logger.warning("Voice interview flag could not be read", exc_info=True)
        return False
    return enabled


async def _refusals(
    interview: Awaitable[tuple[StartOver | None, HTTPException | None]],
    *checks: Awaitable[HTTPException | None],
) -> tuple[StartOver | None, list[HTTPException | None]]:
    """The interview's read, and every refusal in the start's order: the
    interview's first."""
    (plan, refused), others = await asyncio.gather(interview, asyncio.gather(*checks))
    return plan, [refused, *others]


async def _interview_read(
    user_id: str, start_over: str | None
) -> tuple[StartOver | None, HTTPException | None]:
    """What a start-over sets aside, or None, with the interview's refusal:
    an interview that is over refuses the call, unless *start_over* names
    it, when only what :func:`read_start_over` refuses does."""
    try:
        if start_over is not None:
            plan = await read_start_over(user_id, start_over)
            if plan is not None:
                return plan, None
        await _refuse_if_interview_over(user_id)
    except HTTPException as refusal:
        return None, refusal
    return None, None


async def _refuse_if_interview_over(user_id: str) -> None:
    try:
        interview = await find_onboarding_interview_session(user_id)
        typed_over = interview is not None and interview_is_over(interview)
        taken_by = None if typed_over else await call_that_took_the_interview(user_id)
    except Exception as exc:
        logger.warning(
            f"Voice call: the interview could not be read: {type(exc).__name__}"
        )
        raise _unavailable(
            "Voice calls are temporarily unavailable. Please retry shortly.",
            BUSY_RETRY_AFTER_S,
        ) from exc
    if typed_over:
        raise HTTPException(status_code=409, detail={"code": INTERVIEW_CLOSED})
    if taken_by:
        raise HTTPException(
            status_code=409, detail={"code": INTERVIEW_CLOSED, "call_id": taken_by}
        )


async def _timed(step: str, operation: Awaitable[T]) -> T:
    """*operation*, under a span of the start's trace named for *step*, so
    the trace of a slow start names the slow read."""
    with sentry_sdk.start_span(
        op=f"voice.call.start.{step}", name=f"Start a voice call: {step}"
    ):
        return await operation


async def _refusal(check: Awaitable[None]) -> HTTPException | None:
    """*check*'s refusal, or None once it passes: read beside the start's
    other checks, and raised in the start's order."""
    try:
        await check
    except HTTPException as refusal:
        return refusal
    return None


async def _refuse_on_calls(user_id: str) -> None:
    """Refuse a start the calls under way stand in the way of, in this
    order: the person's own live call (409), no relay sweeping the rooms
    (503), and the platform's daily budget or live-call ceiling (503). Its
    reads run side by side."""
    redis = await _bounded(get_redis_async())
    now = datetime.now(UTC)
    live_call, swept, spent, live = await asyncio.gather(
        _bounded(locks.live_call_holding(redis, user_id, now.timestamp())),
        _bounded(locks.rooms_swept(redis)),
        _bounded(locks.daily_spend_usd(redis, now)),
        _bounded(locks.live_call_count(redis, now.timestamp())),
    )
    if live_call:
        raise HTTPException(
            status_code=409, detail={"code": CALL_IN_PROGRESS, "call_id": live_call}
        )
    if not swept:
        logger.warning("No relay sweeps the voice call rooms, so no call starts")
        raise _unavailable(
            "Voice calls are temporarily unavailable. Please retry shortly.",
            BUSY_RETRY_AFTER_S,
        )
    if spent >= settings.config.voice_interview_daily_budget_usd:
        raise _unavailable(
            "Voice calls are paused until tomorrow. You can type instead.",
            locks.seconds_until_tomorrow(now),
        )
    if live >= settings.config.voice_interview_max_concurrent:
        raise _unavailable(
            "All voice lines are busy. Please try again shortly.", BUSY_RETRY_AFTER_S
        )


async def _bounded(operation: Awaitable[T]) -> T:
    """*operation*, or a 503 when Redis cannot answer in time: an allowance or
    a limit nobody could read never admits a call."""
    try:
        return await asyncio.wait_for(operation, timeout=REDIS_TIMEOUT_S)
    except Exception as exc:
        logger.warning(f"Voice call state unavailable: {type(exc).__name__}")
        raise _unavailable(
            "Voice calls are temporarily unavailable. Please retry shortly.",
            BUSY_RETRY_AFTER_S,
        ) from exc


def _unavailable(message: str, retry_after: int) -> HTTPException:
    return HTTPException(
        status_code=503, detail=message, headers={"Retry-After": str(retry_after)}
    )


# --- the call after it starts ----------------------------------------------


async def call_status(user_id: str, call_id: str) -> VoiceCallStatusResponse:
    """*call_id* as it stands, when it is *user_id*'s. A call whose
    transcript is made and whose hand-off is owed has the hand-off started
    in the background, and reads ``handing_off`` until it answers. A call
    that settled without words, the relay's answers included, starts the
    hand-off of the take before it the same way
    (:func:`settle_the_take_before`).

    Raises:
        HTTPException: 404 for a call that is not theirs or has expired, 503
            while its record cannot be read.
    """
    redis = await _bounded(get_redis_async())
    record = await _their_call(redis, user_id, call_id)
    settle_if_owed(record)
    if call_words(record) == "no_words":
        spawn_background_task(
            settle_the_take_before(redis, record),
            name=f"voice-settle-before-{call_id[:12]}",
        )
    return _status_of(record)


async def latest_call(user_id: str) -> VoiceCallStatusResponse:
    """*user_id*'s latest call as it stands, for a step that reloads.

    A call that settled without words of record is no take, so the read
    looks back past it along ``prev`` to the latest call that has words or
    is still to settle, and answers that one; with nothing behind it, the
    no-words call itself. A call that never went live (its room or its model
    session did not open) was never the person's, so the read passes over it
    and never answers it.

    Raises:
        HTTPException: 404 when they have none, or only calls that never went
            live, or its record has expired; 503 while it cannot be read.
    """
    try:
        call_id = await get_onboarding_voice_call_id(user_id)
    except Exception as exc:
        logger.warning(f"Voice call: the latest call unreadable: {type(exc).__name__}")
        raise _unavailable(
            "Voice calls are temporarily unavailable. Please retry shortly.",
            BUSY_RETRY_AFTER_S,
        ) from exc
    if call_id is None:
        raise HTTPException(status_code=404, detail=NO_SUCH_CALL)
    redis = await _bounded(get_redis_async())
    record = await _their_call(redis, user_id, call_id)
    answered = await _call_to_answer(redis, user_id, record)
    if answered is None:
        raise HTTPException(status_code=404, detail=NO_SUCH_CALL)
    settle_if_owed(answered)
    return _status_of(answered)


async def _call_to_answer(
    redis: AsyncRedisClient, user_id: str, record: CallRecord
) -> CallRecord | None:
    """The call a reload answers, read from *record* back along ``prev``:
    the latest call that went live and has words or is still to settle, else
    the last no-words call the read reached, else None."""
    seen = {record.call_id}
    reached = None if record.never_went_live else record
    while (
        (record.never_went_live or call_words(record) == "no_words")
        and record.prev not in (None, *seen)
        and len(seen) < locks.CALL_CHAIN_HOPS
    ):
        earlier = await _bounded(locks.read_call(redis, record.prev or ""))
        if earlier is None or earlier.uid != user_id:
            break
        seen.add(earlier.call_id)
        record = earlier
        if not record.never_went_live:
            reached = record
    return reached


async def finish_call(
    user_id: str,
    call_id: str,
    background_tasks: BackgroundTasks,
    *,
    corrections: str | None = None,
    profile: ConfirmedProfile | None = None,
) -> FinalizeResponse:
    """The person's finish of their call (:func:`_finish_call`), keeping the
    *profile* rows they confirmed on the call's record once its take stands
    on their *corrections* (:func:`_keep_call_profile`).

    Raises:
        HTTPException: whatever :func:`_finish_call` raises, with nothing
            kept.
    """
    answer = await _finish_call(
        user_id, call_id, background_tasks, corrections=corrections
    )
    if (
        profile is not None
        and not profile.is_empty()
        and answer.status != BrainDumpStatus.failed
    ):
        await _keep_call_profile(user_id, call_id, corrections, profile)
    return answer


async def _keep_call_profile(
    user_id: str, call_id: str, corrections: str | None, profile: ConfirmedProfile
) -> None:
    """Keep *profile* on the person's call *call_id* when the call took
    their interview and its take stands on the call's words with
    *corrections*, so the rows shown back are the ones the plan is built
    from. A failure to keep them is logged, never raised."""
    try:
        redis = await _bounded(get_redis_async())
        record = await _bounded(locks.read_call(redis, call_id))
        if record is None or record.uid != user_id or not record.took_interview:
            return
        words = take_words(record.transcript_of_record or "", corrections)
        if await take_stands_on(user_id, interview_recording_id(call_id), words):
            await _bounded(locks.keep_confirmed_profile(redis, call_id, profile))
    except Exception as exc:
        logger.warning(
            f"Voice call {call_id}: confirmed profile not kept: {type(exc).__name__}"
        )


async def _finish_call(
    user_id: str,
    call_id: str,
    background_tasks: BackgroundTasks,
    *,
    corrections: str | None = None,
) -> FinalizeResponse:
    """The person's finish of their call: their retry of its hand-off, their
    taking of the interview with a call cut off or hung up, or the profile
    card's edits.

    A call that took the interview or that another take beat, one whose words
    the pipeline ruled on, or one whose transcript could not be made is
    answered as it stands, so a second click costs nothing; so is a call the
    person's typing superseded, answered ``superseded`` without the pipeline.
    A call still owed its hand-off, one whose hand-off the pipeline never
    ruled on, or one cut off or hung up with its words accepted hands its
    transcript of record off now, with *corrections* after it as the person's
    own words, and its accepted take becomes the interview's. A call whose
    take already took the interview has it corrected with *corrections*
    instead, up to :data:`MAX_TAKE_CORRECTIONS` times
    (:func:`_correct_the_call`). The record is read again once
    this finish holds the call, so a finish that ran meanwhile is answered,
    never repeated. The pipeline's jobs run after the response.

    Raises:
        HTTPException: 404 for a call that is not theirs; 409
            ``call_not_ready`` while its words are not ready or another finish
            of it is running, and ``take_not_ready`` while the take a
            correction corrects is still in the pipeline; 429 and 503 as the
            pipeline refuses a hand-off or the budget a correction, or 503
            while the call cannot be read.
    """
    redis = await _bounded(get_redis_async())
    record = await _their_call(redis, user_id, call_id)
    answered = _answer_as_it_stands(record)
    if answered is not None and not _correctable(record, corrections):
        return answered
    if answered is None:
        _refuse_unless_ready(record)
    holder = f"finish:{uuid.uuid4().hex}"
    try:
        claimed = await _bounded(
            locks.claim_postcall(redis, call_id, holder, ttl_s=HANDOFF_CLAIM_TTL_S)
        )
    except HTTPException:
        # The claim may have been written before the wait for its reply gave
        # up; left, it would hold every finish back until it lapsed.
        await _quietly(locks.release_postcall(redis, call_id, holder))
        raise
    if not claimed:
        raise HTTPException(status_code=409, detail={"code": CALL_NOT_READY})
    claim = HandOffClaim(redis, call_id, holder)
    try:
        # Another finish, or the call's job, may have answered since the read
        # above, and the words are judged once.
        record = await _their_call(redis, user_id, call_id)
        if _correctable(record, corrections):
            async with claim.renewed():
                return await _correct_the_call(
                    redis, record, corrections, background_tasks, claim=claim
                )
        answered = _answer_as_it_stands(record)
        if answered is not None:
            return answered
        _refuse_unless_ready(record)
        async with claim.renewed():
            closure = await hand_off_call(
                redis,
                record,
                background_tasks,
                claim=claim,
                by_person=True,
                corrections=corrections,
            )
            # A take another hand-off made without the edits is corrected
            # with them now.
            record = await _their_call(redis, user_id, call_id)
            if _correctable(record, corrections):
                return await _correct_the_call(
                    redis, record, corrections, background_tasks, claim=claim
                )
    except (LostClaim, LaterCallUnsettled):
        # Another hand-off took the call over, or a later call of the
        # person's could still become a take: the words are not ready.
        raise HTTPException(status_code=409, detail={"code": CALL_NOT_READY}) from None
    finally:
        await _quietly(locks.release_postcall(redis, call_id, holder))
    return closure.hand_off


def _correctable(record: CallRecord, corrections: str | None) -> bool:
    """Whether a finish with *corrections* corrects *record*'s take: the
    call's accepted take took the interview, the edits are not already its
    words, and the call has corrections left."""
    transcript = record.transcript_of_record
    return (
        bool((corrections or "").strip())
        and record.took_interview
        and record.accepted
        and record.corrections < MAX_TAKE_CORRECTIONS
        and transcript is not None
        and with_corrections(transcript, corrections) != transcript
    )


async def _correct_the_call(
    redis: AsyncRedisClient,
    record: CallRecord,
    corrections: str | None,
    background_tasks: BackgroundTasks,
    *,
    claim: HandOffClaim,
) -> FinalizeResponse:
    """Correct the take *record*'s call handed off with the profile card's
    *corrections*, under the finish's *claim* (``interview.correct_the_take``):
    the call's record counts it, up to :data:`MAX_TAKE_CORRECTIONS`. A
    correction there is nothing to make for is answered with the call's take
    as it stands, and so is one of a call the person has started over from:
    its record still says it took the interview, and their onboarding row,
    which a start-over clears, no longer names it."""

    async def mark_corrected() -> bool:
        await claim.check()
        return await locks.claim_correction(redis, record.call_id)

    corrected = None
    if await _holds_the_interview(record):
        corrected = await correct_the_take(
            record.uid,
            interview_recording_id(record.call_id),
            record.transcript_of_record or "",
            corrections,
            background_tasks,
            input_mode=BrainDumpInputMode.voice,
            mark_corrected=mark_corrected,
        )
    if corrected is not None:
        return corrected
    if record.hand_off is None:
        raise RuntimeError(f"Voice call {record.call_id} has no take to answer")
    return record.hand_off


async def _holds_the_interview(record: CallRecord) -> bool:
    """Whether *record*'s call is still the one the person's onboarding row
    names as having taken their interview.

    Raises:
        HTTPException: 503 while the row cannot be read.
    """
    try:
        return await call_that_took_the_interview(record.uid) == record.call_id
    except Exception as exc:
        logger.warning(
            f"Voice call: the interview could not be read: {type(exc).__name__}"
        )
        raise _unavailable(
            "Voice calls are temporarily unavailable. Please retry shortly.",
            BUSY_RETRY_AFTER_S,
        ) from exc


async def end_call(user_id: str, call_id: str) -> None:
    """Ask the pod running *user_id*'s call *call_id* to end it, as
    ``superseded``: the person can no longer reach it from the device it is
    on. A call that has ended already is left as it is. A call that no longer
    runs (its pod died) frees the person's lock here, so they can call again
    or type at once. A start the browser ended before its call began (its
    room join failed, or the person chose to type meanwhile) has its room
    closed by the next sweep, and is counted.

    Raises:
        HTTPException: 404 for a call that is not theirs, 503 while it cannot
            be read.
    """
    redis = await _bounded(get_redis_async())
    record = await _bounded(locks.read_call(redis, call_id))
    theirs = record is not None and record.uid == user_id
    if not theirs:
        # A call whose record was lost is still theirs while it holds their
        # live-call lock.
        theirs = await _bounded(locks.live_call_of(redis, user_id)) == call_id
    abandoned = False
    if not theirs and record is None:
        # A call that never started is theirs while its room is registered
        # to them.
        abandoned = await _bounded(locks.room_owner(redis, call_id)) == user_id
        theirs = abandoned
    if not theirs:
        raise HTTPException(status_code=404, detail=NO_SUCH_CALL)
    first_ask = await _bounded(locks.request_end(redis, call_id))
    if abandoned:
        if first_ask:
            ABANDONED_STARTS.inc()
        return
    if not await _bounded(locks.call_is_live(redis, call_id, time.time())):
        await _bounded(locks.release_user_lock(redis, user_id, call_id))


def _answer_as_it_stands(record: CallRecord) -> FinalizeResponse | None:
    """The answer a finish of *record* only repeats, or None when the finish
    has words to hand off."""
    if record.interview == locks.INTERVIEW_SUPERSEDED:
        return superseded_take(BrainDumpInputMode.voice)
    stored = record.hand_off
    if stored is None:
        return None
    if record.transcript_of_record is None or stored.error_code in _VERDICTS:
        return stored
    if record.status == locks.HANDED_OFF and (
        # The accepted take of a call cut off or hung up waits for the
        # person's finish.
        record.took_interview
        or not record.accepted
    ):
        return stored
    return None


def _refuse_unless_ready(record: CallRecord) -> None:
    if record.status not in (locks.TRANSCRIBED, locks.FAILED, locks.HANDED_OFF) or (
        record.transcript_of_record is None
    ):
        raise HTTPException(status_code=409, detail={"code": CALL_NOT_READY})


async def _their_call(
    redis: AsyncRedisClient, user_id: str, call_id: str
) -> CallRecord:
    record = await _bounded(locks.read_call(redis, call_id))
    if record is None or record.uid != user_id:
        raise HTTPException(status_code=404, detail=NO_SUCH_CALL)
    return record


def _status_of(record: CallRecord) -> VoiceCallStatusResponse:
    # Written with the call's first record, so a record without one is one
    # whose fields could not be read: nothing is known to be running.
    status = "handing_off" if owed(record) else record.status or locks.ENDED
    running = status in (locks.CONNECTING, locks.LIVE)
    return VoiceCallStatusResponse(
        call_id=record.call_id,
        status=status,
        interview=record.interview,
        end_reason=record.end_reason,
        ending=record.ending,
        first_task=record.first_task,
        details=record.details,
        relay_url=relay_socket_url() if running else None,
        livekit_url=livekit_url() if running else None,
        hand_off=record.hand_off,
        confirmed_profile=record.confirmed_profile,
        corrections_left=corrections_left(record),
    )


def corrections_left(record: CallRecord) -> int:
    """How many more times the person may correct *record*'s take from its
    profile: none unless the call's accepted take took the interview."""
    if not (record.took_interview and record.accepted):
        return 0
    return max(0, MAX_TAKE_CORRECTIONS - record.corrections)


def livekit_url() -> str | None:
    """The LiveKit project's URL a call joins, or None where there is none."""
    project = rooms.livekit_project(settings)
    return project.url if project is not None else None


async def _quietly(operation: Awaitable[object]) -> None:
    try:
        await asyncio.wait_for(operation, timeout=REDIS_TIMEOUT_S)
    except Exception as exc:
        logger.warning(f"Voice call state not written: {type(exc).__name__}")
