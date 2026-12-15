"""Persistence for the onboarding brain dump.

One row per user (``userId`` is unique): re-recording replaces the take in
place, and ``recordingId`` identifies the current one so ``finalize`` can
be retried safely.
"""

import re
from datetime import datetime
from typing import Any, TypedDict, Unpack

from prisma import Json
from prisma.enums import BrainDumpInputMode, BrainDumpStatus
from prisma.models import OnboardingBrainDump
from prisma.types import OnboardingBrainDumpCreateInput

from backend.api.features.onboarding_dump.models import INTERVIEW_RECORDING_PREFIX
from backend.util.json import SafeJson


async def get_dump(user_id: str) -> OnboardingBrainDump | None:
    return await OnboardingBrainDump.prisma().find_unique(where={"userId": user_id})


async def owns_dump(
    user_id: str, recording_id: str, transcript: str | None = None
) -> bool:
    """Whether ``recording_id`` is still the take the row belongs to, and,
    given *transcript*, still holds the words a job was started with.

    Row writes carry their own ``recordingId`` guard, but the business
    understanding is shared user context with no take on it. A background
    job for a superseded take has to be told to stop before it writes
    there, and this is what tells it. A take given up for a newer one
    (``superseded``) is not, though it is still on the row. Nor is a take
    corrected since the job started (``reopen_for_correction``): its words
    changed, and the job of the corrected words writes instead.
    """
    dump = await get_dump(user_id)
    return (
        dump is not None
        and dump.recordingId == recording_id
        and (transcript is None or dump.transcript == transcript)
        and not (
            dump.status == BrainDumpStatus.failed and dump.errorCode == SUPERSEDED_TAKE
        )
    )


# The failure code of a take a newer take replaced.
SUPERSEDED_TAKE = "superseded"

# A take still being processed. A new typed or skipped take cannot displace
# one: unlike part 0 of a voice upload, they carry no earlier server-side
# event that can establish which tab's request is newer. A skipped take is
# the exception: its only work is the plan from its role and detected tools,
# which any later take supersedes.
_PROCESSING_STATUSES = frozenset(
    {
        BrainDumpStatus.recording_uploaded,
        BrainDumpStatus.transcribing,
        BrainDumpStatus.transcribed,
        BrainDumpStatus.extracting,
    }
)

# Re-claiming the same take in any of these would knock it back to the start
# of the pipeline. ``failed`` is deliberately absent: retrying it must reset it.
_IN_FLIGHT_STATUSES = _PROCESSING_STATUSES | {BrainDumpStatus.completed}


# The columns a take's pipeline writes after the claim.
class _TakeUpdate(TypedDict, total=False):
    status: BrainDumpStatus
    audioPath: str | None
    mimeType: str | None
    sizeBytes: int | None
    durationSecs: float | None
    transcript: str | None
    transcriptLang: str | None
    greeting: str | None
    errorCode: str | None
    errorReason: str | None
    suggestedPrompts: Json
    recommendedProviders: Json
    recommendedExperts: Json


class _TakeOwnedReset(TypedDict):
    audioPath: None
    mimeType: None
    sizeBytes: None
    durationSecs: None
    transcript: None
    transcriptLang: None
    greeting: None
    suggestedPrompts: Json
    recommendedProviders: Json
    recommendedExperts: Json
    greetingSeen: bool


# Everything a single take owns. One row per user means a new take
# inherits whatever the last one left here, so unless these are cleared
# ``/recording``, ``/intro``, ``/recommended-providers`` and
# ``/recommended-experts`` keep serving the *previous* take's audio,
# transcript, greeting, picks and team whenever the new one fails, is
# skipped or is abandoned half-recorded.
#
# ``greetingSeen`` belongs with them. It is only ever written True and
# short-circuits the intro endpoint, so a new take that inherited it would
# run the whole pipeline for a greeting that could never render. Clearing
# it is only safe *because* the transcript goes too: a take that never
# produces a greeting leaves nothing to reflect back, so the intro falls
# through to Path B rather than waiting on a greeting that isn't coming.
_TAKE_OWNED_RESET: _TakeOwnedReset = {
    "audioPath": None,
    "mimeType": None,
    "sizeBytes": None,
    "durationSecs": None,
    "transcript": None,
    "transcriptLang": None,
    "greeting": None,
    "suggestedPrompts": Json([]),
    "recommendedProviders": Json(None),
    "recommendedExperts": Json(None),
    "greetingSeen": False,
}


# A voice call's interview take is named for the call: the interview prefix
# and the call's id, 32 hex digits. A typed interview's is named for its chat
# session, whose id is a dashed UUID, so the two never match, and a client
# names no take with the prefix (``models.RecordingId``).
_CALL_TAKE = re.compile(re.escape(INTERVIEW_RECORDING_PREFIX) + r"[0-9a-f]{32}")


def is_call_take(recording_id: str) -> bool:
    """Whether *recording_id* names a voice call's interview take."""
    return _CALL_TAKE.fullmatch(recording_id) is not None


def call_take_displaces(recording_id: str, held: str, *, call_take: bool) -> bool:
    """Whether *recording_id*, a voice call's interview take (*call_take*,
    as the hand-off that makes it says), displaces the row's take *held*,
    another call's, in whatever status it is.

    A typed or skipped take never displaces a take still being processed:
    two typed submits carry no order between them. Two calls' takes do. The
    row named the later call when it started, so the later call's take
    claims the row as a new voice upload does, and the earlier take's jobs
    write nothing once it is off the row.
    """
    return (
        call_take
        and recording_id != held
        and _CALL_TAKE.fullmatch(recording_id) is not None
        and _CALL_TAKE.fullmatch(held) is not None
    )


async def start_dump(
    user_id: str,
    recording_id: str,
    input_mode: BrainDumpInputMode,
    *,
    call_take: bool = False,
) -> OnboardingBrainDump:
    """Claim the row for ``recording_id``, resetting any prior take's state.

    A take already moving through the pipeline is returned untouched when
    recovery replays part 0 or finalize is retried, and a take that is no
    uploaded recording (typed, skipped, or a voice call's words, *call_take*,
    which are ``voice`` too) with a different id cannot displace one still
    being processed, unless it is a call's take and the take on the row
    another call's (:func:`call_take_displaces`), or the take on the row is a
    skipped one. Any other new id is a deliberate new take, a re-take after a
    finished one included, and claims the row, taking every take-owned column
    with it.
    """
    existing = await get_dump(user_id)
    if existing and (
        (
            existing.recordingId == recording_id
            and existing.status in _IN_FLIGHT_STATUSES
        )
        or (
            (input_mode != BrainDumpInputMode.voice or call_take)
            and existing.status in _PROCESSING_STATUSES
            and existing.inputMode != BrainDumpInputMode.skipped
            and not call_take_displaces(
                recording_id, existing.recordingId, call_take=call_take
            )
        )
    ):
        return existing

    is_new_take = existing is None or existing.recordingId != recording_id
    claim: _TakeClaim = {
        "recordingId": recording_id,
        "status": BrainDumpStatus.recording_uploaded,
        "inputMode": input_mode,
        "errorCode": None,
        "errorReason": None,
    }
    return await OnboardingBrainDump.prisma().upsert(
        where={"userId": user_id},
        data={
            "create": {"userId": user_id, **_TAKE_OWNED_RESET, **claim},
            "update": ({**claim, **_TAKE_OWNED_RESET} if is_new_take else {**claim}),
        },
    )


class _TakeClaim(TypedDict):
    recordingId: str
    status: BrainDumpStatus
    inputMode: BrainDumpInputMode
    errorCode: None
    errorReason: None


async def update_dump(
    user_id: str,
    recording_id: str,
    **fields: Unpack[_TakeUpdate],
) -> bool:
    """Advance one take's row, and only that take's.

    ``recordingId`` is part of the ``WHERE`` on purpose. There is one row
    per user, so a second tab starting a new take moves the row on while
    the old take's transcription is still running — minutes, for a long
    dump. Scoped on ``userId`` alone, that old take's transcript, greeting
    and failure code all land on the *new* take's row, and the new
    recording is never transcribed at all.

    Returns ``False`` when nothing matched: no row (a status update for a
    take that was never started is a no-op, not an error, so a
    late-arriving retry can't resurrect a deleted user's dump) or a take
    that has since been superseded.
    """
    updated = await OnboardingBrainDump.prisma().update_many(
        where={"userId": user_id, "recordingId": recording_id},
        data={**fields},
    )
    return updated == 1


async def update_take_words(
    user_id: str,
    recording_id: str,
    transcript: str,
    /,
    **fields: Unpack[_TakeUpdate],
) -> bool:
    """:func:`update_dump`, only while the take still holds *transcript*: a
    job of a take corrected since it started writes nothing."""
    updated = await OnboardingBrainDump.prisma().update_many(
        where={
            "userId": user_id,
            "recordingId": recording_id,
            "transcript": transcript,
        },
        data={**fields},
    )
    return updated == 1


# What a correction of a finished take clears with its words: the plan the
# first words built, which the corrected words build again.
_PLAN_RESET: dict[str, Any] = {
    "greeting": None,
    "suggestedPrompts": Json([]),
    "recommendedProviders": Json(None),
    "recommendedExperts": Json(None),
    "greetingSeen": False,
    "errorCode": None,
    "errorReason": None,
}


async def reopen_for_correction(
    user_id: str, recording_id: str, transcript: str
) -> bool:
    """Move a ``completed`` take back to ``transcribed`` with *transcript* in
    place of its words and its plan cleared, once: the status is part of the
    ``WHERE``, so of two corrections one wins. True for the one that did."""
    return await claim_transition(
        user_id,
        recording_id,
        expected=BrainDumpStatus.completed,
        new=BrainDumpStatus.transcribed,
        transcript=transcript,
        **_PLAN_RESET,
    )


async def store_greeting(
    user_id: str, recording_id: str, greeting: str, prompts: list[dict[str, Any]]
) -> bool:
    """Write the greeting, and the tasks under it while the take has none.

    A list already stored stands: the plan step settled on the role plan
    while the greeting was being written (``plan_service.settle_plan``), or
    an earlier attempt at this take wrote one, and its ids may be out.
    Returns ``False`` when the take has been superseded.
    """
    with_tasks = await OnboardingBrainDump.prisma().update_many(
        where={
            "userId": user_id,
            "recordingId": recording_id,
            "suggestedPrompts": {"equals": Json([])},
        },
        data={
            "greeting": greeting,
            "errorCode": None,
            "suggestedPrompts": SafeJson(prompts),
        },
    )
    if with_tasks == 1:
        return True
    return await update_dump(user_id, recording_id, greeting=greeting, errorCode=None)


async def replace_team(
    user_id: str, recording_id: str, read_at: datetime, team: dict[str, Any]
) -> bool:
    """Write the team job's team, unless the row changed since ``read_at`` or
    now belongs to another take.

    A conditional write rather than a filter on the column: a reset take
    holds a JSON null there, an older row a SQL null, and no one filter
    matches both. Returns ``False`` when it did not land, so the caller
    re-reads.
    """
    updated = await OnboardingBrainDump.prisma().update_many(
        where={"userId": user_id, "recordingId": recording_id, "updatedAt": read_at},
        data={"recommendedExperts": SafeJson(team)},
    )
    return updated == 1


async def claim_transition(
    user_id: str,
    recording_id: str,
    *,
    expected: BrainDumpStatus,
    new: BrainDumpStatus,
    **fields: Unpack[_TakeUpdate],
) -> bool:
    """Move a take from ``expected`` to ``new``, once.

    Returns ``True`` only for the caller that won. The read-then-write
    idempotency guards in the service can both be passed by two finalize
    requests that arrive together; this cannot, because the status is
    part of the ``WHERE`` clause, so the database decides the winner.
    """
    updated = await OnboardingBrainDump.prisma().update_many(
        where={
            "userId": user_id,
            "recordingId": recording_id,
            "status": expected,
        },
        data={"status": new, **fields},
    )
    return updated == 1


async def mark_failed(
    user_id: str, recording_id: str, error_code: str, reason: str | None = None
) -> None:
    """Record a terminal failure without ever dropping the stored audio.

    ``reason`` says what decided a quality-gate rejection; any other failure
    clears the one an earlier attempt left.
    """
    await update_dump(
        user_id,
        recording_id,
        status=BrainDumpStatus.failed,
        errorCode=error_code,
        errorReason=reason,
    )


async def mark_greeting_seen(user_id: str) -> None:
    """Set the greeting-done flag, creating a stub row when none exists.

    Users who never reached the dump (or whose browser lost the local
    flag) still need "seen" to stick server-side, so this upserts a
    minimal skipped-completed row rather than silently no-opping.
    """
    await OnboardingBrainDump.prisma().upsert(
        where={"userId": user_id},
        data={
            "create": {**_greeting_only_row(user_id), "greetingSeen": True},
            "update": {"greetingSeen": True},
        },
    )


async def ensure_dump(user_id: str) -> OnboardingBrainDump:
    """The user's row, creating the same stub as ``mark_greeting_seen`` if absent."""
    return await OnboardingBrainDump.prisma().upsert(
        where={"userId": user_id},
        data={"create": _greeting_only_row(user_id), "update": {}},
    )


def _greeting_only_row(user_id: str) -> OnboardingBrainDumpCreateInput:
    return {
        "userId": user_id,
        **_TAKE_OWNED_RESET,
        "recordingId": "greeting-only",
        "status": BrainDumpStatus.completed,
        "inputMode": BrainDumpInputMode.skipped,
    }


async def replace_suggested_prompts(
    user_id: str, read_at: datetime, prompts: list[dict[str, Any]]
) -> bool:
    """Write the prompt list, unless the row changed since it was read at ``read_at``.

    Returns ``False`` when another write landed first, so the caller can
    re-read rather than overwrite a dismiss or a send from another tab.
    """
    updated = await OnboardingBrainDump.prisma().update_many(
        where={"userId": user_id, "updatedAt": read_at},
        data={"suggestedPrompts": SafeJson(prompts)},
    )
    return updated == 1


async def replace_plan(
    user_id: str,
    recording_id: str,
    read_at: datetime,
    prompts: list[dict[str, Any]],
    team: dict[str, Any],
) -> bool:
    """Write the ranked prompts and the capped team together, unless the row
    changed since ``read_at`` or now belongs to another take.

    Returns ``False`` when it did not land, so the caller re-reads, as
    ``replace_suggested_prompts`` does.
    """
    updated = await OnboardingBrainDump.prisma().update_many(
        where={"userId": user_id, "recordingId": recording_id, "updatedAt": read_at},
        data={
            "suggestedPrompts": SafeJson(prompts),
            "recommendedExperts": SafeJson(team),
        },
    )
    return updated == 1


# Postgres caps a statement at 32,767 bind parameters, and the first sweep
# after this shipped clears every recording ever stored.
_CLEAR_AUDIO_BATCH = 1000


async def clear_audio_paths(audio_paths: list[str]) -> int:
    """Forget recordings that are about to be deleted from storage.

    Only ``audioPath`` goes: the transcript is kept while the account
    exists, and the size and duration say nothing about what was said.
    Returns how many rows pointed at one of ``audio_paths``.
    """
    batches = [
        audio_paths[start : start + _CLEAR_AUDIO_BATCH]
        for start in range(0, len(audio_paths), _CLEAR_AUDIO_BATCH)
    ]
    cleared = 0
    for batch in batches:
        cleared += await OnboardingBrainDump.prisma().update_many(
            where={"audioPath": {"in": batch}},
            data={"audioPath": None},
        )
    return cleared
