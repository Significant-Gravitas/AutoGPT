"""The brain-dump pipeline: parts → audio → transcript → understanding.

Every step advances ``OnboardingBrainDump.status`` so the loading screen
can narrate honestly. Only the transcript is kept: the recording is deleted
as soon as the transcript is stored. Until then no failure deletes it, so a
failed take stays downloadable and retryable until the retention sweep
takes it (``storage.AUDIO_RETENTION``).
"""

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from fastapi import BackgroundTasks, HTTPException
from prisma import Json
from prisma.enums import BrainDumpInputMode, BrainDumpStatus
from prisma.models import OnboardingBrainDump
from pydantic import BaseModel, ConfigDict, ValidationError

from backend.api.features.experts.experts_db import list_templates
from backend.api.features.experts.models import Expert
from backend.api.features.onboarding_dump import (
    db,
    intro,
    otto_reply,
    plan_context,
    plan_job,
    prompts,
    quality,
    recommend,
    recommend_experts,
    storage,
    transcription,
)
from backend.api.features.onboarding_dump.models import (
    AUDIO_FILE_EXTENSIONS,
    INTERVIEW_RECORDING_PREFIX,
    RECORDING_FILENAME_PREFIX,
    DetectedToolsResponse,
    DetectedToolView,
    DismissDetectedToolResponse,
    ExpertRecommendations,
    FinalizeResponse,
    IntroCardResponse,
    RecommendedExpertsResponse,
    RecommendedProvider,
    RecommendedProvidersResponse,
    SuggestedPrompt,
)
from backend.api.features.onboarding_dump.rate_limit import (
    enforce_personalization_budget,
)
from backend.api.utils.validation_errors import loggable_validation_errors
from backend.copilot.db import user_has_any_session
from backend.copilot.graphiti.ingest import enqueue_conversation_turn
from backend.copilot.model import ONBOARDING_INTERVIEW_KIND
from backend.data.onboarding import (
    format_brain_dump_for_extraction,
    get_user_onboarding,
)
from backend.data.onboarding_role import OTHER
from backend.data.onboarding_wizard import OnboardingWizardProgress
from backend.data.tally import extract_business_understanding
from backend.data.understanding import (
    BusinessUnderstandingInput,
    get_business_understanding,
    upsert_business_understanding,
)
from backend.integrations.inbox_discovery.catalog import SUPPORTED_TOOL_CATALOG
from backend.integrations.inbox_discovery.models import DetectedTool
from backend.integrations.inbox_discovery.service import (
    dismiss_detected_tool,
    get_detected_tools,
    get_dismissed_tool_slugs,
)
from backend.integrations.mcp_catalog import MCPCatalogEntry, get_mcp_catalog
from backend.integrations.oauth import HANDLERS_BY_NAME
from backend.util.virus_scanner import scan_content_safe

logger = logging.getLogger(__name__)

# Each attempt is one read and one conditional write, as for the plan job.
_TEAM_WRITE_ATTEMPTS = 3

TRANSCRIPT_PREVIEW_CHARS = 280


async def finalize_voice_dump(
    user_id: str,
    recording_id: str,
    duration_secs: float | None,
    mime_type: str | None,
    background_tasks: BackgroundTasks,
) -> FinalizeResponse:
    existing = await db.get_dump(user_id)
    if (
        existing is not None
        and existing.recordingId == recording_id
        and existing.status
        in (
            # Also idempotent while the background half of the pipeline is
            # still running: a client retry must not re-transcribe (the
            # part buffer is already discarded) or double-run extraction.
            #
            # ``transcribing`` matters most of all. The buffer is dropped
            # the moment the audio is stored, so a retry that arrives
            # while a long recording is still being transcribed would
            # assemble nothing and mark a perfectly good take failed.
            BrainDumpStatus.transcribing,
            BrainDumpStatus.transcribed,
            BrainDumpStatus.extracting,
            BrainDumpStatus.completed,
        )
    ):
        # Past ``transcribing`` the audio is stored, so parts a retry replayed
        # first only hold a buffer and a slot. Before that, they are the input.
        if existing.status != BrainDumpStatus.transcribing:
            await storage.discard_parts(user_id, recording_id)
        return _pipeline_response(
            existing.status, existing.transcript, BrainDumpInputMode.voice
        )

    # The guard above is a read followed by a write, so two finalizes
    # that arrive together can both pass it and both go on to assemble,
    # store and transcribe the same take. This claim is decided by the
    # database, so exactly one of them proceeds.
    claimed = await db.claim_transition(
        user_id,
        recording_id,
        expected=BrainDumpStatus.recording_uploaded,
        new=BrainDumpStatus.transcribing,
        errorCode=None,
    )
    if not claimed:
        current = await db.get_dump(user_id)
        if current is None:
            # No row, so there is nothing to write results to: every
            # ``update_dump`` below would no-op while ``discard_parts``
            # dropped the buffer for real, leaving stored audio nobody
            # can reach and a client told its dump succeeded. Stop here
            # and keep the parts — the browser still holds them, and a
            # re-upload recreates the row on part 0.
            return FinalizeResponse(
                status=BrainDumpStatus.failed,
                input_mode=BrainDumpInputMode.voice,
                error_code="no_audio_received",
            )
        if current.recordingId != recording_id:
            # There is one row per user, so a newer take from a second
            # tab has taken it over. Returning its status would narrate
            # somebody else's recording back to this client, and writing
            # anything would knock the live take over — so report this
            # take's own outcome and leave the row alone.
            return FinalizeResponse(
                status=BrainDumpStatus.failed,
                input_mode=BrainDumpInputMode.voice,
                error_code="superseded",
            )
        # Our take, already moving under another request. Not ours to
        # process, but its status is the honest answer.
        return _pipeline_response(
            current.status, current.transcript, BrainDumpInputMode.voice
        )

    # A retry of a failed take stores the recording again, so the copy the
    # failed attempt stored has to go too once this one is transcribed.
    earlier_audio_path = (
        existing.audioPath
        if existing is not None and existing.recordingId == recording_id
        else None
    )
    await _admit_processing(user_id, recording_id)
    audio = await storage.assemble_parts(user_id, recording_id)
    if not audio:
        # Nothing buffered server-side. The browser still holds every part
        # in IndexedDB, so this is a re-upload prompt, not a lost dump.
        await db.mark_failed(user_id, recording_id, "no_audio_received")
        return FinalizeResponse(
            status=BrainDumpStatus.failed,
            input_mode=BrainDumpInputMode.voice,
            error_code="no_audio_received",
        )

    filename = _audio_filename(recording_id, mime_type)
    await scan_content_safe(audio, filename=filename)
    try:
        audio_path = await storage.store_audio(user_id, audio, filename)
    except Exception as e:
        logger.warning("Brain dump audio storage failed for user %s: %s", user_id, e)
        await db.mark_failed(user_id, recording_id, "storage_failed")
        return FinalizeResponse(
            status=BrainDumpStatus.failed,
            input_mode=BrainDumpInputMode.voice,
            error_code="storage_failed",
        )

    await db.update_dump(
        user_id,
        recording_id,
        status=BrainDumpStatus.transcribing,
        audioPath=audio_path,
        mimeType=mime_type,
        sizeBytes=len(audio),
        durationSecs=duration_secs,
        errorCode=None,
    )
    # The audio is durable now; the buffer has done its job.
    await storage.discard_parts(user_id, recording_id)

    started_at = time.monotonic()
    try:
        result = await transcription.transcribe(audio, filename, duration_secs)
    except Exception as e:
        logger.warning("Brain dump transcription failed for user %s: %s", user_id, e)
        error_code = (
            "transcription_unavailable"
            if isinstance(e, transcription.TranscriptionUnavailableError)
            else "transcription_failed"
        )
        await db.mark_failed(user_id, recording_id, error_code)
        return FinalizeResponse(
            status=BrainDumpStatus.failed,
            input_mode=BrainDumpInputMode.voice,
            error_code=error_code,
        )

    logger.info(
        "Brain dump transcribed for user %s in %.1fs (%s chars)",
        user_id,
        time.monotonic() - started_at,
        len(result.text),
    )
    # The row forgets the recording in the same write that stores the
    # transcript, so it never points at a file that is about to go.
    transcript_saved = await db.update_dump(
        user_id,
        recording_id,
        status=BrainDumpStatus.transcribed,
        transcript=result.text,
        transcriptLang=result.language,
        audioPath=None,
    )
    # A retry seeing ``transcribing`` left the parts it replayed to this call.
    # Best effort: the transcript is stored, and a slot this misses expires.
    try:
        await storage.discard_parts(user_id, recording_id)
    except Exception as e:
        logger.warning(f"Brain dump replayed parts kept for user {user_id}: {e}")
    if transcript_saved:
        await _delete_recordings([audio_path, earlier_audio_path])
    # The transcript is stored *before* the gate so a rejected dump keeps
    # its text for debugging — the gate only decides whether the
    # personalized pipeline below may run on it. The recording is not kept
    # for a rejected take either: the user re-records from the browser.
    rejection = await quality.check_transcript_quality(result.text)
    if rejection is not None:
        return await _quality_rejection(
            user_id, recording_id, rejection, result.text, BrainDumpInputMode.voice
        )
    # Finalize only does the audio work. Extraction and the Sonnet
    # greeting are LLM calls that can outlive the frontend proxy's 30s
    # request timeout, so they run after this response is sent — the
    # preparing step polls /status and holds the user until
    # ``greeting_ready`` flips.
    background_tasks.add_task(
        _run_background_jobs,
        user_id,
        recording_id,
        result.text,
        BrainDumpInputMode.voice,
    )
    return _pipeline_response(
        BrainDumpStatus.transcribed, result.text, BrainDumpInputMode.voice
    )


class TypedTake(BaseModel):
    """A typed take's answer, and whether this call judged it."""

    model_config = ConfigDict(frozen=True)

    response: FinalizeResponse
    # This call claimed the take and ran the quality gate on it. False when
    # the answer is the row's as it stands: another call's claim, or a take
    # already moving.
    judged: bool


async def finalize_typed_dump(
    user_id: str,
    recording_id: str,
    text: str,
    background_tasks: BackgroundTasks,
    *,
    memory_words: str | None = None,
) -> FinalizeResponse:
    return (
        await finalize_typed_take(
            user_id, recording_id, text, background_tasks, memory_words=memory_words
        )
    ).response


async def give_up_unrun_take(user_id: str, recording_id: str, error_code: str) -> bool:
    """Mark *recording_id*'s take failed with *error_code* while no pipeline
    has run it: still ``recording_uploaded``, or ``transcribed`` with its
    jobs not started. A take the pipeline has moved on, or another take on
    the row, is left as it is. True when the take was given up."""
    for expected in (BrainDumpStatus.transcribed, BrainDumpStatus.recording_uploaded):
        if await db.claim_transition(
            user_id,
            recording_id,
            expected=expected,
            new=BrainDumpStatus.failed,
            errorCode=error_code,
            errorReason=None,
        ):
            return True
    return False


async def give_up_retired_take(
    user_id: str, recording_id: str, error_code: str
) -> bool:
    """Mark *recording_id*'s take failed with *error_code* in any status
    short of a finished one, the pipeline's own included: for a take a
    start-over retired, which the new interview's take replaces however far
    the pipeline got. Its jobs write nothing once it is failed
    (``db.owns_dump``) or off the row. True when the take was given up."""
    for expected in (
        BrainDumpStatus.extracting,
        BrainDumpStatus.transcribed,
        BrainDumpStatus.transcribing,
        BrainDumpStatus.recording_uploaded,
    ):
        if await db.claim_transition(
            user_id,
            recording_id,
            expected=expected,
            new=BrainDumpStatus.failed,
            errorCode=error_code,
            errorReason=None,
        ):
            return True
    return False


async def reopen_unjudged_take(user_id: str, recording_id: str) -> bool:
    """Put a take whose row was claimed and left ``transcribed`` with no
    answer back where a finalize claims it again, so its words are judged
    rather than read as a ruling. True when the row held that take there."""
    return await db.claim_transition(
        user_id,
        recording_id,
        expected=BrainDumpStatus.transcribed,
        new=BrainDumpStatus.recording_uploaded,
    )


async def finalize_typed_take(
    user_id: str,
    recording_id: str,
    text: str,
    background_tasks: BackgroundTasks,
    *,
    input_mode: BrainDumpInputMode = BrainDumpInputMode.typed,
    call_take: bool = False,
    memory_words: str | None = None,
) -> TypedTake:
    """A take of words with no recording to transcribe, through the
    pipeline, as *input_mode*: ``typed`` for typing, ``voice`` for a call's
    words, which the quality gate judges as speech and every answer reports
    as spoken. *call_take* says it is a voice call's, made by the call's
    hand-off, which may displace another call's take still being processed
    (``db.call_take_displaces``). *memory_words* is what an interview's
    take writes to the memory graph where that is not *text* itself
    (``_run_background_jobs``)."""
    # Same idempotency contract as the voice path: a repeated submit must
    # not reset the row or queue a second extraction and greeting on top
    # of the pair already running.
    existing = await db.get_dump(user_id)
    if (
        existing is not None
        and existing.recordingId == recording_id
        and existing.status
        in (
            BrainDumpStatus.transcribing,
            BrainDumpStatus.transcribed,
            BrainDumpStatus.extracting,
            BrainDumpStatus.completed,
        )
    ):
        return TypedTake(
            response=_pipeline_response(
                existing.status, existing.transcript, existing.inputMode
            ),
            judged=False,
        )

    await db.start_dump(user_id, recording_id, input_mode, call_take=call_take)
    # Same reasoning as the voice path: only the caller that wins this
    # transition queues the extraction and greeting pair.
    claimed = await db.claim_transition(
        user_id,
        recording_id,
        expected=BrainDumpStatus.recording_uploaded,
        new=BrainDumpStatus.transcribed,
        transcript=text.strip(),
    )
    if not claimed:
        # Losing the claim means another finalize owns the row — this
        # take, or a newer one submitted from a second tab. Either way
        # this request must not queue a second pipeline, so there is no
        # falling through to the tasks below.
        current = await db.get_dump(user_id)
        if current is None:
            response = FinalizeResponse(
                status=BrainDumpStatus.failed, input_mode=input_mode
            )
        elif current.recordingId != recording_id:
            response = FinalizeResponse(
                status=BrainDumpStatus.failed,
                input_mode=input_mode,
                error_code="superseded",
            )
        else:
            response = _pipeline_response(
                current.status, current.transcript, current.inputMode
            )
        return TypedTake(response=response, judged=False)

    await _admit_processing(user_id, recording_id)
    # Typed dumps skip transcription but not the gate: a keyboard can
    # produce "asdf asdf asdf" just as easily as a silent mic produces a
    # hallucinated transcript. Only the claim winner reaches this point,
    # so concurrent retries never run duplicate quality checks.
    rejection = await quality.check_transcript_quality(text, input_mode=input_mode)
    if rejection is not None:
        return TypedTake(
            response=await _quality_rejection(
                user_id, recording_id, rejection, text, input_mode
            ),
            judged=True,
        )

    background_tasks.add_task(
        _run_background_jobs,
        user_id,
        recording_id,
        text.strip(),
        input_mode,
        memory_words=memory_words,
    )
    return TypedTake(
        response=_pipeline_response(
            BrainDumpStatus.transcribed, text.strip(), input_mode
        ),
        judged=True,
    )


async def rerun_corrected_take(
    user_id: str,
    recording_id: str,
    text: str,
    background_tasks: BackgroundTasks,
    *,
    input_mode: BrainDumpInputMode,
    mark_corrected: Callable[[], Awaitable[bool]],
    corrections: str | None = None,
) -> FinalizeResponse | None:
    """Run the pipeline again on a finished take's corrected words *text*:
    the take keeps its id, its words are replaced and its plan cleared
    (``db.reopen_for_correction``), and its jobs are queued on
    *background_tasks*. The words were judged already, so the quality gate
    does not judge them again. The memory graph holds the take's words from
    its first hand-off and any correction before, so only *corrections*,
    what the person newly stated in their edits, goes to it.

    The spend is admitted against the personalization budget before
    anything is written, so a refusal changes nothing; then
    *mark_corrected* counts the correction, atomically and only while the
    interview has corrections left. None when it has none left, or the row
    no longer holds the take ``completed``.

    Raises:
        HTTPException: 429 over the personalization budget, 503 while it
            cannot be read.
    """
    await enforce_personalization_budget(user_id)
    if not await mark_corrected():
        return None
    words = text.strip()
    if not await db.reopen_for_correction(user_id, recording_id, words):
        return None
    logger.info(
        f"Brain dump take for user {user_id} corrected; the pipeline runs again"
    )
    background_tasks.add_task(
        _run_background_jobs,
        user_id,
        recording_id,
        words,
        input_mode,
        memory_words=corrections or "",
    )
    return _pipeline_response(BrainDumpStatus.transcribed, words, input_mode)


async def _delete_recordings(audio_paths: list[str | None]) -> None:
    """Delete a transcribed take's recordings, best effort.

    The transcript is already stored, so a failed delete must not fail the
    take. The row no longer points at the files, and the retention sweep
    deletes them within ``storage.AUDIO_RETENTION``. The log carries no
    paths: they carry user IDs.
    """
    paths = [path for path in audio_paths if path]
    outcomes = await asyncio.gather(
        *(storage.delete_audio(path) for path in paths), return_exceptions=True
    )
    errors = [type(o).__name__ for o in outcomes if isinstance(o, BaseException)]
    if errors:
        logger.warning(
            f"Brain dump recordings not deleted after transcription ({len(errors)} "
            f"of {len(paths)}), left to the retention sweep: {', '.join(errors)}"
        )


async def _admit_processing(user_id: str, recording_id: str) -> None:
    try:
        await enforce_personalization_budget(user_id)
    except HTTPException as exc:
        code = (
            "rate_limited" if exc.status_code == 429 else "personalization_unavailable"
        )
        await db.mark_failed(user_id, recording_id, code)
        raise


async def _quality_rejection(
    user_id: str,
    recording_id: str,
    rejection: quality.QualityRejection,
    transcript: str,
    input_mode: BrainDumpInputMode,
) -> FinalizeResponse:
    """Mark the row failed with the gate's verdict and build the response.

    Shared by the voice and typed paths so the reject contract (log, mark
    failed, surface the error code and reason) cannot drift between them.
    An ``insufficient_content`` reject also sends back what was heard, so
    the not-enough screen can show it, and which of Otto's fixed first lines
    fits it (``otto_reply``). ``no_usable_speech`` never does: its
    text is empty, symbols, a decoder loop or words the person never said.
    """
    logger.info(
        f"Brain dump ({input_mode}) rejected by quality gate for user "
        f"{user_id} ({rejection.error_code}, {rejection.reason})"
    )
    await db.mark_failed(user_id, recording_id, rejection.error_code, rejection.reason)
    heard = transcript.strip()[:TRANSCRIPT_PREVIEW_CHARS]
    is_insufficient = rejection.error_code == quality.INSUFFICIENT_CONTENT
    return FinalizeResponse(
        status=BrainDumpStatus.failed,
        input_mode=input_mode,
        error_code=rejection.error_code,
        error_reason=rejection.reason,
        transcript_words=quality.count_words(transcript),
        transcript_preview=(heard or None) if is_insufficient else None,
        otto_reply_kind=(
            await otto_reply.pick_reply_kind(
                heard, typed=input_mode == BrainDumpInputMode.typed
            )
            if is_insufficient and heard
            else None
        ),
    )


async def finalize_skipped_dump(
    user_id: str,
    recording_id: str,
    background_tasks: BackgroundTasks | None = None,
) -> FinalizeResponse:
    """Record the skip so the copilot intro can take Path B.

    Skipping is a first-class outcome, not an error — the row exists so
    the intro endpoint can tell "skipped" apart from "never got here".
    When inbox discovery has already found connectable tools for the user
    and a background runner is available, queue a lightweight role+tools
    plan job so the plan step tailors starter tasks to their stack instead
    of showing the generic role list. That job's model calls are
    personalization work, admitted against the personalization budget like
    any take's; a refusal costs the take its tailored plan, never the skip.
    """
    dump = await db.start_dump(user_id, recording_id, BrainDumpInputMode.skipped)
    if dump.recordingId != recording_id or dump.status in (
        BrainDumpStatus.extracting,
        BrainDumpStatus.completed,
    ):
        return FinalizeResponse(status=dump.status, input_mode=dump.inputMode)

    if background_tasks is not None:
        detected_tools = await _detected_plan_tools(user_id)
        if detected_tools:
            claimed = await db.claim_transition(
                user_id,
                recording_id,
                expected=BrainDumpStatus.recording_uploaded,
                new=BrainDumpStatus.extracting,
            )
            if not claimed:
                return await _skip_as_it_stands(user_id)
            if await _admits_tool_plan(user_id):
                background_tasks.add_task(
                    _run_skipped_tool_plan_jobs,
                    user_id,
                    recording_id,
                    detected_tools,
                )
                return FinalizeResponse(
                    status=BrainDumpStatus.extracting,
                    input_mode=BrainDumpInputMode.skipped,
                )
            # This request holds the take, so it completes it with the role plan.
            await db.update_dump(
                user_id, recording_id, status=BrainDumpStatus.completed
            )
            return FinalizeResponse(
                status=BrainDumpStatus.completed,
                input_mode=BrainDumpInputMode.skipped,
            )

    # Only from where ``start_dump`` left it: a request for the same skip that
    # queued the tool plan meanwhile keeps its take running.
    if not await db.claim_transition(
        user_id,
        recording_id,
        expected=BrainDumpStatus.recording_uploaded,
        new=BrainDumpStatus.completed,
    ):
        return await _skip_as_it_stands(user_id)
    return FinalizeResponse(
        status=BrainDumpStatus.completed, input_mode=BrainDumpInputMode.skipped
    )


async def _skip_as_it_stands(user_id: str) -> FinalizeResponse:
    """The row as another request for the same skip left it."""
    dump = await db.get_dump(user_id)
    if dump is None:
        return FinalizeResponse(
            status=BrainDumpStatus.completed, input_mode=BrainDumpInputMode.skipped
        )
    return FinalizeResponse(status=dump.status, input_mode=dump.inputMode)


async def _admits_tool_plan(user_id: str) -> bool:
    """Whether the personalization budget admits a skipped take's tool plan.

    A refusal, or a budget that cannot be read, leaves the skip to complete
    with the role plan rather than failing it.
    """
    try:
        await enforce_personalization_budget(user_id)
    except HTTPException as exc:
        logger.info(
            f"Skipped take for user {user_id}: personalization budget refused "
            f"the tool plan ({exc.status_code}); the role plan stands"
        )
        return False
    return True


async def _run_skipped_tool_plan_jobs(
    user_id: str,
    recording_id: str,
    detected_tools: Sequence[str],
) -> None:
    """Generate role- and tool-tailored starter tasks for a skipped dump.

    Always marks the take completed (or failed if completion cannot write)
    so polling terminates cleanly. If generation returns nothing, leaves
    ``suggestedPrompts`` empty so ``get_plan`` falls back to the static role
    plan.
    """
    started = time.monotonic()
    try:
        # Strict: a failed read leaves the role plan to stand rather than
        # storing a plan made without the person's role and pain points.
        user_role, pain_points = await read_wizard_answers(user_id)
        team = recommend_experts.fallback_expert_recommendations(
            user_role, pain_points, await safe_templates(user_id)
        )
        team_stored, generated = await asyncio.gather(
            _store_team(user_id, recording_id, team),
            intro.generate_role_tools_prompts(
                user_role=user_role,
                pain_points=pain_points,
                detected_tools=detected_tools,
            ),
            return_exceptions=True,
        )
        prompts_stored = False
        if isinstance(generated, list) and generated:
            prompts_stored = await db.store_greeting(
                user_id,
                recording_id,
                "",
                [p.model_dump() for p in generated],
            )
        if prompts_stored and team_stored is True:
            await plan_job.store_ranked_plan(
                user_id,
                recording_id,
                "",
                user_role,
                pain_points,
                detected_tools=detected_tools,
            )
    except Exception as e:  # background task, nowhere to raise
        logger.warning("Skipped-dump tool plan failed for user %s: %s", user_id, e)
    try:
        await db.update_dump(user_id, recording_id, status=BrainDumpStatus.completed)
    except Exception as e:  # background task, nowhere to raise
        logger.error("Brain dump completion failed for user %s: %s", user_id, e)
        await db.mark_failed(user_id, recording_id, "understanding_failed")
        return
    logger.info(
        f"Skipped-dump tool plan ready for user {user_id} "
        f"{time.monotonic() - started:.1f}s after skip"
    )


async def _run_background_jobs(
    user_id: str,
    recording_id: str,
    transcript: str,
    input_mode: BrainDumpInputMode,
    *,
    memory_words: str | None = None,
) -> None:
    """Run the plan's jobs, the understanding, the provider picks and, for an
    interview's take, its memory job side by side.

    Snapshot the signup context before extraction updates it; recommendations
    read the current transcript directly.

    One background task, not three: ``BackgroundTasks`` awaits what it is
    given strictly in order, so a second entry would not start until the
    first had finished — and would never start at all if something escaped
    it. Gathered here they are genuinely concurrent, and none can take the
    others down.

    Only the plan's jobs end the plan step's wait (``_run_plan_jobs``). The
    understanding and the provider picks each write their own column, read
    after the trial, so the step does not wait on either.

    *memory_words* is what the memory job writes: the transcript when
    omitted, the person's edits alone on a corrected re-run.
    """
    try:
        claimed = await db.claim_transition(
            user_id,
            recording_id,
            expected=BrainDumpStatus.transcribed,
            new=BrainDumpStatus.extracting,
        )
    except Exception as e:  # background task, nowhere to raise
        logger.error("Brain dump completion failed for user %s: %s", user_id, e)
        await db.mark_failed(user_id, recording_id, "understanding_failed")
        return
    if not claimed:
        # A newer take owns the row, or this take was given up while its
        # jobs were queued (``give_up_unrun_take``). Its row writes would all
        # no-op, but the business understanding is shared user context with
        # no recording id on it: carrying on would fold an abandoned take's
        # transcript into the context the live take is about to write.
        logger.info("Brain dump take for user %s superseded; stopping", user_id)
        return
    wizard_context = await wizard_answers(user_id)
    await asyncio.gather(
        _run_plan_jobs(user_id, recording_id, transcript, wizard_context),
        _run_understanding(user_id, recording_id, transcript, input_mode),
        _run_provider_recommendations(user_id, recording_id, transcript),
        _run_memory(
            user_id,
            recording_id,
            transcript if memory_words is None else memory_words,
        ),
        return_exceptions=True,
    )


async def _run_memory(user_id: str, recording_id: str, words: str) -> None:
    """An interview's words, queued once for the memory graph: the person's
    own, never Otto's side of the conversation. The interview's chat turns
    write nothing to it, so this is the one place they reach it. A brain-dump
    take writes nothing.

    Never raises and never touches the dump: a failure costs the memory, not
    the take.
    """
    if not recording_id.startswith(INTERVIEW_RECORDING_PREFIX) or not words.strip():
        return
    try:
        await enqueue_conversation_turn(user_id, recording_id, words)
    except Exception as e:  # background task, nowhere to raise
        logger.warning("Brain dump memory not queued for user %s: %s", user_id, e)


async def _run_plan_jobs(
    user_id: str,
    recording_id: str,
    transcript: str,
    wizard_context: tuple[str | None, list[str]],
) -> None:
    """The greeting and team jobs, the plan job built from both, then completion.

    The plan job reads what the greeting and team jobs stored, so it runs
    after them, only when both stored something, and before the dump is
    marked completed: the plan step waits on that status, so it never shows
    the unranked list. The dump stays pending until the team job settles
    too, so readers do not replace an in-flight team with a fallback.

    An interview's take is read back here, from its id, so the first
    hand-off, an owed one and a corrected re-run all plan from the interview
    as it happened and the task the person agreed to
    (``plan_context.read_plan_context``). These jobs alone get it; with none
    readable they plan from *transcript* alone.
    """
    started = time.monotonic()
    context, detected_tools = await asyncio.gather(
        plan_context.read_plan_context(user_id, recording_id),
        _detected_plan_tools(user_id),
    )
    greeting, team = await asyncio.gather(
        _run_greeting(
            user_id,
            recording_id,
            transcript,
            context=context,
            detected_tools=detected_tools,
        ),
        _run_expert_recommendations(
            user_id,
            recording_id,
            transcript,
            wizard_context,
            context=context,
            detected_tools=detected_tools,
        ),
        return_exceptions=True,
    )
    if greeting is True and team is True:
        user_role, pain_points = wizard_context
        rank_kwargs: dict[str, Any] = {"context": context}
        if detected_tools:
            rank_kwargs["detected_tools"] = detected_tools
        await plan_job.store_ranked_plan(
            user_id,
            recording_id,
            transcript,
            user_role,
            pain_points,
            **rank_kwargs,
        )
    if greeting is not True:
        return
    try:
        await db.update_dump(user_id, recording_id, status=BrainDumpStatus.completed)
    except Exception as e:  # background task, nowhere to raise
        logger.error("Brain dump completion failed for user %s: %s", user_id, e)
        await db.mark_failed(user_id, recording_id, "understanding_failed")
        return
    logger.info(
        f"Brain dump plan ready for user {user_id} "
        f"{time.monotonic() - started:.1f}s after the pipeline started"
    )


async def _run_greeting(
    user_id: str,
    recording_id: str,
    transcript: str,
    *,
    context: plan_context.PlanContext | None = None,
    detected_tools: Sequence[str] | None = None,
) -> bool:
    """The greeting job: what Otto heard, and the tasks under it.

    Anything that escapes here has no request to report to, so it marks
    the dump failed — that releases the screens polling it instead of
    leaving them to hang until their ceiling. Returns whether the greeting
    was stored, which the plan job and the completion need.
    """
    started = time.monotonic()
    try:
        intro_kwargs: dict[str, Any] = {"context": context}
        if detected_tools:
            intro_kwargs["detected_tools"] = detected_tools
        greeting, prompts = await intro.generate_intro(
            transcript,
            **intro_kwargs,
        )
        stored = await db.store_greeting(
            user_id, recording_id, greeting, [p.model_dump() for p in prompts]
        )
    except Exception as e:  # background task, nowhere to raise
        logger.error("Brain dump completion failed for user %s: %s", user_id, e)
        await db.mark_failed(user_id, recording_id, "understanding_failed")
        return False
    logger.info(
        f"Brain dump greeting for user {user_id} took "
        f"{time.monotonic() - started:.1f}s"
    )
    return stored


async def _run_understanding(
    user_id: str,
    recording_id: str,
    transcript: str,
    input_mode: BrainDumpInputMode,
) -> None:
    """The memory extraction: the transcript folded into the user's business
    understanding, which Otto's chats read as context.

    Its own job, so the greeting and the plan never wait on it. Never raises
    and never touches the dump: a failed extraction still stores the
    transcript (``_extract_understanding``), and a failed write costs the
    context, not the take.
    """
    try:
        extracted = await _extract_understanding(user_id, transcript)
        extracted.additional_notes = _append_note(
            extracted.additional_notes, transcript, input_mode
        )
        # Re-checked rather than inferred from the claim: extraction is an
        # LLM call, so the row has had seconds — minutes, for a long
        # transcript — to change hands since, or to be corrected.
        if not await db.owns_dump(user_id, recording_id, transcript):
            logger.info(
                "Brain dump take for user %s superseded; understanding not stored",
                user_id,
            )
            return
        await upsert_business_understanding(user_id, extracted)
    except Exception as e:  # background task, nowhere to raise
        logger.error("Brain dump understanding not stored for user %s: %s", user_id, e)


INBOX_DETECTED_PROVIDER_REASON = "Detected in your connected inbox."
MAX_INBOX_RECOMMENDATIONS = 6
MAX_PLAN_DETECTED_TOOLS = 8
_MAIL_PROVIDERS = frozenset({"google", "microsoft"})


def _hosted_mcp_by_name() -> dict[str, MCPCatalogEntry]:
    return {
        entry.name: entry
        for entry in get_mcp_catalog()
        if entry.mcp_server.connection_mode == "hosted"
    }


def _resolve_connectable_tool(
    tool: DetectedTool,
    known_native: Mapping[str, object],
    hosted_mcp: Mapping[str, MCPCatalogEntry],
) -> tuple[str | None, bool, bool]:
    """Resolve *tool* to ``(provider_id, is_mcp, oauth_ready)``."""
    native = tool.native_provider
    mcp_entry = hosted_mcp.get(tool.mcp_name) if tool.mcp_name else None
    mcp_oauth = bool(mcp_entry and "oauth" in mcp_entry.mcp_server.auth_methods)

    if native and native in known_native:
        native_oauth = native in HANDLERS_BY_NAME
        return native, False, native_oauth or mcp_oauth
    if mcp_entry is not None:
        return mcp_entry.name, True, mcp_oauth
    return None, False, False


async def _detected_plan_tools(user_id: str) -> list[str]:
    """Connectable inbox-detected tool names to inform plan generation.

    Excludes the scanned mail provider(s) and unconnectable tools so Otto
    only builds starter tasks around integrations the user can wire up right
    after starting their trial. Never raises.
    """
    try:
        cached, detected = await get_detected_tools(user_id)
    except Exception:
        logger.debug(
            "Inbox-discovered tools unavailable for plan (user=%s)",
            user_id,
            exc_info=True,
        )
        return []
    if cached is None or not detected:
        return []
    scanned = set(cached.scanned_providers)
    known = recommend.known_providers()
    hosted_mcp = _hosted_mcp_by_name()
    names: list[str] = []
    seen: set[str] = set()
    for tool in detected:
        if tool.slug in scanned or tool.native_provider in scanned:
            continue
        provider_id, _, _ = _resolve_connectable_tool(tool, known, hosted_mcp)
        if not provider_id or provider_id in _MAIL_PROVIDERS:
            continue
        key = tool.display_name.strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        names.append(tool.display_name.strip())
        if len(names) >= MAX_PLAN_DETECTED_TOOLS:
            break
    return names


async def get_detected_tools_view(user_id: str) -> DetectedToolsResponse:
    """Return PII-free inbox-detected tools for onboarding profile/plan UI."""
    try:
        cached, tools = await get_detected_tools(user_id)
    except Exception:
        logger.debug(
            "Inbox-discovered tools unavailable for user %s",
            user_id,
            exc_info=True,
        )
        return DetectedToolsResponse(ready=False, tools=[])

    if cached is None:
        return DetectedToolsResponse(ready=False, tools=[])

    if len(cached.scanned_providers) >= 2:
        mail_provider = "both"
    elif cached.scanned_providers:
        mail_provider = cached.scanned_providers[0]
    else:
        mail_provider = None

    scanned = set(cached.scanned_providers)
    known = recommend.known_providers()
    hosted_mcp = _hosted_mcp_by_name()
    views: list[DetectedToolView] = []
    for tool in tools:
        if tool.slug in scanned or tool.native_provider in scanned:
            continue
        provider_id, is_mcp, oauth_ready = _resolve_connectable_tool(
            tool, known, hosted_mcp
        )
        views.append(
            DetectedToolView(
                slug=tool.slug,
                display_name=tool.display_name,
                provider_id=provider_id,
                is_mcp=is_mcp,
                oauth_ready=oauth_ready,
                category=tool.category,
                confidence=tool.confidence,
            )
        )
    return DetectedToolsResponse(
        ready=True,
        mail_provider=mail_provider,
        tools=views,
    )


async def dismiss_detected_tool_for_user(
    user_id: str, slug: str
) -> DismissDetectedToolResponse:
    normalized = slug.strip().lower()
    ok = await dismiss_detected_tool(user_id, normalized)
    return DismissDetectedToolResponse(dismissed=ok, slug=normalized)


async def _inbox_recommended_providers(user_id: str) -> list[RecommendedProvider]:
    """Native and hosted-MCP providers discovered from the user's connected
    inbox, filtered to connectable providers and excluding dismissed tools."""
    try:
        _, detected = await get_detected_tools(user_id)
    except Exception:
        logger.debug(
            "Inbox-discovered providers unavailable for user %s",
            user_id,
            exc_info=True,
        )
        return []
    if not detected:
        return []
    known = recommend.known_providers()
    hosted_mcp = _hosted_mcp_by_name()
    picks: list[RecommendedProvider] = []
    seen: set[str] = set()
    for tool in detected:
        if tool.slug in _MAIL_PROVIDERS or tool.native_provider in _MAIL_PROVIDERS:
            continue
        provider_id, _, _ = _resolve_connectable_tool(tool, known, hosted_mcp)
        if not provider_id or provider_id in _MAIL_PROVIDERS or provider_id in seen:
            continue
        seen.add(provider_id)
        picks.append(
            RecommendedProvider(
                provider=provider_id,
                reason=INBOX_DETECTED_PROVIDER_REASON,
                source="inbox",
            )
        )
        if len(picks) >= MAX_INBOX_RECOMMENDATIONS:
            break
    return picks


def _merge_recommended_providers(
    primary: list[RecommendedProvider],
    secondary: list[RecommendedProvider],
) -> list[RecommendedProvider]:
    merged: list[RecommendedProvider] = []
    seen: set[str] = set()
    primary_count = 0
    for item in primary:
        if item.provider in seen:
            continue
        if primary_count >= recommend.MAX_RECOMMENDATIONS:
            break
        seen.add(item.provider)
        merged.append(item)
        primary_count += 1
    secondary_count = 0
    for item in secondary:
        if item.provider in seen:
            continue
        if secondary_count >= MAX_INBOX_RECOMMENDATIONS:
            break
        seen.add(item.provider)
        merged.append(item)
        secondary_count += 1
    return merged


async def _run_provider_recommendations(
    user_id: str, recording_id: str, transcript: str
) -> None:
    """The recommendation job, deliberately separate from the plan's jobs.

    It writes only ``recommendedProviders`` — never the dump status — so a
    failure here can't strand the loading screen or mask a good greeting.
    ``generate_recommendations`` never raises; an empty result is stored
    as the final answer so the client stops polling. It can outlive the
    take's completion, so it writes only while the take still holds its
    words: a take corrected since gets the corrected words' picks.
    """
    recommendations = await recommend.generate_recommendations(transcript)
    inbox_recommendations = await _inbox_recommended_providers(user_id)
    recommendations = _merge_recommended_providers(
        recommendations, inbox_recommendations
    )
    try:
        await db.update_take_words(
            user_id,
            recording_id,
            transcript,
            recommendedProviders=Json([r.model_dump() for r in recommendations]),
        )
    except Exception as e:  # background task, nowhere to raise
        logger.warning(
            "Brain dump provider recommendations not stored for user %s: %s",
            user_id,
            e,
        )


def _dismissed_provider_ids(dismissed_slugs: set[str]) -> set[str]:
    ids = set(dismissed_slugs)
    for entry in SUPPORTED_TOOL_CATALOG:
        if entry.slug in dismissed_slugs:
            if entry.native_provider:
                ids.add(entry.native_provider.lower())
            if entry.mcp_name:
                ids.add(entry.mcp_name.lower())
    return ids


async def get_recommended_providers(user_id: str) -> RecommendedProvidersResponse:
    """Stored recommendations for the "Connect your tools" experience.

    ``ready`` is true once the job has written its result (a null column
    means it is still running), or immediately when there is no transcript
    to recommend from. The dump ``status`` deliberately plays no part —
    it tracks the greeting pipeline, which can finish before this job.
    The client caps its own polling for rows the job never got to write
    (e.g. a process restart mid-job).
    """
    dump = await db.get_dump(user_id)
    if dump is None or not (dump.transcript or "").strip():
        return RecommendedProvidersResponse(
            ready=True,
            providers=await _inbox_recommended_providers(user_id),
        )
    if dump.recommendedProviders is None:
        return RecommendedProvidersResponse(ready=False)
    stored = _stored_recommendations(dump.recommendedProviders)
    if any(item.source == "inbox" for item in stored):
        dismissed_slugs = await get_dismissed_tool_slugs(user_id)
        if dismissed_slugs:
            dismissed_ids = _dismissed_provider_ids(dismissed_slugs)
            stored = [
                item
                for item in stored
                if item.source != "inbox"
                or (
                    item.provider.lower() not in dismissed_ids
                    and item.provider.lower().removeprefix("mcp_") not in dismissed_ids
                )
            ]
    inbox_recommendations = await _inbox_recommended_providers(user_id)
    stored_primary = [item for item in stored if item.source != "inbox"]
    stored_inbox = [item for item in stored if item.source == "inbox"]
    return RecommendedProvidersResponse(
        ready=True,
        providers=_merge_recommended_providers(
            stored_primary, [*stored_inbox, *inbox_recommendations]
        ),
    )


def _stored_recommendations(raw: object) -> list[RecommendedProvider]:
    if not isinstance(raw, list):
        return []
    out: list[RecommendedProvider] = []
    for item in raw:
        if not isinstance(item, dict) or not isinstance(item.get("provider"), str):
            continue
        reason = item.get("reason", "")
        raw_source = item.get("source")
        if raw_source in ("conversation", "inbox"):
            source = raw_source
        elif reason == INBOX_DETECTED_PROVIDER_REASON:
            source = "inbox"
        else:
            source = "conversation"
        out.append(
            RecommendedProvider(
                provider=item["provider"],
                reason=reason if isinstance(reason, str) else "",
                source=source,
            )
        )
    return out


async def _run_expert_recommendations(
    user_id: str,
    recording_id: str,
    transcript: str,
    wizard_context: tuple[str | None, list[str]],
    *,
    context: plan_context.PlanContext | None = None,
    detected_tools: Sequence[str] | None = None,
) -> bool:
    """The team job, run beside the greeting in ``_run_plan_jobs``.

    Like the provider job it writes one column and never the dump status,
    so it cannot strand the loading screen. It always writes *something*:
    a row left with a null column is "still running" to the reader, and
    the client would poll it until its own ceiling. Returns whether the
    take has a team, which the plan job needs.
    """
    started = time.monotonic()
    user_role, pain_points = wizard_context
    team_kwargs: dict[str, Any] = {
        "user_role": user_role,
        "pain_points": pain_points,
        "templates": await safe_templates(user_id),
        "context": context,
    }
    if detected_tools:
        team_kwargs["detected_tools"] = detected_tools
    team = await recommend_experts.generate_expert_recommendations(
        transcript, **team_kwargs
    )
    logger.info(
        f"Brain dump team for user {user_id} took {time.monotonic() - started:.1f}s"
    )
    return await _store_team(user_id, recording_id, team)


async def _store_team(
    user_id: str, recording_id: str, team: ExpertRecommendations
) -> bool:
    """Store the team job's team, unless the take already has one.

    A running take can already have the role team the plan step settled on
    (``plan_service.settle_plan``), which the trial hires, or the one an
    earlier attempt at this take stored; either stands. Returns whether the
    take has a team now, which the plan job needs.
    """
    try:
        for _ in range(_TEAM_WRITE_ATTEMPTS):
            dump = await db.get_dump(user_id)
            if dump is None or dump.recordingId != recording_id:
                return False
            if dump.recommendedExperts is not None:
                return True
            if await db.replace_team(
                user_id, recording_id, dump.updatedAt, team.model_dump()
            ):
                return True
    except Exception as e:  # background task, nowhere to raise
        logger.warning(
            "Brain dump expert recommendations not stored for user %s: %s", user_id, e
        )
        return False
    logger.warning(
        f"Brain dump team for user {user_id}: gave up after "
        f"{_TEAM_WRITE_ATTEMPTS} lost writes"
    )
    return False


async def wizard_answers(user_id: str) -> tuple[str | None, list[str]]:
    """``(user_role, pain_points)`` from the signup wizard's answers.

    A read that fails costs the recommendation its wizard context, not
    the recommendation. Paths that store what they build from the answers
    use ``read_wizard_answers``, which raises instead.
    """
    try:
        return await read_wizard_answers(user_id)
    except Exception as e:
        logger.warning(f"Brain dump team: wizard answers read failed: {e}")
        return None, []


async def read_wizard_answers(user_id: str) -> tuple[str | None, list[str]]:
    """``(user_role, pain_points)``, raising when a read fails.

    The wizard's saved progress holds them from the role step on. The
    understanding gets its copy only at the wizard's last step, so it
    answers only for an account with no saved answers.
    """
    saved = _saved_wizard_answers((await get_user_onboarding(user_id)).wizardProgress)
    if saved is not None:
        return saved
    understanding = await get_business_understanding(user_id)
    if understanding is None:
        return None, []
    return understanding.user_role, understanding.pain_points


def _saved_wizard_answers(stored: object) -> tuple[str, list[str]] | None:
    try:
        progress = OnboardingWizardProgress.model_validate(stored) if stored else None
    except ValidationError as e:
        logger.warning(
            f"Brain dump team: wizard progress unusable: {loggable_validation_errors(e)}"
        )
        return None
    if progress is None:
        return None
    # The profile the wizard submits sends Other's typed text as the role.
    role = progress.otherRole.strip() if progress.role == OTHER else progress.role
    if not role:
        return None
    return role, list(progress.painPoints)


async def safe_templates(user_id: str) -> list[Expert]:
    try:
        return await list_templates(user_id=user_id)
    except Exception as e:
        logger.warning("Brain dump team: roster read failed: %s", e)
        return []


async def get_recommended_experts(user_id: str) -> RecommendedExpertsResponse:
    """The team section's content, polled by the onboarding loading screen.

    ``ready=false`` only while the job is still running; every other
    state — no dump, a dump the job never got to — resolves to
    a final answer here rather than leaving the client polling.
    """
    dump = await db.get_dump(user_id)
    team, pending = await team_for_dump(user_id, dump)
    return RecommendedExpertsResponse(ready=not pending, team=team)


async def team_for_dump(
    user_id: str, dump: OnboardingBrainDump | None
) -> tuple[ExpertRecommendations | None, bool]:
    """``(team, pending)`` for one user, shared by /intro and this reader.

    The invariant both surfaces rely on: a team that is
    not pending is always an object — possibly with no experts — so the
    "raise your own" door is always there to render.
    """
    if dump is None or nothing_to_reflect(dump):
        # Path B and every other take with nothing to read: the job never
        # ran, and the wizard's answers are the whole basis for a team.
        return await _fallback_team(user_id), False

    stored = dump.recommendedExperts
    if stored is None:
        if dump.status not in (BrainDumpStatus.completed, BrainDumpStatus.failed):
            return None, True
        # Terminal with nothing written: the job died with the process.
        return await _fallback_team(user_id), False

    try:
        team = ExpertRecommendations.model_validate(stored)
    except ValidationError as e:
        logger.warning(
            f"Brain dump team: stored value unusable: {loggable_validation_errors(e)}"
        )
        return await _fallback_team(user_id), False
    if team.source == "disabled":
        # Legacy rows written before team recommendations were available.
        return await _fallback_team(user_id), False
    return team, False


async def _fallback_team(user_id: str) -> ExpertRecommendations:
    user_role, pain_points = await wizard_answers(user_id)
    return recommend_experts.fallback_expert_recommendations(
        user_role, pain_points, await safe_templates(user_id)
    )


async def _extract_understanding(
    user_id: str, transcript: str
) -> BusinessUnderstandingInput:
    """The structured understanding for ``transcript``, or an empty one.

    Never raises. A failed extraction must not cost the user their
    transcript — the raw text still lands in the understanding, so the
    copilot's <user_context> is personalised even without structured
    fields.
    """
    try:
        understanding = await get_business_understanding(user_id)
        formatted = format_brain_dump_for_extraction(
            user_name=(understanding.user_name if understanding else None) or "",
            user_role=(understanding.user_role if understanding else None) or "",
            transcript=transcript,
        )
        return await extract_business_understanding(formatted)
    except Exception as e:
        logger.warning("Brain dump extraction failed for user %s: %s", user_id, e)
        return BusinessUnderstandingInput.model_construct()


def _append_note(
    existing: str | None, transcript: str, input_mode: BrainDumpInputMode
) -> str:
    label = (
        "Onboarding brain dump (typed)"
        if input_mode == BrainDumpInputMode.typed
        else "Onboarding brain dump (spoken)"
    )
    note = f"{label}: {transcript}"
    return f"{existing}\n\n{note}" if existing else note


def _pipeline_response(
    status: BrainDumpStatus,
    transcript: str | None,
    input_mode: BrainDumpInputMode,
) -> FinalizeResponse:
    return FinalizeResponse(
        status=status,
        input_mode=input_mode,
        transcript_preview=(transcript or "")[:TRANSCRIPT_PREVIEW_CHARS] or None,
        transcript_words=(
            quality.count_words(transcript) if transcript is not None else None
        ),
    )


def _audio_filename(recording_id: str, mime_type: str | None) -> str:
    extension = AUDIO_FILE_EXTENSIONS.get(mime_type or "", "webm")
    return f"{RECORDING_FILENAME_PREFIX}{recording_id}.{extension}"


async def get_intro_card(user_id: str) -> IntroCardResponse:
    """The copilot home's greeting content.

    Path B covers every case where there is nothing to reflect back — the
    user skipped, or the pipeline failed and we have no transcript. A
    greeting that invites them to record is honest in both; one that
    claims to have heard them would not be.
    """
    dump = await db.get_dump(user_id)
    if dump is not None and dump.greetingSeen:
        # Content deliberately withheld: the client caches "done" and the
        # greeting must never reappear once the first message is sent.
        return IntroCardResponse(path="A", greeting="", greeting_done=True)

    if dump is not None and _greeting_still_writing(dump):
        # The background half of the pipeline is still writing the
        # greeting. The client holds its loader and polls at 1.5s —
        # serving the generic fallback to a brand-new user would waste
        # the personalised one that is seconds away. Answered before the
        # session lookup below so that poll does not re-run it every
        # cycle: someone whose dump is mid-pipeline just recorded it.
        return IntroCardResponse(
            path="A",
            greeting="",
            greeting_pending=True,
            team_pending=True,
        )

    if await _retire_greeting_if_chatted(user_id):
        return IntroCardResponse(path="A", greeting="", greeting_done=True)

    team, team_pending = await team_for_dump(user_id, dump)
    if dump is None or nothing_to_reflect(dump):
        return IntroCardResponse(
            path="B",
            greeting=prompts.PATH_B_GREETING,
            prompts=intro.fallback_prompts(),
            team=team,
            team_pending=team_pending,
        )

    greeting = (dump.greeting or "").strip()
    if not greeting:
        # Completed before the greeting column existed, or generation
        # terminally failed after the transcript landed.
        greeting, _ = intro.fallback_intro(dump.transcript or "")
    return IntroCardResponse(
        path="A",
        greeting=greeting,
        prompts=_stored_prompts(dump.suggestedPrompts),
        transcript=dump.transcript,
        team=team,
        team_pending=team_pending,
    )


def nothing_to_reflect(dump: OnboardingBrainDump) -> bool:
    """Whether ``dump`` holds anything worth greeting the user about."""
    return (
        dump.inputMode == BrainDumpInputMode.skipped
        or not (dump.transcript or "").strip()
        # A quality-rejected dump keeps its transcript on the row for
        # recovery, but that text is by definition not worth reflecting
        # back — treating it as Path A would greet the user with a
        # fallback built from the very content the gate refused.
        or dump.errorCode in quality.QUALITY_ERROR_CODES
    )


def _greeting_still_writing(dump: OnboardingBrainDump) -> bool:
    """Whether a Path A greeting for ``dump`` is on its way.

    A terminal status means no more is coming, whatever the column holds.
    """
    if nothing_to_reflect(dump):
        return False
    return not (dump.greeting or "").strip() and dump.status not in (
        BrainDumpStatus.completed,
        BrainDumpStatus.failed,
    )


async def _retire_greeting_if_chatted(user_id: str) -> bool:
    """Whether this user already has a chat session, greeting retired if so.

    ``greetingSeen`` only covers users whose first message went through
    the copilot home while the flag was on — an existing account, a
    session started from an expert page or a shared link, or a first send
    whose completion call failed all leave it false, and the greeting
    would then greet a user mid-conversation as brand new. One session is
    enough to say they are past this, which is why this asks for presence
    rather than a count.

    A failure here must not cost a genuinely new user their greeting, so
    it answers "no" and the rest of the checks decide.
    """
    try:
        # The interview is what the greeting is written from, so it cannot be
        # the session that retires it.
        if not await user_has_any_session(
            user_id, exclude_kinds=(ONBOARDING_INTERVIEW_KIND,)
        ):
            return False
    except Exception as e:
        logger.warning("Brain dump greeting: session lookup failed: %s", e)
        return False
    try:
        # Bookkeeping behind a verdict that already stands: a failed write
        # costs another count on the next load, not the answer — and must
        # not 500 the card it was about to retire.
        await db.mark_greeting_seen(user_id)
    except Exception as e:
        logger.warning("Brain dump greeting: seen flag not recorded: %s", e)
    return True


def _stored_prompts(raw: object) -> list[SuggestedPrompt]:
    """Rehydrate the stored prompt list, dropping anything malformed.

    A row written by an older build (or a hand-edited one) must degrade
    to the generic set rather than 500 the copilot home.
    """
    if not isinstance(raw, list):
        return intro.fallback_prompts()
    parsed = [
        SuggestedPrompt(
            title=item["title"],
            prompt=item["prompt"],
            icon=(
                item["icon"]
                if item.get("icon") in intro.PROMPT_ICONS
                else intro.DEFAULT_PROMPT_ICON
            ),
            expert_template_id=_optional_text(item.get("expert_template_id")),
            why=intro.parse_why(item.get("why")),
            expert_name=_optional_text(item.get("expert_name")),
        )
        for item in raw
        if isinstance(item, dict)
        and isinstance(item.get("title"), str)
        and isinstance(item.get("prompt"), str)
    ]
    return parsed or intro.fallback_prompts()


def _optional_text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


async def mark_greeting_done(user_id: str) -> None:
    """Record that the user has completed the greeting (sent a message).

    Upserts so the flag also sticks for users who never produced a dump
    row — the greeting content, when any exists, is kept forever.
    """
    await db.mark_greeting_seen(user_id)
