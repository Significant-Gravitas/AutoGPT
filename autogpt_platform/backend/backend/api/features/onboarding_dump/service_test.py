"""Pipeline-level tests for the brain-dump service.

These call the service functions directly so the guarantees that matter
(the audio survives a failed transcription, the *complete* transcript is
what reaches the database and the understanding) can be asserted on the
stored row rather than inferred from a response body.
"""

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock

import pytest
from fastapi import BackgroundTasks, HTTPException
from prisma import Json
from prisma.enums import BrainDumpInputMode, BrainDumpStatus
from prisma.models import OnboardingBrainDump, UserOnboarding
from pytest_mock import MockerFixture

from backend.api.features.experts.models import Expert
from backend.api.features.onboarding_dump import (
    db,
    interview,
    intro,
    plan_context,
    prompts,
    quality,
    service,
    transcription,
)
from backend.api.features.onboarding_dump.models import (
    INTERVIEW_RECORDING_PREFIX,
    ExpertRecommendations,
    RecommendedExpert,
    SuggestedPrompt,
)
from backend.api.features.onboarding_dump.plan_context import (
    read_plan_context as real_read_plan_context,
)
from backend.copilot.model import ONBOARDING_INTERVIEW_KIND
from backend.data.understanding import BusinessUnderstanding, BusinessUnderstandingInput

USER_ID = "user-1"
RECORDING_ID = "rec-1"
TRANSCRIPT = "I run a bakery and want the weekly order emails handled."
AUDIO_PATH = "brain-dumps/rec-1.webm"
LONG_TRANSCRIPT = "the bakery ships pastries every friday morning " * 400
# Bounds waits that time out only when the code is broken; a loaded CI runner
# can stall a passing run for seconds.
_HANG_SECONDS = 30

# The columns a new take clears, taken from the module under test so this
# fake cannot drift from it. A real read returns ``suggestedPrompts`` as a
# plain list rather than the ``Json`` wrapper used to write it.
_NEW_TAKE_COLUMNS: dict[str, Any] = {
    **db._TAKE_OWNED_RESET,
    "suggestedPrompts": [],
    "recommendedProviders": None,
    "recommendedExperts": None,
    "errorCode": None,
    "errorReason": None,
    "updatedAt": datetime(2026, 10, 1, tzinfo=UTC),
}

DETERMINISTIC = quality.QualityRejection(
    error_code=quality.NO_USABLE_SPEECH, reason="deterministic"
)
JUDGED_UNUSABLE = quality.QualityRejection(
    error_code=quality.INSUFFICIENT_CONTENT, reason="judge_unusable"
)


class DumpStore:
    """In-memory stand-in for the one-row-per-user brain dump table."""

    def __init__(self) -> None:
        self.row: OnboardingBrainDump | None = None
        self.statuses: list[BrainDumpStatus] = []
        self.transcripts: list[str | None] = []
        self.greeting_seen_writes = 0

    async def get_dump(self, user_id: str) -> OnboardingBrainDump | None:
        return self.row

    async def owns_dump(
        self, user_id: str, recording_id: str, transcript: str | None = None
    ) -> bool:
        """Mirrors the real read: a take given up for a newer one owns
        nothing, though it is still on the row, and nor does a job of words
        the take no longer holds."""
        return (
            self.row is not None
            and self.row.recordingId == recording_id
            and (transcript is None or self.row.transcript == transcript)
            and not (
                self.row.status == BrainDumpStatus.failed
                and self.row.errorCode == db.SUPERSEDED_TAKE
            )
        )

    async def start_dump(
        self,
        user_id: str,
        recording_id: str,
        input_mode: BrainDumpInputMode,
        *,
        call_take: bool = False,
    ) -> OnboardingBrainDump:
        # Mirrors the real `start_dump`: a take already moving through
        # the pipeline is returned untouched, so a replayed part 0 or a
        # repeated finalize cannot reset it, and a take that is no uploaded
        # recording (typed, skipped, or a call's) cannot displace one still
        # being processed, unless that one is a skipped take.
        processing = (
            BrainDumpStatus.recording_uploaded,
            BrainDumpStatus.transcribing,
            BrainDumpStatus.transcribed,
            BrainDumpStatus.extracting,
        )
        if self.row is not None and (
            (
                self.row.recordingId == recording_id
                and self.row.status in (*processing, BrainDumpStatus.completed)
            )
            or (
                (input_mode != BrainDumpInputMode.voice or call_take)
                and self.row.status in processing
                and self.row.inputMode != BrainDumpInputMode.skipped
                and not db.call_take_displaces(
                    recording_id, self.row.recordingId, call_take=call_take
                )
            )
        ):
            return self.row
        if self.row is not None and self.row.recordingId == recording_id:
            # A retry of the same take: it keeps everything it has already
            # produced, exactly as the real claim does.
            self.row.status = BrainDumpStatus.recording_uploaded
            self.row.inputMode = input_mode
            self.row.errorCode = None
            self.row.errorReason = None
        else:
            # model_construct skips defaults, so every column the code
            # under test reads has to be seeded explicitly — otherwise a
            # plain attribute access raises instead of returning the DB
            # default. A different take starts from the cleared set.
            self.row = OnboardingBrainDump.model_construct(
                userId=user_id,
                recordingId=recording_id,
                status=BrainDumpStatus.recording_uploaded,
                inputMode=input_mode,
                **_NEW_TAKE_COLUMNS,
            )
        self.statuses.append(BrainDumpStatus.recording_uploaded)
        return self.row

    async def update_dump(self, user_id: str, recording_id: str, **fields: Any) -> bool:
        # Mirrors the scoped UPDATE: a write from a take the row has
        # already moved past hits nothing.
        if self.row is None or self.row.recordingId != recording_id:
            return False
        for name, value in fields.items():
            setattr(self.row, name, value.data if isinstance(value, Json) else value)
        self.row.updatedAt += timedelta(milliseconds=1)
        status = fields.get("status")
        if status is not None:
            self.statuses.append(status)
        if "transcript" in fields:
            self.transcripts.append(fields["transcript"])
        return True

    async def update_take_words(
        self, user_id: str, recording_id: str, transcript: str, **fields: Any
    ) -> bool:
        """Mirrors the guarded UPDATE: words the take no longer holds miss."""
        if self.row is None or self.row.transcript != transcript:
            return False
        return await self.update_dump(user_id, recording_id, **fields)

    async def store_greeting(
        self, user_id: str, recording_id: str, greeting: str, prompts: list[Any]
    ) -> bool:
        """Mirrors the real write: the tasks go in only while the take has none."""
        if self.row is None or self.row.recordingId != recording_id:
            return False
        fields: dict[str, Any] = {"greeting": greeting, "errorCode": None}
        if not self.row.suggestedPrompts:
            fields["suggestedPrompts"] = prompts
        return await self.update_dump(user_id, recording_id, **fields)

    async def replace_team(
        self, user_id: str, recording_id: str, read_at: datetime, team: Any
    ) -> bool:
        """Mirrors the conditional write: a changed or superseded row is missed."""
        if (
            self.row is None
            or self.row.recordingId != recording_id
            or self.row.updatedAt != read_at
        ):
            return False
        self.row.recommendedExperts = team
        self.row.updatedAt += timedelta(milliseconds=1)
        return True

    async def claim_transition(
        self,
        user_id: str,
        recording_id: str,
        *,
        expected: BrainDumpStatus,
        new: BrainDumpStatus,
        **fields: Any,
    ) -> bool:
        """Mirrors the conditional UPDATE: only matching rows transition."""
        if (
            self.row is None
            or self.row.recordingId != recording_id
            or self.row.status != expected
        ):
            return False
        await self.update_dump(user_id, recording_id, status=new, **fields)
        return True

    async def mark_failed(
        self,
        user_id: str,
        recording_id: str,
        error_code: str,
        reason: str | None = None,
    ) -> None:
        await self.update_dump(
            user_id,
            recording_id,
            status=BrainDumpStatus.failed,
            errorCode=error_code,
            errorReason=reason,
        )

    async def mark_greeting_seen(self, user_id: str) -> None:
        if self.row is not None:
            self.row.greetingSeen = True
        self.greeting_seen_writes += 1

    async def replace_plan(
        self,
        user_id: str,
        recording_id: str,
        read_at: datetime,
        prompts: list[Any],
        team: dict[str, Any],
    ) -> bool:
        """Mirrors the conditional write: a changed or superseded row is missed."""
        if (
            self.row is None
            or self.row.recordingId != recording_id
            or self.row.updatedAt != read_at
        ):
            return False
        self.row.suggestedPrompts = prompts
        self.row.recommendedExperts = team
        self.row.updatedAt += timedelta(milliseconds=1)
        return True


@pytest.fixture(autouse=True)
def reply_kind(mocker: MockerFixture) -> AsyncMock:
    """Jev's pick of Otto's line on a not-enough reject: none by default."""
    return mocker.patch.object(
        service.otto_reply, "pick_reply_kind", new=AsyncMock(return_value=None)
    )


@pytest.fixture(autouse=True)
def personalization_admission(mocker: MockerFixture) -> AsyncMock:
    return mocker.patch.object(
        service, "enforce_personalization_budget", new=AsyncMock()
    )


@pytest.fixture(autouse=True)
def dumps(mocker: MockerFixture) -> DumpStore:
    store = DumpStore()
    module = "backend.api.features.onboarding_dump.db"
    mocker.patch(f"{module}.get_dump", new=store.get_dump)
    mocker.patch(f"{module}.owns_dump", new=store.owns_dump)
    mocker.patch(f"{module}.start_dump", new=store.start_dump)
    mocker.patch(f"{module}.update_dump", new=store.update_dump)
    mocker.patch(f"{module}.update_take_words", new=store.update_take_words)
    mocker.patch(f"{module}.mark_failed", new=store.mark_failed)
    mocker.patch(f"{module}.claim_transition", new=store.claim_transition)
    mocker.patch(f"{module}.mark_greeting_seen", new=store.mark_greeting_seen)
    mocker.patch(f"{module}.replace_plan", new=store.replace_plan)
    mocker.patch(f"{module}.store_greeting", new=store.store_greeting)
    mocker.patch(f"{module}.replace_team", new=store.replace_team)
    return store


@pytest.fixture(autouse=True)
def storage_mocks(mocker: MockerFixture) -> dict[str, AsyncMock]:
    module = "backend.api.features.onboarding_dump.storage"
    mocks = {
        "assemble_parts": AsyncMock(return_value=b"opus-audio-bytes"),
        "store_audio": AsyncMock(return_value=AUDIO_PATH),
        "discard_parts": AsyncMock(),
        "delete_audio": AsyncMock(),
    }
    for name, mock in mocks.items():
        mocker.patch(f"{module}.{name}", new=mock)
    return mocks


@pytest.fixture(autouse=True)
def transcribe(mocker: MockerFixture) -> AsyncMock:
    mock = AsyncMock(
        return_value=transcription.TranscriptionResult(
            text=TRANSCRIPT, language="en", model="gpt-4o-transcribe"
        )
    )
    mocker.patch(
        "backend.api.features.onboarding_dump.transcription.transcribe", new=mock
    )
    return mock


@pytest.fixture(autouse=True)
def extraction(mocker: MockerFixture) -> dict[str, AsyncMock]:
    module = "backend.api.features.onboarding_dump.service"
    mocks = {
        "scan_content_safe": AsyncMock(),
        "get_business_understanding": AsyncMock(return_value=None),
        "extract_business_understanding": AsyncMock(
            return_value=BusinessUnderstandingInput.model_construct()
        ),
        "upsert_business_understanding": AsyncMock(),
    }
    for name, mock in mocks.items():
        mocker.patch(f"{module}.{name}", new=mock)
    return mocks


@pytest.fixture(autouse=True)
def onboarding(mocker: MockerFixture) -> AsyncMock:
    """No saved wizard answers, so the understanding answers for the role."""
    mock = AsyncMock(
        return_value=UserOnboarding.model_construct(userId=USER_ID, wizardProgress=None)
    )
    mocker.patch.object(service, "get_user_onboarding", new=mock)
    return mock


@pytest.fixture(autouse=True)
def quality_gate(mocker: MockerFixture) -> AsyncMock:
    """The quality gate passes by default so pipeline tests stay about the
    pipeline; rejection tests flip the return value."""
    mock = AsyncMock(return_value=None)
    mocker.patch(
        "backend.api.features.onboarding_dump.quality.check_transcript_quality",
        new=mock,
    )
    return mock


async def start_voice_take(dumps: DumpStore) -> None:
    await dumps.start_dump(USER_ID, RECORDING_ID, BrainDumpInputMode.voice)


async def finalize_voice(duration_secs: float = 12.0, mime_type: str | None = None):
    """Run finalize plus its background half (extraction + greeting),
    the way starlette does after the response is sent."""
    background = BackgroundTasks()
    response = await service.finalize_voice_dump(
        USER_ID, RECORDING_ID, duration_secs, mime_type, background
    )
    await background()
    return response


@pytest.mark.asyncio
async def test_transcription_failure_keeps_the_audio_and_records_the_error(
    dumps: DumpStore, transcribe: AsyncMock, storage_mocks: dict[str, AsyncMock]
):
    await start_voice_take(dumps)
    transcribe.side_effect = RuntimeError("provider blew up")

    response = await finalize_voice()

    assert response.status == BrainDumpStatus.failed
    assert response.error_code == "transcription_failed"
    assert dumps.row is not None
    assert dumps.row.status == BrainDumpStatus.failed
    assert dumps.row.errorCode == "transcription_failed"
    # The zero-lost-recordings guarantee: the audio is still addressable,
    # until the retention sweep's 48 hours are up.
    assert dumps.row.audioPath == AUDIO_PATH
    storage_mocks["delete_audio"].assert_not_awaited()


@pytest.mark.asyncio
async def test_a_transcribed_take_deletes_its_recording_and_keeps_the_transcript(
    dumps: DumpStore, storage_mocks: dict[str, AsyncMock]
):
    """Only the transcript is kept, so the recording goes the moment the
    transcript is safely stored."""
    await start_voice_take(dumps)

    response = await finalize_voice()

    assert response.status == BrainDumpStatus.transcribed
    storage_mocks["delete_audio"].assert_awaited_once_with(AUDIO_PATH)
    assert dumps.row is not None
    assert dumps.row.audioPath is None
    assert dumps.row.transcript == TRANSCRIPT
    assert dumps.row.status == BrainDumpStatus.completed


@pytest.mark.asyncio
async def test_a_failed_recording_delete_never_fails_the_take(
    dumps: DumpStore,
    storage_mocks: dict[str, AsyncMock],
    caplog: pytest.LogCaptureFixture,
):
    """The retention sweep deletes the file within 48 hours instead."""
    await start_voice_take(dumps)
    storage_mocks["delete_audio"].side_effect = RuntimeError(f"boom {AUDIO_PATH}")

    response = await finalize_voice()

    assert response.status == BrainDumpStatus.transcribed
    assert dumps.row is not None
    assert dumps.row.status == BrainDumpStatus.completed
    assert dumps.row.transcript == TRANSCRIPT
    # The row stops pointing at it either way, so nothing offers it again.
    assert dumps.row.audioPath is None
    [logged] = [
        r.getMessage() for r in caplog.records if "not deleted" in r.getMessage()
    ]
    assert AUDIO_PATH not in logged
    assert USER_ID not in logged


@pytest.mark.asyncio
async def test_a_retried_take_deletes_the_copy_its_failed_attempt_stored(
    dumps: DumpStore, transcribe: AsyncMock, storage_mocks: dict[str, AsyncMock]
):
    """The retry re-uploads the take from the browser and stores it again,
    so once it is transcribed the failed attempt's copy has to go too."""
    await start_voice_take(dumps)
    transcribe.side_effect = RuntimeError("provider blew up")
    await finalize_voice()
    await start_voice_take(dumps)
    transcribe.side_effect = None
    retry_path = "brain-dumps/rec-1-retry.webm"
    storage_mocks["store_audio"].return_value = retry_path

    response = await finalize_voice()

    assert response.status == BrainDumpStatus.transcribed
    deleted = {c.args[0] for c in storage_mocks["delete_audio"].await_args_list}
    assert deleted == {AUDIO_PATH, retry_path}
    assert dumps.row is not None and dumps.row.audioPath is None


@pytest.mark.asyncio
async def test_missing_stt_provider_is_reported_as_unavailable(
    dumps: DumpStore, transcribe: AsyncMock
):
    await start_voice_take(dumps)
    transcribe.side_effect = service.transcription.TranscriptionUnavailableError(
        "no key"
    )

    response = await finalize_voice()

    assert response.error_code == "transcription_unavailable"
    assert dumps.row is not None
    assert dumps.row.errorCode == "transcription_unavailable"
    assert dumps.row.audioPath == AUDIO_PATH


@pytest.mark.asyncio
async def test_audio_storage_failure_is_retryable(
    dumps: DumpStore,
    storage_mocks: dict[str, AsyncMock],
    transcribe: AsyncMock,
):
    await start_voice_take(dumps)
    storage_mocks["store_audio"].side_effect = RuntimeError("storage unavailable")

    response = await finalize_voice()

    assert response.status == BrainDumpStatus.failed
    assert response.error_code == "storage_failed"
    assert dumps.row is not None
    assert dumps.row.status == BrainDumpStatus.failed
    assert dumps.row.errorCode == "storage_failed"
    storage_mocks["discard_parts"].assert_not_awaited()
    transcribe.assert_not_awaited()


@pytest.mark.asyncio
async def test_transcript_lands_in_the_business_understanding(
    dumps: DumpStore, extraction: dict[str, AsyncMock]
):
    await start_voice_take(dumps)

    await finalize_voice(mime_type="audio/webm")

    upsert = extraction["upsert_business_understanding"]
    upsert.assert_awaited_once()
    user_id, understanding = upsert.await_args.args
    assert user_id == USER_ID
    assert isinstance(understanding, BusinessUnderstandingInput)
    assert understanding.additional_notes == (
        f"Onboarding brain dump (spoken): {TRANSCRIPT}"
    )


@pytest.mark.asyncio
async def test_typed_dump_is_labelled_as_typed_in_the_understanding(
    extraction: dict[str, AsyncMock],
):
    background = BackgroundTasks()
    await service.finalize_typed_dump(
        USER_ID, RECORDING_ID, "I run a bakery.", background
    )
    await background()

    _, understanding = extraction["upsert_business_understanding"].await_args.args
    assert understanding.additional_notes == (
        "Onboarding brain dump (typed): I run a bakery."
    )


@pytest.mark.asyncio
async def test_repeating_a_typed_finalize_does_not_restart_the_pipeline(
    dumps: DumpStore, extraction: dict[str, AsyncMock]
):
    """A second submit of the same typed take is a no-op.

    Without the guard the row was re-claimed — dropping an in-flight
    extraction back to ``recording_uploaded`` — and a second pair of
    background jobs was queued on top of the running ones.
    """
    first = BackgroundTasks()
    await service.finalize_typed_dump(USER_ID, RECORDING_ID, "I run a bakery.", first)
    await first()
    statuses_after_first = list(dumps.statuses)

    second = BackgroundTasks()
    response = await service.finalize_typed_dump(
        USER_ID, RECORDING_ID, "I run a bakery.", second
    )

    assert response.status == BrainDumpStatus.completed
    assert dumps.statuses == statuses_after_first
    assert BrainDumpStatus.recording_uploaded not in statuses_after_first[1:]
    # Nothing queued the second time round.
    assert second.tasks == []
    assert extraction["upsert_business_understanding"].await_count == 1


@pytest.mark.asyncio
async def test_a_typed_take_after_a_completed_one_replaces_it(
    dumps: DumpStore,
):
    """Back from Hire, then typing again, is a re-take, not a stale request."""
    first_tasks = BackgroundTasks()
    await service.finalize_typed_dump(
        USER_ID, "rec-first", "This is the first transcript.", first_tasks
    )
    await first_tasks()
    retake_tasks = BackgroundTasks()

    response = await service.finalize_typed_dump(
        USER_ID, "rec-retake", "This is what I meant to say.", retake_tasks
    )

    assert response.status == BrainDumpStatus.transcribed
    assert dumps.row is not None
    assert dumps.row.recordingId == "rec-retake"
    assert dumps.row.transcript == "This is what I meant to say."
    assert len(retake_tasks.tasks) == 1


@pytest.mark.asyncio
async def test_typed_finalize_cannot_replace_an_uploaded_voice_take(
    dumps: DumpStore,
):
    await start_voice_take(dumps)
    tasks = BackgroundTasks()

    response = await service.finalize_typed_dump(
        USER_ID, "rec-typed", "Typed text arrived from another tab.", tasks
    )

    assert response.status == BrainDumpStatus.failed
    assert response.error_code == "superseded"
    assert dumps.row is not None
    assert dumps.row.recordingId == RECORDING_ID
    assert dumps.row.status == BrainDumpStatus.recording_uploaded
    assert dumps.row.inputMode == BrainDumpInputMode.voice
    assert tasks.tasks == []


@pytest.mark.asyncio
async def test_typed_finalize_does_not_relabel_voice_transcription(
    dumps: DumpStore,
):
    await start_voice_take(dumps)
    await dumps.update_dump(USER_ID, RECORDING_ID, status=BrainDumpStatus.transcribing)
    tasks = BackgroundTasks()

    response = await service.finalize_typed_dump(
        USER_ID, RECORDING_ID, "Typed text arrived late.", tasks
    )

    assert response.status == BrainDumpStatus.transcribing
    assert response.input_mode == BrainDumpInputMode.voice
    assert dumps.row is not None
    assert dumps.row.inputMode == BrainDumpInputMode.voice
    assert tasks.tasks == []


def release_both_past_the_guard(mocker: MockerFixture, dumps: "DumpStore"):
    """Hold the first two `get_dump` calls until both have happened.

    Without this the coroutines never interleave — none of the fakes
    suspend, so `asyncio.gather` just runs one to completion and then the
    other, and the race under test never occurs.
    """
    barrier = asyncio.Barrier(2)
    inner = dumps.get_dump
    arrivals = 0

    async def gated(user_id: str):
        nonlocal arrivals
        arrivals += 1
        row = await inner(user_id)
        # Snapshot first, *then* wait. The read is what races: both
        # callers must come away holding the status as it was before
        # either of them acted. The store mutates its single row in
        # place, so without the copy the loser would silently observe
        # the winner's later writes and the race would vanish.
        snapshot = row.model_copy() if row is not None else None
        if arrivals <= 2:
            await barrier.wait()
        return snapshot

    mocker.patch("backend.api.features.onboarding_dump.db.get_dump", new=gated)


@pytest.mark.asyncio
async def test_two_concurrent_voice_finalizes_only_process_the_take_once(
    mocker: MockerFixture,
    dumps: DumpStore,
    storage_mocks: dict[str, AsyncMock],
    transcribe: AsyncMock,
    personalization_admission: AsyncMock,
):
    """Only the caller that wins the atomic claim does the work.

    Both requests read the guard while the status is still
    `recording_uploaded`, so both pass it. Without the conditional UPDATE
    both then assembled, stored and transcribed the same recording.
    """
    await start_voice_take(dumps)
    release_both_past_the_guard(mocker, dumps)

    await asyncio.gather(
        service.finalize_voice_dump(
            USER_ID, RECORDING_ID, 12.0, None, BackgroundTasks()
        ),
        service.finalize_voice_dump(
            USER_ID, RECORDING_ID, 12.0, None, BackgroundTasks()
        ),
    )

    transcribe.assert_awaited_once()
    storage_mocks["store_audio"].assert_awaited_once()
    personalization_admission.assert_awaited_once_with(USER_ID)


@pytest.mark.parametrize("held", ["assembling", "transcribing"])
@pytest.mark.asyncio
async def test_a_finalize_retry_leaves_replayed_parts_to_the_running_finalize(
    dumps: DumpStore,
    storage_mocks: dict[str, AsyncMock],
    transcribe: AsyncMock,
    held: str,
):
    """``transcribing`` covers assembly as well as transcription, so a retry that
    reads it drops nothing, and the running finalize drops the parts once done."""
    await start_voice_take(dumps)
    paused = storage_mocks["assemble_parts"] if held == "assembling" else transcribe
    reached, resume = asyncio.Event(), asyncio.Event()
    result = paused.return_value

    async def hold(*_: Any) -> Any:
        reached.set()
        await resume.wait()
        return result

    paused.side_effect = hold
    first = asyncio.create_task(finalize_voice())
    try:
        await asyncio.wait_for(reached.wait(), timeout=5)
        dropped = storage_mocks["discard_parts"].await_count
        retry = await asyncio.wait_for(
            service.finalize_voice_dump(
                USER_ID, RECORDING_ID, 12.0, None, BackgroundTasks()
            ),
            timeout=60,
        )
        assert storage_mocks["discard_parts"].await_count == dropped
    finally:
        # Cancelled if it never reached the hold, where releasing it would not.
        if not reached.is_set():
            first.cancel()
        resume.set()
        await asyncio.wait({first}, timeout=60)

    first.result()
    assert retry.status == BrainDumpStatus.transcribing
    assert storage_mocks["discard_parts"].await_count > dropped


@pytest.mark.asyncio
async def test_a_failed_cleanup_after_the_transcript_still_runs_the_pipeline(
    dumps: DumpStore, storage_mocks: dict[str, AsyncMock]
):
    """The transcript is stored by then, and a retry would only report it."""
    await start_voice_take(dumps)
    storage_mocks["discard_parts"].side_effect = [None, ConnectionError("redis")]

    response = await finalize_voice()

    assert response.status == BrainDumpStatus.transcribed
    assert dumps.row is not None
    assert dumps.row.status == BrainDumpStatus.completed


@pytest.mark.asyncio
async def test_two_concurrent_typed_finalizes_only_queue_one_pipeline(
    mocker: MockerFixture,
    dumps: DumpStore,
    extraction: dict[str, AsyncMock],
    personalization_admission: AsyncMock,
):
    await dumps.start_dump(USER_ID, RECORDING_ID, BrainDumpInputMode.typed)
    release_both_past_the_guard(mocker, dumps)
    first_tasks = BackgroundTasks()
    second_tasks = BackgroundTasks()

    await asyncio.gather(
        service.finalize_typed_dump(
            USER_ID, RECORDING_ID, "I run a bakery.", first_tasks
        ),
        service.finalize_typed_dump(
            USER_ID, RECORDING_ID, "I run a bakery.", second_tasks
        ),
    )
    await first_tasks()
    await second_tasks()

    # One winner queues the extraction/greeting pair; the loser queues
    # nothing, so the understanding is written exactly once.
    assert extraction["upsert_business_understanding"].await_count == 1
    personalization_admission.assert_awaited_once_with(USER_ID)


@pytest.mark.asyncio
async def test_a_typed_finalize_that_loses_the_claim_queues_nothing(
    mocker: MockerFixture, dumps: DumpStore, extraction: dict[str, AsyncMock]
):
    """Losing the claim must not fall through to the background jobs.

    The earlier version returned early only when the row still belonged
    to this take; any other losing case carried on and queued a second
    extraction and greeting on top of the winner's.
    """
    await dumps.start_dump(USER_ID, RECORDING_ID, BrainDumpInputMode.typed)
    mocker.patch(
        "backend.api.features.onboarding_dump.db.claim_transition",
        new=AsyncMock(return_value=False),
    )
    tasks = BackgroundTasks()

    response = await service.finalize_typed_dump(
        USER_ID, RECORDING_ID, "I run a bakery.", tasks
    )

    assert tasks.tasks == []
    assert response.input_mode == BrainDumpInputMode.typed
    await tasks()
    extraction["upsert_business_understanding"].assert_not_awaited()


@pytest.mark.asyncio
async def test_a_voice_finalize_that_loses_the_claim_does_no_work(
    mocker: MockerFixture,
    dumps: DumpStore,
    storage_mocks: dict[str, AsyncMock],
    transcribe: AsyncMock,
):
    await start_voice_take(dumps)
    mocker.patch(
        "backend.api.features.onboarding_dump.db.claim_transition",
        new=AsyncMock(return_value=False),
    )

    await service.finalize_voice_dump(
        USER_ID, RECORDING_ID, 12.0, None, BackgroundTasks()
    )

    storage_mocks["assemble_parts"].assert_not_awaited()
    storage_mocks["store_audio"].assert_not_awaited()
    transcribe.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_voice_finalize_for_a_superseded_take_reports_its_own_take(
    dumps: DumpStore, storage_mocks: dict[str, AsyncMock], transcribe: AsyncMock
):
    """A second tab's take owns the row — say so, don't mirror it.

    There is one row per user, so a newer recording overwrites the older
    one. The losing finalize used to return whatever status it found,
    which is the *other* take's progress dressed up as this one: the old
    tab would narrate a recording it never made, and could be walked
    through to a greeting built from audio the user recorded elsewhere.
    """
    await start_voice_take(dumps)
    # Second tab starts its own take; the row is now theirs.
    await dumps.start_dump(USER_ID, "rec-2", BrainDumpInputMode.voice)

    response = await service.finalize_voice_dump(
        USER_ID, RECORDING_ID, 12.0, None, BackgroundTasks()
    )

    assert response.status == BrainDumpStatus.failed
    assert response.error_code == "superseded"
    # The live take must come through untouched — no status write, and
    # none of the pipeline run against the wrong recording.
    assert dumps.row is not None
    assert dumps.row.recordingId == "rec-2"
    assert dumps.row.status == BrainDumpStatus.recording_uploaded
    storage_mocks["assemble_parts"].assert_not_awaited()
    transcribe.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_take_superseded_mid_transcription_never_writes_to_the_new_row(
    dumps: DumpStore, transcribe: AsyncMock, storage_mocks: dict[str, AsyncMock]
):
    """The old take loses the row the moment a second tab claims it.

    Transcription can run for minutes. Scoped on ``userId`` alone, every
    write after the claim — transcript, status, greeting, failure code —
    landed on whatever take held the row by the time it finished. The new
    recording then looked already-transcribed to the idempotency guard
    and was never transcribed at all.
    """
    await start_voice_take(dumps)

    async def supersede(*args: Any, **kwargs: Any):
        await dumps.start_dump(USER_ID, "rec-2", BrainDumpInputMode.voice)
        return transcription.TranscriptionResult(
            text=TRANSCRIPT, language="en", model="gpt-4o-transcribe"
        )

    transcribe.side_effect = supersede

    await finalize_voice()

    assert dumps.row is not None
    assert dumps.row.recordingId == "rec-2"
    assert dumps.row.transcript is None
    assert dumps.row.greeting is None
    assert dumps.row.status == BrainDumpStatus.recording_uploaded
    # Its transcript was never saved, so its recording is left for the
    # retention sweep rather than deleted on the strength of a lost write.
    storage_mocks["delete_audio"].assert_not_awaited()


@pytest.mark.asyncio
async def test_a_superseded_take_never_writes_to_the_shared_understanding(
    dumps: DumpStore, extraction: dict[str, AsyncMock]
):
    """The background half has to stop, not just fail to write its row.

    Row writes carry a ``recordingId`` guard so they no-op once a second
    tab owns the row, but the business understanding is shared user
    context with no take on it. An abandoned take that kept going folded
    its transcript into the context the live take is about to write.
    """
    await start_voice_take(dumps)
    background = BackgroundTasks()
    await service.finalize_voice_dump(USER_ID, RECORDING_ID, 12.0, None, background)
    # A second tab claims the row between the response and the background
    # half that starlette runs after it.
    await dumps.start_dump(USER_ID, "rec-2", BrainDumpInputMode.voice)

    await background()

    extraction["upsert_business_understanding"].assert_not_awaited()
    assert dumps.row is not None
    assert dumps.row.recordingId == "rec-2"
    assert dumps.row.status == BrainDumpStatus.recording_uploaded


@pytest.mark.asyncio
async def test_a_take_superseded_during_extraction_stops_before_the_understanding(
    dumps: DumpStore, extraction: dict[str, AsyncMock]
):
    """Ownership is re-checked next to the understanding write.

    Extraction is an LLM call, so passing the claim before it says
    nothing about who owns the row after it.
    """
    await start_voice_take(dumps)

    async def supersede(*args: Any, **kwargs: Any) -> BusinessUnderstandingInput:
        await dumps.start_dump(USER_ID, "rec-2", BrainDumpInputMode.voice)
        return BusinessUnderstandingInput.model_construct()

    extraction["extract_business_understanding"].side_effect = supersede

    await finalize_voice()

    extraction["upsert_business_understanding"].assert_not_awaited()


@pytest.mark.asyncio
async def test_a_new_take_never_serves_the_previous_takes_answers(dumps: DumpStore):
    """One row per user, so a new take inherits the last one's columns.

    Left there, the user re-records, gets nowhere, and the copilot greets
    them with the greeting and transcript of a take they replaced —
    while ``/recording`` hands back its audio.
    """
    await start_voice_take(dumps)
    await finalize_voice()
    await dumps.update_dump(USER_ID, RECORDING_ID, greetingSeen=True)
    assert dumps.row is not None and dumps.row.greeting

    # They record again and never finish this one.
    await dumps.start_dump(USER_ID, "rec-2", BrainDumpInputMode.voice)

    card = await service.get_intro_card(USER_ID)
    providers = await service.get_recommended_providers(USER_ID)

    assert dumps.row.transcript is None
    assert dumps.row.greeting is None
    assert dumps.row.audioPath is None
    assert card.path == "B"
    assert card.greeting == prompts.PATH_B_GREETING
    assert card.transcript is None
    assert card.greeting_done is False
    assert providers.ready is True
    assert providers.providers == []


@pytest.mark.asyncio
async def test_a_failed_new_take_gets_an_answer_rather_than_an_endless_wait(
    dumps: DumpStore, transcribe: AsyncMock
):
    """Claiming a new take clears ``greetingSeen``, so the intro is live again.

    That is right while a new greeting is on its way, and it must not
    strand a user whose new take dies: an empty Path A tells the client
    to keep polling, so a failed take has to resolve to Path B instead.
    """
    await start_voice_take(dumps)
    await finalize_voice()
    await dumps.update_dump(USER_ID, RECORDING_ID, greetingSeen=True)

    await dumps.start_dump(USER_ID, "rec-2", BrainDumpInputMode.voice)
    transcribe.side_effect = RuntimeError("provider blew up")
    background = BackgroundTasks()
    await service.finalize_voice_dump(USER_ID, "rec-2", 12.0, None, background)
    await background()

    card = await service.get_intro_card(USER_ID)

    assert dumps.row is not None
    assert dumps.row.status == BrainDumpStatus.failed
    assert card.path == "B"
    assert card.greeting == prompts.PATH_B_GREETING


@pytest.mark.asyncio
async def test_finalizing_a_take_that_never_uploaded_writes_no_row(
    dumps: DumpStore, storage_mocks: dict[str, AsyncMock], transcribe: AsyncMock
):
    """Finalize without a single part told the caller, not the database.

    Nothing was ever uploaded, so there is no row to fail — and creating
    one here would let a late finalize resurrect a dump for a user whose
    row was deleted, which ``update_dump`` exists to prevent. The browser
    still holds every part in IndexedDB, so the caller re-uploads on the
    strength of the response alone.
    """
    storage_mocks["assemble_parts"].return_value = b""

    response = await service.finalize_voice_dump(
        USER_ID, RECORDING_ID, 12.0, None, BackgroundTasks()
    )

    assert response.status == BrainDumpStatus.failed
    assert response.error_code == "no_audio_received"
    assert dumps.row is None
    transcribe.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_buffer_with_no_row_is_kept_rather_than_processed_into_nothing(
    dumps: DumpStore, storage_mocks: dict[str, AsyncMock], transcribe: AsyncMock
):
    """Parts but no row is the one shape that could lose a recording.

    Every ``update_dump`` keys on ``userId`` and silently no-ops when
    there is no row, so processing here would store the audio, drop the
    Redis buffer and hand the client a success it can never read back —
    the transcript, the greeting and the status all written nowhere. The
    buffer has to survive so a re-upload (part 0 recreates the row) can
    still recover the take.
    """
    storage_mocks["assemble_parts"].return_value = b"opus-audio-bytes"

    response = await service.finalize_voice_dump(
        USER_ID, RECORDING_ID, 12.0, None, BackgroundTasks()
    )

    assert response.status == BrainDumpStatus.failed
    assert response.error_code == "no_audio_received"
    assert dumps.row is None
    storage_mocks["store_audio"].assert_not_awaited()
    storage_mocks["discard_parts"].assert_not_awaited()
    transcribe.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_failed_extraction_still_preserves_the_transcript(
    dumps: DumpStore, extraction: dict[str, AsyncMock]
):
    await start_voice_take(dumps)
    extraction["extract_business_understanding"].side_effect = RuntimeError("no llm")

    response = await finalize_voice()

    # Finalize answers as soon as the transcript is stored; the failed
    # extraction is absorbed by the background half.
    assert response.status == BrainDumpStatus.transcribed
    assert dumps.row is not None
    assert dumps.row.status == BrainDumpStatus.completed
    _, understanding = extraction["upsert_business_understanding"].await_args.args
    assert TRANSCRIPT in (understanding.additional_notes or "")


@pytest.mark.asyncio
async def test_long_transcript_is_stored_whole(
    dumps: DumpStore, transcribe: AsyncMock, extraction: dict[str, AsyncMock]
):
    await start_voice_take(dumps)
    transcribe.return_value = transcription.TranscriptionResult(
        text=LONG_TRANSCRIPT, language="en", model="gpt-4o-transcribe"
    )

    await finalize_voice(duration_secs=900.0)

    assert dumps.transcripts == [LONG_TRANSCRIPT]
    assert dumps.row is not None
    assert dumps.row.transcript == LONG_TRANSCRIPT
    _, understanding = extraction["upsert_business_understanding"].await_args.args
    assert LONG_TRANSCRIPT in (understanding.additional_notes or "")


@pytest.mark.asyncio
async def test_intro_card_takes_path_a_with_the_stored_greeting(dumps: DumpStore):
    await dumps.start_dump(USER_ID, RECORDING_ID, BrainDumpInputMode.voice)
    await dumps.update_dump(
        USER_ID,
        RECORDING_ID,
        status=BrainDumpStatus.completed,
        transcript=TRANSCRIPT,
        greeting="You mentioned the weekly order emails.",
        suggestedPrompts=[
            {"title": "Handle the weekly order emails", "prompt": "Please handle them."}
        ],
    )

    card = await service.get_intro_card(USER_ID)

    assert card.path == "A"
    assert card.greeting == "You mentioned the weekly order emails."
    assert [p.title for p in card.prompts] == ["Handle the weekly order emails"]
    assert [p.prompt for p in card.prompts] == ["Please handle them."]
    assert card.greeting_done is False
    assert card.transcript == TRANSCRIPT


@pytest.mark.asyncio
async def test_intro_card_is_withheld_from_a_user_who_already_has_a_session(
    dumps: DumpStore, has_session: AsyncMock
):
    has_session.return_value = True
    await dumps.start_dump(USER_ID, RECORDING_ID, BrainDumpInputMode.voice)
    await dumps.update_dump(
        USER_ID,
        RECORDING_ID,
        status=BrainDumpStatus.completed,
        transcript=TRANSCRIPT,
        greeting="You mentioned the weekly order emails.",
    )

    card = await service.get_intro_card(USER_ID)

    assert card.greeting_done is True
    assert card.greeting == ""
    # Recorded server-side so the count is only paid once.
    assert dumps.greeting_seen_writes == 1


@pytest.mark.asyncio
async def test_the_onboarding_interview_is_not_the_session_that_retires_the_card(
    dumps: DumpStore, has_session: AsyncMock
):
    """The greeting is written from the interview, so only a session of any
    other kind says the user is past it."""
    await dumps.start_dump(USER_ID, RECORDING_ID, BrainDumpInputMode.voice)
    await dumps.update_dump(
        USER_ID,
        RECORDING_ID,
        status=BrainDumpStatus.completed,
        transcript=TRANSCRIPT,
        greeting="You mentioned the weekly order emails.",
    )

    card = await service.get_intro_card(USER_ID)

    has_session.assert_awaited_once_with(
        USER_ID, exclude_kinds=(ONBOARDING_INTERVIEW_KIND,)
    )
    assert card.greeting == "You mentioned the weekly order emails."


@pytest.mark.asyncio
async def test_intro_card_is_withheld_from_a_chatting_user_without_a_dump_row(
    dumps: DumpStore, has_session: AsyncMock
):
    has_session.return_value = True

    card = await service.get_intro_card(USER_ID)

    assert card.greeting_done is True
    assert card.greeting == ""
    assert dumps.greeting_seen_writes == 1


@pytest.mark.asyncio
async def test_intro_card_is_still_withheld_when_the_seen_flag_cannot_be_written(
    has_session: AsyncMock, mocker: MockerFixture
):
    # The session lookup is the verdict; the flag only saves paying for it
    # again. A failed write must not 500 the card it was retiring.
    has_session.return_value = True
    mocker.patch(
        "backend.api.features.onboarding_dump.db.mark_greeting_seen",
        new=AsyncMock(side_effect=RuntimeError("database down")),
    )

    card = await service.get_intro_card(USER_ID)

    assert card.greeting_done is True
    assert card.greeting == ""


@pytest.mark.asyncio
async def test_intro_card_still_greets_when_the_session_lookup_fails(
    dumps: DumpStore, has_session: AsyncMock
):
    has_session.side_effect = RuntimeError("database down")
    await dumps.start_dump(USER_ID, RECORDING_ID, BrainDumpInputMode.voice)
    await dumps.update_dump(
        USER_ID,
        RECORDING_ID,
        status=BrainDumpStatus.completed,
        transcript=TRANSCRIPT,
        greeting="You mentioned the weekly order emails.",
    )

    card = await service.get_intro_card(USER_ID)

    assert card.greeting_done is False
    assert card.greeting == "You mentioned the weekly order emails."


@pytest.mark.asyncio
async def test_intro_card_reports_pending_while_the_greeting_is_generating(
    dumps: DumpStore,
):
    await dumps.start_dump(USER_ID, RECORDING_ID, BrainDumpInputMode.voice)
    await dumps.update_dump(
        USER_ID,
        RECORDING_ID,
        status=BrainDumpStatus.extracting,
        transcript=TRANSCRIPT,
    )

    card = await service.get_intro_card(USER_ID)

    assert card.greeting_pending is True
    assert card.greeting == ""
    assert card.greeting_done is False


@pytest.mark.asyncio
async def test_intro_card_skips_the_session_lookup_while_the_greeting_is_pending(
    dumps: DumpStore, has_session: AsyncMock
):
    # The client polls this endpoint every 1.5s while pending, and a
    # mid-pipeline dump belongs to someone who just recorded it — asking
    # the sessions table on every cycle would buy nothing.
    await dumps.start_dump(USER_ID, RECORDING_ID, BrainDumpInputMode.voice)
    await dumps.update_dump(
        USER_ID,
        RECORDING_ID,
        status=BrainDumpStatus.extracting,
        transcript=TRANSCRIPT,
    )

    card = await service.get_intro_card(USER_ID)

    assert card.greeting_pending is True
    has_session.assert_not_awaited()


@pytest.mark.asyncio
async def test_intro_card_takes_path_b_when_the_user_skipped(dumps: DumpStore):
    await dumps.start_dump(USER_ID, RECORDING_ID, BrainDumpInputMode.skipped)
    await dumps.update_dump(USER_ID, RECORDING_ID, status=BrainDumpStatus.completed)

    card = await service.get_intro_card(USER_ID)

    assert card.path == "B"
    assert card.greeting == prompts.PATH_B_GREETING
    assert card.prompts == intro.fallback_prompts()
    assert card.greeting_done is False
    assert card.transcript is None


@pytest.mark.asyncio
async def test_intro_card_takes_path_b_when_the_transcript_is_empty(dumps: DumpStore):
    await dumps.start_dump(USER_ID, RECORDING_ID, BrainDumpInputMode.voice)
    await dumps.update_dump(
        USER_ID,
        RECORDING_ID,
        status=BrainDumpStatus.failed,
        transcript="   ",
        errorCode="whatever",
    )

    card = await service.get_intro_card(USER_ID)

    assert card.path == "B"
    assert card.greeting == prompts.PATH_B_GREETING


@pytest.mark.asyncio
async def test_intro_card_takes_path_b_without_a_dump_row():
    card = await service.get_intro_card(USER_ID)

    assert card.path == "B"
    assert card.greeting == prompts.PATH_B_GREETING
    assert card.prompts == intro.fallback_prompts()
    assert card.greeting_done is False


@pytest.mark.asyncio
async def test_intro_card_is_withheld_once_the_greeting_was_seen(dumps: DumpStore):
    await dumps.start_dump(USER_ID, RECORDING_ID, BrainDumpInputMode.voice)
    await dumps.update_dump(
        USER_ID,
        RECORDING_ID,
        status=BrainDumpStatus.completed,
        transcript=TRANSCRIPT,
        greeting="You mentioned the weekly order emails.",
        greetingSeen=True,
    )

    card = await service.get_intro_card(USER_ID)

    assert card.greeting_done is True
    assert card.greeting == ""
    assert card.prompts == []
    assert card.transcript is None


@pytest.mark.asyncio
async def test_intro_card_falls_back_when_the_greeting_was_never_generated(
    dumps: DumpStore,
):
    # A dump processed before the greeting existed, or one whose generation
    # failed. Still Path A — we did hear them — just without the prose.
    await dumps.start_dump(USER_ID, RECORDING_ID, BrainDumpInputMode.voice)
    await dumps.update_dump(
        USER_ID, RECORDING_ID, status=BrainDumpStatus.completed, transcript=TRANSCRIPT
    )

    card = await service.get_intro_card(USER_ID)

    assert card.path == "A"
    assert card.greeting == intro.fallback_intro(TRANSCRIPT)[0]
    # An empty stored list degrades to the generic starters — a greeting
    # with nothing under it would look broken.
    assert card.prompts == intro.fallback_prompts()


@pytest.mark.asyncio
async def test_quality_rejected_voice_dump_keeps_its_transcript_and_queues_nothing(
    dumps: DumpStore,
    quality_gate: AsyncMock,
    extraction: dict[str, AsyncMock],
    storage_mocks: dict[str, AsyncMock],
):
    await start_voice_take(dumps)
    quality_gate.return_value = DETERMINISTIC
    background = BackgroundTasks()

    response = await service.finalize_voice_dump(
        USER_ID, RECORDING_ID, 12.0, "audio/webm", background
    )
    await background()

    assert response.status == BrainDumpStatus.failed
    assert response.error_code == "no_usable_speech"
    assert response.error_reason == "deterministic"
    assert response.transcript_words == 11
    assert dumps.row is not None
    assert dumps.row.status == BrainDumpStatus.failed
    assert dumps.row.errorCode == "no_usable_speech"
    assert dumps.row.errorReason == "deterministic"
    # The transcript survives the rejection for debugging. The recording
    # does not: it went once the transcript was stored, and the user
    # re-records from the browser rather than from it.
    assert dumps.row.transcript == TRANSCRIPT
    assert dumps.row.audioPath is None
    storage_mocks["delete_audio"].assert_awaited_once_with(AUDIO_PATH)
    # And nothing personalized was queued from the rejected content.
    assert background.tasks == []
    extraction["extract_business_understanding"].assert_not_awaited()
    extraction["upsert_business_understanding"].assert_not_awaited()


@pytest.mark.asyncio
async def test_quality_rejected_typed_dump_records_the_error(
    dumps: DumpStore, quality_gate: AsyncMock, extraction: dict[str, AsyncMock]
):
    quality_gate.return_value = JUDGED_UNUSABLE
    background = BackgroundTasks()

    response = await service.finalize_typed_dump(
        USER_ID, RECORDING_ID, "hello hello testing", background
    )
    await background()

    quality_gate.assert_awaited_once_with(
        "hello hello testing", input_mode=BrainDumpInputMode.typed
    )
    assert response.status == BrainDumpStatus.failed
    assert response.error_code == "insufficient_content"
    assert response.error_reason == "judge_unusable"
    assert response.transcript_words == 3
    assert dumps.row is not None
    assert dumps.row.status == BrainDumpStatus.failed
    assert dumps.row.errorCode == "insufficient_content"
    assert dumps.row.errorReason == "judge_unusable"
    assert dumps.row.transcript == "hello hello testing"
    assert background.tasks == []
    extraction["upsert_business_understanding"].assert_not_awaited()


async def _rejected_with(
    dumps: DumpStore,
    quality_gate: AsyncMock,
    transcribe: AsyncMock,
    rejection: quality.QualityRejection,
    input_mode: BrainDumpInputMode,
    text: str,
):
    """Finalize one take of ``text`` that the gate rejects with ``rejection``."""
    quality_gate.return_value = rejection
    if input_mode == BrainDumpInputMode.typed:
        return await service.finalize_typed_dump(
            USER_ID, RECORDING_ID, text, BackgroundTasks()
        )
    transcribe.return_value = transcription.TranscriptionResult(
        text=text, language="en", model="gpt-4o-transcribe"
    )
    await start_voice_take(dumps)
    return await finalize_voice()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "input_mode", [BrainDumpInputMode.voice, BrainDumpInputMode.typed]
)
async def test_an_insufficient_take_sends_back_what_was_heard(
    dumps: DumpStore,
    quality_gate: AsyncMock,
    transcribe: AsyncMock,
    input_mode: BrainDumpInputMode,
):
    # The not-enough screen shows the person what Otto heard.
    response = await _rejected_with(
        dumps,
        quality_gate,
        transcribe,
        JUDGED_UNUSABLE,
        input_mode,
        "  Um, okay. Hi. Is this working?\n",
    )

    assert response.error_code == "insufficient_content"
    assert response.transcript_preview == "Um, okay. Hi. Is this working?"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "input_mode", [BrainDumpInputMode.voice, BrainDumpInputMode.typed]
)
async def test_an_insufficient_take_preview_is_cut_to_the_preview_length(
    dumps: DumpStore,
    quality_gate: AsyncMock,
    transcribe: AsyncMock,
    input_mode: BrainDumpInputMode,
):
    long_text = "  " + "hello there " * 60

    response = await _rejected_with(
        dumps, quality_gate, transcribe, JUDGED_UNUSABLE, input_mode, long_text
    )

    assert response.transcript_preview is not None
    assert len(response.transcript_preview) == service.TRANSCRIPT_PREVIEW_CHARS == 280
    assert response.transcript_preview == long_text.strip()[:280]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "input_mode", [BrainDumpInputMode.voice, BrainDumpInputMode.typed]
)
async def test_no_usable_speech_sends_back_no_text(
    dumps: DumpStore,
    quality_gate: AsyncMock,
    transcribe: AsyncMock,
    input_mode: BrainDumpInputMode,
):
    # Empty, symbol-only, looping or invented text: never shown back.
    response = await _rejected_with(
        dumps, quality_gate, transcribe, DETERMINISTIC, input_mode, "Thank you."
    )

    assert response.error_code == "no_usable_speech"
    assert response.transcript_preview is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "input_mode", [BrainDumpInputMode.voice, BrainDumpInputMode.typed]
)
async def test_an_insufficient_take_sends_back_which_line_otto_says(
    dumps: DumpStore,
    quality_gate: AsyncMock,
    transcribe: AsyncMock,
    reply_kind: AsyncMock,
    input_mode: BrainDumpInputMode,
):
    reply_kind.return_value = "wants_to_skip"

    response = await _rejected_with(
        dumps, quality_gate, transcribe, JUDGED_UNUSABLE, input_mode, " Can I skip? "
    )

    assert response.otto_reply_kind == "wants_to_skip"
    reply_kind.assert_awaited_once_with(
        "Can I skip?", typed=input_mode == BrainDumpInputMode.typed
    )
    # The pick is for the screen only; the row keeps the verdict as before.
    assert dumps.row is not None and dumps.row.errorReason == "judge_unusable"


@pytest.mark.asyncio
async def test_no_pick_leaves_the_default_line(
    dumps: DumpStore, quality_gate: AsyncMock, transcribe: AsyncMock
):
    response = await _rejected_with(
        dumps,
        quality_gate,
        transcribe,
        JUDGED_UNUSABLE,
        BrainDumpInputMode.voice,
        "Hello?",
    )

    assert response.otto_reply_kind is None


@pytest.mark.asyncio
async def test_only_an_insufficient_reject_asks_for_a_line(
    dumps: DumpStore,
    quality_gate: AsyncMock,
    transcribe: AsyncMock,
    reply_kind: AsyncMock,
):
    # Nothing the person said can be answered on a no-words reject.
    reply_kind.return_value = "mic_check"

    response = await _rejected_with(
        dumps,
        quality_gate,
        transcribe,
        DETERMINISTIC,
        BrainDumpInputMode.voice,
        "Thank you.",
    )

    assert response.error_code == "no_usable_speech"
    assert response.otto_reply_kind is None
    reply_kind.assert_not_awaited()


@pytest.mark.asyncio
async def test_repeating_finalize_after_quality_rejection_does_not_rerun_the_gate(
    dumps: DumpStore, quality_gate: AsyncMock, storage_mocks: dict[str, AsyncMock]
):
    """A client retry of the same rejected take gets the stored verdict.

    The part buffer is gone by then, so re-running the pipeline would
    assemble nothing and mark the take lost; the claim guard answers with
    the row's failure instead, without a second quality check.
    """
    await start_voice_take(dumps)
    quality_gate.return_value = DETERMINISTIC
    await finalize_voice()

    response = await finalize_voice()

    assert response.status == BrainDumpStatus.failed
    assert quality_gate.await_count == 1
    storage_mocks["assemble_parts"].assert_awaited_once()


@pytest.mark.asyncio
async def test_a_new_take_after_quality_rejection_runs_the_pipeline(
    dumps: DumpStore, quality_gate: AsyncMock, extraction: dict[str, AsyncMock]
):
    await start_voice_take(dumps)
    quality_gate.return_value = JUDGED_UNUSABLE
    await finalize_voice()

    quality_gate.return_value = None
    await dumps.start_dump(USER_ID, "rec-2", BrainDumpInputMode.voice)
    background = BackgroundTasks()
    response = await service.finalize_voice_dump(
        USER_ID, "rec-2", 30.0, "audio/webm", background
    )
    await background()

    assert response.status == BrainDumpStatus.transcribed
    assert dumps.row is not None
    assert dumps.row.status == BrainDumpStatus.completed
    assert dumps.row.errorCode is None
    extraction["upsert_business_understanding"].assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error_code",
    ["no_usable_speech", "insufficient_content", "quality_check_unavailable"],
)
async def test_intro_card_takes_path_b_for_a_quality_rejected_dump(
    dumps: DumpStore, error_code: str
):
    """The preserved transcript of a rejected dump must never leak into a
    Path A greeting, even one the judge was unavailable for: the gate
    fails closed."""
    await dumps.start_dump(USER_ID, RECORDING_ID, BrainDumpInputMode.voice)
    await dumps.update_dump(
        USER_ID,
        RECORDING_ID,
        status=BrainDumpStatus.failed,
        transcript="Thank you for watching.",
        errorCode=error_code,
    )

    card = await service.get_intro_card(USER_ID)

    assert card.path == "B"
    assert card.greeting == prompts.PATH_B_GREETING
    assert card.transcript is None


@pytest.mark.asyncio
async def test_intro_generation_degrades_instead_of_raising(mocker: MockerFixture):
    # The greeting must never be the reason onboarding fails, so a broken
    # LLM call resolves to the template rather than propagating.
    mocker.patch(
        "backend.api.features.onboarding_dump.intro.get_openai_client",
        return_value=None,
    )

    greeting, suggested = await intro.generate_intro(TRANSCRIPT)

    assert greeting == intro.fallback_intro(TRANSCRIPT)[0]
    assert suggested == intro.fallback_prompts()


@pytest.mark.asyncio
async def test_a_failed_extraction_does_not_cost_the_greeting(
    dumps: DumpStore, extraction: dict[str, AsyncMock], mocker: MockerFixture
):
    # Extraction and the greeting run gathered, so a raise on either side
    # would abandon the other's result. Each is supposed to answer with a
    # fallback instead — this holds the extraction half to that.
    extraction["extract_business_understanding"].side_effect = RuntimeError("llm down")
    mocker.patch(
        "backend.api.features.onboarding_dump.intro.generate_intro",
        new=AsyncMock(return_value=("You mentioned the order emails.", [])),
    )
    await start_voice_take(dumps)

    await finalize_voice()

    assert dumps.row is not None
    assert dumps.row.status == BrainDumpStatus.completed
    assert dumps.row.greeting == "You mentioned the order emails."
    # The transcript still reaches the understanding without the fields.
    extraction["upsert_business_understanding"].assert_awaited_once()


@pytest.mark.asyncio
async def test_an_unreadable_understanding_does_not_cost_the_greeting(
    dumps: DumpStore, extraction: dict[str, AsyncMock], mocker: MockerFixture
):
    # The same contract one call earlier: reading the existing
    # understanding is a database round trip that can fail on its own.
    extraction["get_business_understanding"].side_effect = RuntimeError("database down")
    mocker.patch(
        "backend.api.features.onboarding_dump.intro.generate_intro",
        new=AsyncMock(return_value=("You mentioned the order emails.", [])),
    )
    await start_voice_take(dumps)

    await finalize_voice()

    assert dumps.row is not None
    assert dumps.row.status == BrainDumpStatus.completed
    assert dumps.row.greeting == "You mentioned the order emails."


@pytest.mark.asyncio
async def test_a_failed_greeting_does_not_cost_the_extraction(
    dumps: DumpStore, extraction: dict[str, AsyncMock], mocker: MockerFixture
):
    # The greeting half of the same contract: a broken LLM call resolves
    # to the template, and the extraction alongside it still lands.
    mocker.patch(
        "backend.api.features.onboarding_dump.intro.get_openai_client",
        return_value=None,
    )
    await start_voice_take(dumps)

    await finalize_voice()

    assert dumps.row is not None
    assert dumps.row.status == BrainDumpStatus.completed
    assert dumps.row.greeting == intro.fallback_intro(TRANSCRIPT)[0]
    extraction["upsert_business_understanding"].assert_awaited_once()


# --- The expert-team job and its readers -------------------------------
#
# The team is the onboarding's destination, so the contract the tests
# below hold is: with the flag on, a non-pending answer always carries a
# team object, and the flag being off never costs an LLM call.


def _template(template_id: str, name: str, role: str) -> Expert:
    return Expert.model_construct(
        id=template_id,
        name=name,
        avatar_url=f"/experts/{name.lower()}.svg",
        role=role,
        tagline=f"{name} handles {role.lower()}.",
        bio=None,
        skills=[],
        identity="",
        voice_preferences="",
        boundaries="",
        protected_soul_rules=[],
        is_template=True,
        source_template_id=None,
        is_archived=False,
        workflows=[],
    )


TEMPLATES = [
    _template("tpl-maria", "Maria", "Marketing"),
    _template("tpl-max", "Max", "Sales"),
    _template("tpl-frankie", "Frankie", "Ops"),
]


def _stored_team(dumps: DumpStore) -> dict:
    """The team column as a later read returns it."""
    assert dumps.row is not None
    return dumps.row.recommendedExperts


@pytest.fixture
def templates(mocker: MockerFixture) -> AsyncMock:
    mock = AsyncMock(return_value=TEMPLATES)
    mocker.patch.object(service, "list_templates", new=mock)
    return mock


@pytest.fixture
def generate_team(mocker: MockerFixture) -> AsyncMock:
    mock = AsyncMock(
        return_value=ExpertRecommendations(
            diagnosis="You have a marketing problem.",
            experts=[
                RecommendedExpert(
                    template_id="tpl-maria", name="Maria", role="Marketing"
                )
            ],
            source="llm",
        )
    )
    mocker.patch(
        "backend.api.features.onboarding_dump.recommend_experts."
        "generate_expert_recommendations",
        new=mock,
    )
    return mock


@pytest.mark.asyncio
async def test_the_generated_team_is_stored_with_the_wizard_answers(
    dumps: DumpStore,
    templates: AsyncMock,
    generate_team: AsyncMock,
    extraction: dict[str, AsyncMock],
):
    extraction["get_business_understanding"].return_value = (
        BusinessUnderstanding.model_construct(
            user_role="Marketing", pain_points=["Social media"]
        )
    )
    await start_voice_take(dumps)

    await finalize_voice()

    generate_team.assert_awaited_once()
    assert generate_team.await_args.kwargs["user_role"] == "Marketing"
    assert generate_team.await_args.kwargs["pain_points"] == ["Social media"]
    assert generate_team.await_args.kwargs["templates"] == TEMPLATES
    assert _stored_team(dumps)["source"] == "llm"


@pytest.mark.asyncio
async def test_a_failed_team_job_still_stores_an_answer(
    dumps: DumpStore,
    templates: AsyncMock,
    generate_team: AsyncMock,
):
    """The job never raises, but the roster read around it can.

    Whatever happens, something lands in the column — the client stops
    polling and the greeting page still has a team to draw.
    """
    templates.side_effect = RuntimeError("database down")
    generate_team.side_effect = (
        lambda transcript, *, user_role, pain_points, templates, context: (
            ExpertRecommendations(source="fallback")
        )
    )
    await start_voice_take(dumps)

    await finalize_voice()

    assert _stored_team(dumps)["source"] == "fallback"
    assert generate_team.await_args.kwargs["templates"] == []


@pytest.mark.asyncio
async def test_the_team_is_pending_while_the_job_is_still_running(
    dumps: DumpStore, templates: AsyncMock
):
    await start_voice_take(dumps)
    await dumps.update_dump(
        USER_ID,
        RECORDING_ID,
        status=BrainDumpStatus.extracting,
        transcript=TRANSCRIPT,
        recommendedExperts=None,
    )

    response = await service.get_recommended_experts(USER_ID)

    assert response.ready is False
    assert response.team is None


@pytest.mark.asyncio
async def test_a_terminal_dump_with_no_stored_team_falls_back(
    dumps: DumpStore, templates: AsyncMock
):
    """The job died with the process, so nothing is coming.

    Left pending the client would poll to its ceiling and then show
    nothing at all.
    """
    await start_voice_take(dumps)
    await dumps.update_dump(
        USER_ID,
        RECORDING_ID,
        status=BrainDumpStatus.completed,
        transcript=TRANSCRIPT,
        recommendedExperts=None,
    )

    response = await service.get_recommended_experts(USER_ID)

    assert response.ready is True
    assert response.team is not None
    assert response.team.source == "fallback"


@pytest.mark.asyncio
async def test_a_stored_team_is_served_as_written(
    dumps: DumpStore, templates: AsyncMock
):
    await start_voice_take(dumps)
    await dumps.update_dump(
        USER_ID,
        RECORDING_ID,
        status=BrainDumpStatus.completed,
        transcript=TRANSCRIPT,
        recommendedExperts={
            "diagnosis": "You have a sales problem.",
            "experts": [{"template_id": "tpl-max", "name": "Max", "role": "Sales"}],
            "raise_suggestion": {"role": "support", "reason": "Tickets pile up."},
            "source": "llm",
        },
    )

    response = await service.get_recommended_experts(USER_ID)

    assert response.ready is True
    assert response.team is not None
    assert response.team.source == "llm"
    assert [e.name for e in response.team.experts] == ["Max"]
    assert response.team.raise_suggestion is not None
    templates.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_malformed_stored_team_falls_back_rather_than_500s(
    dumps: DumpStore, templates: AsyncMock
):
    await start_voice_take(dumps)
    await dumps.update_dump(
        USER_ID,
        RECORDING_ID,
        status=BrainDumpStatus.completed,
        transcript=TRANSCRIPT,
        recommendedExperts={"experts": "not-a-list"},
    )

    response = await service.get_recommended_experts(USER_ID)

    assert response.ready is True
    assert response.team is not None
    assert response.team.source == "fallback"


@pytest.mark.asyncio
async def test_a_team_written_while_the_flag_was_off_is_recomputed(
    dumps: DumpStore, templates: AsyncMock, extraction: dict[str, AsyncMock]
):
    """A flag flip must not strand the user with an empty section.

    ``source="disabled"`` records that the job declined to spend, not
    that this user has no team.
    """
    extraction["get_business_understanding"].return_value = (
        BusinessUnderstanding.model_construct(user_role="Marketing", pain_points=[])
    )
    await start_voice_take(dumps)
    await dumps.update_dump(
        USER_ID,
        RECORDING_ID,
        status=BrainDumpStatus.completed,
        transcript=TRANSCRIPT,
        recommendedExperts={"source": "disabled"},
    )

    response = await service.get_recommended_experts(USER_ID)

    assert response.ready is True
    assert response.team is not None
    assert response.team.source == "fallback"
    assert response.team.experts


@pytest.mark.asyncio
async def test_a_skipped_dump_still_gets_a_team(dumps: DumpStore, templates: AsyncMock):
    """Path B has no transcript, so the job never ran for it.

    The raise door has to be reachable anyway, which means the section
    needs a team object to render.
    """
    await service.finalize_skipped_dump(USER_ID, RECORDING_ID)

    card = await service.get_intro_card(USER_ID)

    assert card.path == "B"
    assert card.team is not None
    assert card.team.source == "fallback"
    assert card.team_pending is False


@pytest.mark.asyncio
async def test_the_intro_card_carries_the_stored_team(
    dumps: DumpStore,
    templates: AsyncMock,
    generate_team: AsyncMock,
):
    await start_voice_take(dumps)

    await finalize_voice()
    card = await service.get_intro_card(USER_ID)

    assert card.path == "A"
    assert card.team is not None
    assert [e.name for e in card.team.experts] == ["Maria"]
    assert card.team_pending is False


@pytest.mark.asyncio
async def test_pending_greeting_waits_for_the_team(
    dumps: DumpStore, templates: AsyncMock
):
    await start_voice_take(dumps)
    await dumps.update_dump(
        USER_ID, RECORDING_ID, status=BrainDumpStatus.extracting, transcript=TRANSCRIPT
    )
    card = await service.get_intro_card(USER_ID)
    assert card.greeting_pending is True
    assert card.team_pending is True
    assert card.team is None


@pytest.mark.asyncio
async def test_team_uses_signup_snapshot_and_stays_pending_until_its_job_finishes(
    dumps: DumpStore,
    templates: AsyncMock,
    generate_team: AsyncMock,
    extraction: dict[str, AsyncMock],
    mocker: MockerFixture,
):
    # The greeting and provider jobs run beside the team's; stubbed so the
    # test makes no model calls of its own.
    mocker.patch(
        "backend.api.features.onboarding_dump.intro.generate_intro",
        new=AsyncMock(return_value=("Welcome!", [])),
    )
    mocker.patch(
        "backend.api.features.onboarding_dump.recommend.generate_recommendations",
        new=AsyncMock(return_value=[]),
    )
    saved = asyncio.Event()
    release_team = asyncio.Event()
    extraction["get_business_understanding"].return_value = (
        BusinessUnderstanding.model_construct(
            user_role="Marketing", pain_points=["Social media"]
        )
    )

    async def save_understanding(*args, **kwargs):
        extraction["get_business_understanding"].return_value = (
            BusinessUnderstanding.model_construct(
                user_role="Operations", pain_points=["Reports & data"]
            )
        )
        saved.set()

    async def generate(transcript, **kwargs):
        await saved.wait()
        assert transcript == TRANSCRIPT
        assert kwargs["user_role"] == "Marketing"
        assert kwargs["pain_points"] == ["Social media"]
        await release_team.wait()
        return ExpertRecommendations(source="llm")

    extraction["upsert_business_understanding"].side_effect = save_understanding
    generate_team.side_effect = generate
    await start_voice_take(dumps)
    task = asyncio.create_task(finalize_voice())
    try:
        await asyncio.wait_for(saved.wait(), timeout=_HANG_SECONDS)
        pending = await service.get_recommended_experts(USER_ID)
        assert pending.ready is False
        assert pending.team is None
    finally:
        release_team.set()
        await asyncio.wait_for(task, timeout=_HANG_SECONDS)
    ready = await service.get_recommended_experts(USER_ID)
    assert ready.ready is True
    assert ready.team is not None
    assert ready.team.source == "llm"


@pytest.mark.asyncio
async def test_plan_jobs_pass_connectable_detected_tools_excluding_mail_providers(
    dumps: DumpStore,
    templates: AsyncMock,
    generate_team: AsyncMock,
    inbox_detected_tools: AsyncMock,
    mocker: MockerFixture,
):
    from types import SimpleNamespace

    from backend.api.features.onboarding_dump import plan_job, recommend
    from backend.integrations.inbox_discovery.models import DetectedTool

    mocker.patch.object(
        recommend,
        "known_providers",
        return_value={"linear": "Issues", "slack": "Chat", "google": "Google"},
    )
    inbox_detected_tools.return_value = (
        SimpleNamespace(scanned_providers=["google"]),
        [
            DetectedTool(
                slug="google",
                display_name="Google",
                category="email",
                confidence="high",
                native_provider="google",
                sources=["google"],
            ),
            DetectedTool(
                slug="linear",
                display_name="Linear",
                category="pm",
                confidence="high",
                native_provider="linear",
                sources=["google"],
            ),
            DetectedTool(
                slug="unconnectable_tool",
                display_name="Unconnectable",
                category="other",
                confidence="high",
                native_provider=None,
                sources=["google"],
            ),
            DetectedTool(
                slug="slack",
                display_name="Slack",
                category="chat",
                confidence="medium",
                native_provider="slack",
                sources=["google"],
            ),
        ],
    )
    gen_intro = mocker.patch.object(
        intro,
        "generate_intro",
        new=AsyncMock(
            return_value=(
                "Heard.",
                [
                    SuggestedPrompt(
                        title="Triage Linear bugs",
                        prompt="Check Linear.",
                        icon="target",
                    )
                ],
            )
        ),
    )
    rank = mocker.patch.object(plan_job, "store_ranked_plan", new=AsyncMock())
    mocker.patch.object(
        recommend, "generate_recommendations", new=AsyncMock(return_value=[])
    )
    await start_voice_take(dumps)

    await finalize_voice()

    assert gen_intro.await_args.kwargs["detected_tools"] == ["Linear", "Slack"]
    assert generate_team.await_args.kwargs["detected_tools"] == ["Linear", "Slack"]
    assert rank.await_args.kwargs["detected_tools"] == ["Linear", "Slack"]


@pytest.mark.asyncio
async def test_skipped_dump_with_detected_tools_builds_tool_aware_plan(
    dumps: DumpStore,
    templates: AsyncMock,
    inbox_detected_tools: AsyncMock,
    extraction: dict[str, AsyncMock],
    mocker: MockerFixture,
    personalization_admission: AsyncMock,
):
    from types import SimpleNamespace

    from backend.api.features.onboarding_dump import plan_service, recommend
    from backend.integrations.inbox_discovery.models import DetectedTool

    extraction["get_business_understanding"].return_value = (
        BusinessUnderstanding.model_construct(
            user_role="Engineering", pain_points=["Reports & data"]
        )
    )
    mocker.patch.object(
        recommend,
        "known_providers",
        return_value={"linear": "Issues", "notion": "Docs"},
    )
    inbox_detected_tools.return_value = (
        SimpleNamespace(scanned_providers=["google"]),
        [
            DetectedTool(
                slug="linear",
                display_name="Linear",
                category="pm",
                confidence="high",
                native_provider="linear",
                sources=["google"],
            ),
            DetectedTool(
                slug="notion",
                display_name="Notion",
                category="docs",
                confidence="high",
                native_provider="notion",
                sources=["google"],
            ),
        ],
    )
    tool_prompts = [
        SuggestedPrompt(
            title="Triage new Linear issues",
            prompt="Review new Linear bugs and summarize blockers.",
            icon="target",
            why="Keeps your Linear triage queue clean.",
        ),
        SuggestedPrompt(
            title="Summarize weekly Notion updates",
            prompt="Pull the latest Notion updates into a brief.",
            icon="sparkle",
            why="Saves time reading Notion pages.",
        ),
    ]
    gen_role_tools = mocker.patch.object(
        intro,
        "generate_role_tools_prompts",
        new=AsyncMock(return_value=tool_prompts),
    )

    mocker.patch.object(plan_service, "_roster", new=AsyncMock(return_value=TEMPLATES))
    mocker.patch.object(
        service.plan_job,
        "store_ranked_plan",
        new=AsyncMock(return_value=False),
    )

    bg = BackgroundTasks()
    res = await service.finalize_skipped_dump(
        USER_ID, RECORDING_ID, background_tasks=bg
    )
    assert res.status == BrainDumpStatus.extracting
    assert len(bg.tasks) == 1
    personalization_admission.assert_awaited_once_with(USER_ID)

    # While background work is in flight, /plan reports pending with skipped_dump=True.
    pending = await plan_service.get_plan(USER_ID, organization_id="test-org")
    assert pending.ready is False
    assert pending.skipped_dump is True

    # Run queued background task to completion.
    await bg()

    gen_role_tools.assert_awaited_once_with(
        user_role="Engineering",
        pain_points=["Reports & data"],
        detected_tools=["Linear", "Notion"],
    )
    assert dumps.row is not None
    assert dumps.row.status == BrainDumpStatus.completed

    # /plan serves the LLM-generated tool-aware tasks with skipped_dump=True and heard=None.
    ready = await plan_service.get_plan(USER_ID, organization_id="test-org")
    assert ready.ready is True
    assert ready.source == "llm"
    assert ready.skipped_dump is True
    assert ready.heard is None
    assert [t.title for t in ready.tasks] == [
        "Triage new Linear issues",
        "Summarize weekly Notion updates",
    ]

    # /intro still stays on Path B (does not pretend Otto heard a voice take).
    card = await service.get_intro_card(USER_ID)
    assert card.path == "B"


@pytest.mark.asyncio
async def test_skipped_dump_without_detected_tools_completes_synchronously(
    dumps: DumpStore,
    templates: AsyncMock,
    personalization_admission: AsyncMock,
):
    bg = BackgroundTasks()
    res = await service.finalize_skipped_dump(
        USER_ID, RECORDING_ID, background_tasks=bg
    )
    assert res.status == BrainDumpStatus.completed
    assert bg.tasks == []
    personalization_admission.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_typed_take_displaces_a_skip_whose_tool_plan_is_still_running(
    dumps: DumpStore, extraction: dict[str, AsyncMock]
):
    await dumps.start_dump(USER_ID, "rec-skip", BrainDumpInputMode.skipped)
    assert await dumps.claim_transition(
        USER_ID,
        "rec-skip",
        expected=BrainDumpStatus.recording_uploaded,
        new=BrainDumpStatus.extracting,
    )
    tasks = BackgroundTasks()

    response = await service.finalize_typed_dump(
        USER_ID, "rec-typed", "I run a bakery.", tasks
    )

    assert response.error_code is None
    assert len(tasks.tasks) == 1
    assert dumps.row is not None
    assert (dumps.row.recordingId, dumps.row.inputMode) == (
        "rec-typed",
        BrainDumpInputMode.typed,
    )


@pytest.mark.asyncio
async def test_a_skip_without_tools_leaves_a_concurrent_tool_plan_running(
    dumps: DumpStore, templates: AsyncMock, mocker: MockerFixture
):
    async def the_other_request_queues_the_plan_first(user_id: str) -> list[str]:
        assert await dumps.claim_transition(
            user_id,
            RECORDING_ID,
            expected=BrainDumpStatus.recording_uploaded,
            new=BrainDumpStatus.extracting,
        )
        return []

    mocker.patch.object(
        service,
        "_detected_plan_tools",
        new=AsyncMock(side_effect=the_other_request_queues_the_plan_first),
    )

    response = await service.finalize_skipped_dump(
        USER_ID, RECORDING_ID, background_tasks=BackgroundTasks()
    )

    assert response.status == BrainDumpStatus.extracting
    assert dumps.row is not None
    assert dumps.row.status == BrainDumpStatus.extracting


@pytest.mark.asyncio
async def test_a_skipped_tool_plan_whose_wizard_read_fails_stores_no_plan(
    dumps: DumpStore,
    templates: AsyncMock,
    inbox_detected_tools: AsyncMock,
    mocker: MockerFixture,
):
    from types import SimpleNamespace

    from backend.api.features.onboarding_dump import recommend
    from backend.integrations.inbox_discovery.models import DetectedTool

    mocker.patch.object(recommend, "known_providers", return_value={"linear": "Issues"})
    inbox_detected_tools.return_value = (
        SimpleNamespace(scanned_providers=["google"]),
        [
            DetectedTool(
                slug="linear",
                display_name="Linear",
                category="pm",
                confidence="high",
                native_provider="linear",
                sources=["google"],
            )
        ],
    )
    mocker.patch.object(
        service,
        "read_wizard_answers",
        new=AsyncMock(side_effect=RuntimeError("database unavailable")),
    )
    gen_role_tools = mocker.patch.object(
        intro, "generate_role_tools_prompts", new=AsyncMock(return_value=[])
    )
    bg = BackgroundTasks()

    await service.finalize_skipped_dump(USER_ID, RECORDING_ID, background_tasks=bg)
    await bg()

    gen_role_tools.assert_not_awaited()
    assert dumps.row is not None
    assert dumps.row.status == BrainDumpStatus.completed
    assert not dumps.row.suggestedPrompts


@pytest.mark.asyncio
@pytest.mark.parametrize("status_code", [429, 503])
async def test_a_skipped_take_the_personalization_budget_refuses_keeps_the_role_plan(
    dumps: DumpStore,
    templates: AsyncMock,
    inbox_detected_tools: AsyncMock,
    mocker: MockerFixture,
    personalization_admission: AsyncMock,
    status_code: int,
):
    from types import SimpleNamespace

    from backend.api.features.onboarding_dump import recommend
    from backend.integrations.inbox_discovery.models import DetectedTool

    mocker.patch.object(recommend, "known_providers", return_value={"linear": "Issues"})
    inbox_detected_tools.return_value = (
        SimpleNamespace(scanned_providers=["google"]),
        [
            DetectedTool(
                slug="linear",
                display_name="Linear",
                category="pm",
                confidence="high",
                native_provider="linear",
                sources=["google"],
            )
        ],
    )
    gen_role_tools = mocker.patch.object(
        intro, "generate_role_tools_prompts", new=AsyncMock(return_value=[])
    )
    personalization_admission.side_effect = HTTPException(status_code=status_code)

    bg = BackgroundTasks()
    res = await service.finalize_skipped_dump(
        USER_ID, RECORDING_ID, background_tasks=bg
    )

    assert res.status == BrainDumpStatus.completed
    assert res.input_mode == BrainDumpInputMode.skipped
    assert bg.tasks == []
    gen_role_tools.assert_not_awaited()
    assert dumps.row is not None
    assert dumps.row.status == BrainDumpStatus.completed


@pytest.mark.asyncio
async def test_failed_final_status_write_does_not_leave_the_dump_pending(
    dumps: DumpStore, mocker: MockerFixture
):
    async def update(user_id, recording_id, **fields):
        if fields.get("status") == BrainDumpStatus.completed:
            raise RuntimeError("completion write failed")
        return await dumps.update_dump(user_id, recording_id, **fields)

    mocker.patch.object(service.db, "update_dump", side_effect=update)
    await start_voice_take(dumps)
    await finalize_voice()
    assert dumps.row is not None
    assert dumps.row.status == BrainDumpStatus.failed
    assert dumps.row.errorCode == "understanding_failed"


GREETING_PROMPTS = [
    SuggestedPrompt(title="Plan a holiday drop", prompt="Plan it.", icon="sparkle"),
    SuggestedPrompt(title="Draft the newsletter", prompt="Draft it.", icon="megaphone"),
    SuggestedPrompt(title="Chase cold leads", prompt="Chase them.", icon="envelope"),
]
FOUR_EXPERTS = ExpertRecommendations(
    experts=[
        RecommendedExpert(template_id=t, name=n, role=r)
        for t, n, r in [
            ("tpl-maria", "Maria", "Marketing"),
            ("tpl-max", "Max", "Sales"),
            ("tpl-frankie", "Frankie", "Ops"),
            ("tpl-nadia", "Nadia", "Research"),
        ]
    ],
    source="llm",
)


@pytest.fixture
def greeting(mocker: MockerFixture) -> AsyncMock:
    mock = AsyncMock(return_value=("You run a bakery.", GREETING_PROMPTS))
    mocker.patch.object(intro, "generate_intro", new=mock)
    return mock


@pytest.mark.asyncio
async def test_both_jobs_storing_leads_to_a_ranked_owned_plan_before_completion(
    dumps: DumpStore,
    templates: AsyncMock,
    generate_team: AsyncMock,
    greeting: AsyncMock,
    mocker: MockerFixture,
):
    generate_team.return_value = FOUR_EXPERTS
    landed_at: list[BrainDumpStatus] = []

    async def replace_plan(*args: Any, **kwargs: Any) -> bool:
        assert dumps.row is not None
        landed_at.append(dumps.row.status)
        return await dumps.replace_plan(*args, **kwargs)

    mocker.patch.object(db, "replace_plan", new=replace_plan)
    await start_voice_take(dumps)

    await finalize_voice()

    assert dumps.row is not None
    assert dumps.row.status == BrainDumpStatus.completed
    # The plan is written while the dump still reads as running.
    assert landed_at == [BrainDumpStatus.extracting]
    # Jev has no key here (conftest's ``no_jev_key``), so the fallback keeps
    # the greeting's order and matches owners from the team.
    assert [p["title"] for p in dumps.row.suggestedPrompts] == [
        p.title for p in GREETING_PROMPTS
    ]
    assert [p["expert_template_id"] for p in dumps.row.suggestedPrompts] == [
        None,
        "tpl-maria",
        "tpl-max",
    ]
    assert [e["name"] for e in _stored_team(dumps)["experts"]] == [
        "Maria",
        "Max",
        "Frankie",
    ]


@pytest.mark.asyncio
async def test_a_failed_team_write_leaves_the_greetings_prompts_as_they_were(
    dumps: DumpStore,
    templates: AsyncMock,
    generate_team: AsyncMock,
    greeting: AsyncMock,
    mocker: MockerFixture,
):
    mocker.patch.object(
        service.db, "replace_team", side_effect=RuntimeError("team write failed")
    )
    store_plan = mocker.spy(service.plan_job, "store_ranked_plan")
    await start_voice_take(dumps)

    await finalize_voice()

    store_plan.assert_not_awaited()
    assert dumps.row is not None
    assert dumps.row.status == BrainDumpStatus.completed
    assert dumps.row.suggestedPrompts == [p.model_dump() for p in GREETING_PROMPTS]


# --- The wizard's answers ------------------------------------------------


@pytest.mark.asyncio
async def test_a_failed_wizard_read_costs_the_team_its_context_not_the_team(
    onboarding: AsyncMock,
):
    onboarding.side_effect = RuntimeError("database down")

    assert await service.wizard_answers(USER_ID) == (None, [])


@pytest.mark.asyncio
@pytest.mark.parametrize("failing", ["progress", "understanding"])
async def test_a_failed_wizard_read_fails_a_list_about_to_be_stored(
    onboarding: AsyncMock, extraction: dict[str, AsyncMock], failing: str
):
    # Either read: the saved progress, or the understanding it falls back to.
    if failing == "progress":
        onboarding.side_effect = RuntimeError("database down")
    else:
        onboarding.return_value = UserOnboarding.model_construct(
            userId=USER_ID, wizardProgress=None
        )
        extraction["get_business_understanding"].side_effect = RuntimeError(
            "database down"
        )

    with pytest.raises(RuntimeError):
        await service.read_wizard_answers(USER_ID)


@pytest.mark.asyncio
async def test_unreadable_saved_wizard_answers_fall_through_to_the_understanding(
    onboarding: AsyncMock, extraction: dict[str, AsyncMock]
):
    onboarding.return_value = UserOnboarding.model_construct(
        userId=USER_ID, wizardProgress={"version": 2, "role": 7}
    )
    extraction["get_business_understanding"].return_value = (
        BusinessUnderstanding.model_construct(
            user_role="Marketing", pain_points=["Social media"]
        )
    )

    assert await service.read_wizard_answers(USER_ID) == (
        "Marketing",
        ["Social media"],
    )


@pytest.mark.asyncio
async def test_intro_card_keeps_a_why_up_to_its_cap_and_drops_a_longer_one(
    dumps: DumpStore,
):
    at_cap = "x" * intro.MAX_WHY_CHARS
    await dumps.start_dump(USER_ID, RECORDING_ID, BrainDumpInputMode.voice)
    await dumps.update_dump(
        USER_ID,
        RECORDING_ID,
        status=BrainDumpStatus.completed,
        transcript=TRANSCRIPT,
        greeting="You mentioned the weekly order emails.",
        suggestedPrompts=[
            {"title": "Handle the order emails", "prompt": "Do it.", "why": at_cap},
            {"title": "Chase invoices", "prompt": "Do it.", "why": at_cap + "x"},
        ],
    )

    card = await service.get_intro_card(USER_ID)

    assert [(p.title, p.why) for p in card.prompts] == [
        ("Handle the order emails", at_cap),
        ("Chase invoices", None),
    ]


@pytest.mark.asyncio
async def test_intro_card_carries_each_task_s_owner_and_their_name(
    dumps: DumpStore,
):
    await dumps.start_dump(USER_ID, RECORDING_ID, BrainDumpInputMode.voice)
    await dumps.update_dump(
        USER_ID,
        RECORDING_ID,
        status=BrainDumpStatus.completed,
        transcript=TRANSCRIPT,
        greeting="You mentioned the weekly order emails.",
        suggestedPrompts=[
            {
                "title": "Handle the order emails",
                "prompt": "Do it.",
                "expert_template_id": "tpl-maria",
                "expert_name": "Maria",
            },
            {"title": "Chase invoices", "prompt": "Do it."},
        ],
    )

    card = await service.get_intro_card(USER_ID)

    assert [(p.expert_template_id, p.expert_name) for p in card.prompts] == [
        ("tpl-maria", "Maria"),
        (None, None),
    ]


# --- What the plan step waits on -----------------------------------------


async def _until(condition: Any) -> None:
    while not condition():
        await asyncio.sleep(0.01)


def _completed(dumps: DumpStore) -> bool:
    return dumps.row is not None and dumps.row.status == BrainDumpStatus.completed


@pytest.mark.asyncio
async def test_the_plan_is_ready_before_the_provider_picks_finish(
    dumps: DumpStore, mocker: MockerFixture
):
    """The picks are read after the trial, so the plan step never waits on them."""
    release = asyncio.Event()

    async def picks(transcript: str) -> list:
        await release.wait()
        return []

    mocker.patch(
        "backend.api.features.onboarding_dump.recommend.generate_recommendations",
        new=picks,
    )
    await start_voice_take(dumps)
    task = asyncio.create_task(finalize_voice())
    try:
        await asyncio.wait_for(_until(lambda: _completed(dumps)), timeout=_HANG_SECONDS)
        assert dumps.row is not None
        assert dumps.row.recommendedProviders is None
    finally:
        release.set()
        await asyncio.wait_for(task, timeout=_HANG_SECONDS)
    assert dumps.row.recommendedProviders == []


@pytest.mark.asyncio
async def test_the_plan_is_ready_before_the_understanding_is_stored(
    dumps: DumpStore, extraction: dict[str, AsyncMock]
):
    """The extraction feeds Otto's chats, not the plan, so the plan step never
    waits on it; the understanding still lands once it finishes."""
    release = asyncio.Event()

    async def extract(*args: Any, **kwargs: Any) -> BusinessUnderstandingInput:
        await release.wait()
        return BusinessUnderstandingInput.model_construct()

    extraction["extract_business_understanding"].side_effect = extract
    await start_voice_take(dumps)
    task = asyncio.create_task(finalize_voice())
    try:
        await asyncio.wait_for(_until(lambda: _completed(dumps)), timeout=_HANG_SECONDS)
        extraction["upsert_business_understanding"].assert_not_awaited()
    finally:
        release.set()
        await asyncio.wait_for(task, timeout=_HANG_SECONDS)
    extraction["upsert_business_understanding"].assert_awaited_once()


@pytest.mark.asyncio
async def test_a_failed_understanding_write_costs_the_context_not_the_take(
    dumps: DumpStore, extraction: dict[str, AsyncMock], mocker: MockerFixture
):
    extraction["upsert_business_understanding"].side_effect = RuntimeError("db down")
    mocker.patch(
        "backend.api.features.onboarding_dump.intro.generate_intro",
        new=AsyncMock(return_value=("You mentioned the order emails.", [])),
    )
    await start_voice_take(dumps)

    await finalize_voice()

    assert dumps.row is not None
    assert dumps.row.status == BrainDumpStatus.completed
    assert dumps.row.greeting == "You mentioned the order emails."


SETTLED_ROWS = [
    {"id": "0", "title": "Find 25 leads", "prompt": "Find.", "state": "open"}
]
SETTLED_TEAM = {"experts": [], "source": "fallback"}


@pytest.mark.asyncio
async def test_tasks_and_team_stored_while_the_jobs_ran_stand(
    dumps: DumpStore,
    templates: AsyncMock,
    generate_team: AsyncMock,
    greeting: AsyncMock,
    mocker: MockerFixture,
):
    """The plan step settled on the role plan before either job answered: the
    greeting still lands for Home, but the tasks and team the step showed,
    and the trial hires, are not replaced, and there is nothing to rank."""
    generate_team.return_value = FOUR_EXPERTS
    replace_plan = mocker.spy(db, "replace_plan")
    await start_voice_take(dumps)

    async def settle_first(
        transcript: str, **kwargs: Any
    ) -> tuple[str, list[SuggestedPrompt]]:
        assert dumps.row is not None
        dumps.row.suggestedPrompts = SETTLED_ROWS
        dumps.row.recommendedExperts = SETTLED_TEAM
        dumps.row.updatedAt += timedelta(milliseconds=1)
        return "You run a bakery.", GREETING_PROMPTS

    greeting.side_effect = settle_first

    await finalize_voice()

    assert dumps.row is not None
    assert dumps.row.status == BrainDumpStatus.completed
    assert dumps.row.greeting == "You run a bakery."
    assert dumps.row.suggestedPrompts == SETTLED_ROWS
    assert dumps.row.recommendedExperts == SETTLED_TEAM
    replace_plan.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_team_write_that_loses_a_race_is_written_on_the_next_read(
    dumps: DumpStore,
    templates: AsyncMock,
    generate_team: AsyncMock,
    mocker: MockerFixture,
):
    """Another write can land between the team job's read and its write; the
    team goes in on the next read rather than being lost."""
    attempts: list[datetime] = []

    async def lose_once(user_id, recording_id, read_at, team) -> bool:
        attempts.append(read_at)
        if len(attempts) == 1:
            assert dumps.row is not None
            dumps.row.updatedAt += timedelta(milliseconds=1)
        return await dumps.replace_team(user_id, recording_id, read_at, team)

    mocker.patch.object(db, "replace_team", new=lose_once)
    await start_voice_take(dumps)

    await finalize_voice()

    assert len(attempts) == 2
    assert _stored_team(dumps)["source"] == "llm"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "given_up"),
    [
        (BrainDumpStatus.recording_uploaded, True),
        (BrainDumpStatus.transcribed, True),
        (BrainDumpStatus.extracting, False),
        (BrainDumpStatus.completed, False),
        (BrainDumpStatus.failed, False),
    ],
)
async def test_a_take_is_given_up_only_while_no_pipeline_has_run_it(
    dumps: DumpStore, status: BrainDumpStatus, given_up: bool
):
    """A take the pipeline has moved on, finished above all, is never
    knocked out."""
    await dumps.start_dump(USER_ID, RECORDING_ID, BrainDumpInputMode.typed)
    assert dumps.row is not None
    dumps.row.status = status

    assert (
        await service.give_up_unrun_take(USER_ID, RECORDING_ID, "superseded")
        is given_up
    )
    assert dumps.row.status == (BrainDumpStatus.failed if given_up else status)
    if given_up:
        assert dumps.row.errorCode == "superseded"


@pytest.mark.asyncio
async def test_giving_up_a_take_leaves_another_take_on_the_row_alone(
    dumps: DumpStore,
):
    await dumps.start_dump(USER_ID, "rec-newer", BrainDumpInputMode.typed)
    assert dumps.row is not None
    dumps.row.status = BrainDumpStatus.transcribed

    assert not await service.give_up_unrun_take(USER_ID, RECORDING_ID, "superseded")
    assert (dumps.row.recordingId, dumps.row.status) == (
        "rec-newer",
        BrainDumpStatus.transcribed,
    )


INTERVIEW_TAKE = f"{INTERVIEW_RECORDING_PREFIX}session-1"


async def _transcribed_take(dumps: DumpStore, recording_id: str) -> None:
    await dumps.start_dump(USER_ID, recording_id, BrainDumpInputMode.typed)
    await dumps.update_dump(
        USER_ID,
        recording_id,
        status=BrainDumpStatus.transcribed,
        transcript=TRANSCRIPT,
    )


@pytest.mark.asyncio
async def test_an_interview_take_hands_its_words_to_memory_once(
    dumps: DumpStore, memory: AsyncMock
):
    await _transcribed_take(dumps, INTERVIEW_TAKE)

    await service._run_background_jobs(
        USER_ID, INTERVIEW_TAKE, TRANSCRIPT, BrainDumpInputMode.typed
    )

    memory.assert_awaited_once_with(USER_ID, INTERVIEW_TAKE, TRANSCRIPT)


@pytest.mark.asyncio
async def test_a_brain_dump_take_writes_nothing_to_memory(
    dumps: DumpStore, memory: AsyncMock
):
    await _transcribed_take(dumps, RECORDING_ID)

    await service._run_background_jobs(
        USER_ID, RECORDING_ID, TRANSCRIPT, BrainDumpInputMode.typed
    )

    memory.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_interview_take_that_lost_the_claim_writes_nothing_to_memory(
    dumps: DumpStore, memory: AsyncMock
):
    await _transcribed_take(dumps, INTERVIEW_TAKE)
    await dumps.update_dump(USER_ID, INTERVIEW_TAKE, status=BrainDumpStatus.extracting)

    await service._run_background_jobs(
        USER_ID, INTERVIEW_TAKE, TRANSCRIPT, BrainDumpInputMode.typed
    )

    memory.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_failed_memory_write_does_not_fail_the_take(
    dumps: DumpStore, memory: AsyncMock, extraction: dict[str, AsyncMock]
):
    memory.side_effect = RuntimeError("graph unavailable")
    await _transcribed_take(dumps, INTERVIEW_TAKE)

    await service._run_background_jobs(
        USER_ID, INTERVIEW_TAKE, TRANSCRIPT, BrainDumpInputMode.typed
    )

    memory.assert_awaited_once()
    extraction["upsert_business_understanding"].assert_awaited_once()
    assert dumps.row is not None
    assert BrainDumpStatus.failed not in dumps.statuses
    assert dumps.row.errorCode is None


@pytest.mark.asyncio
async def test_a_corrected_interview_take_hands_only_the_edits_to_memory(
    dumps: DumpStore, memory: AsyncMock
):
    await _transcribed_take(dumps, INTERVIEW_TAKE)
    await dumps.update_dump(USER_ID, INTERVIEW_TAKE, status=BrainDumpStatus.completed)
    background = BackgroundTasks()

    response = await interview.correct_the_take(
        USER_ID,
        INTERVIEW_TAKE,
        TRANSCRIPT,
        "  Your customers: wholesale cafes  ",
        background,
        input_mode=BrainDumpInputMode.typed,
        mark_corrected=AsyncMock(return_value=True),
    )
    await background()

    assert response is not None
    assert dumps.row is not None
    assert dumps.row.transcript == f"{TRANSCRIPT}\nYour customers: wholesale cafes"
    memory.assert_awaited_once_with(
        USER_ID, INTERVIEW_TAKE, "Your customers: wholesale cafes"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("corrections", "stated"),
    [
        (
            "Not right: Your tools: Slack\nAlso: Your tools: Notion",
            "Your tools: Notion",
        ),
        ("Not right: Your tools: Slack", None),
    ],
)
async def test_a_card_row_the_person_rejected_stays_out_of_memory(
    dumps: DumpStore, memory: AsyncMock, corrections: str, stated: str | None
):
    await _transcribed_take(dumps, INTERVIEW_TAKE)
    await dumps.update_dump(USER_ID, INTERVIEW_TAKE, status=BrainDumpStatus.completed)
    background = BackgroundTasks()

    await interview.correct_the_take(
        USER_ID,
        INTERVIEW_TAKE,
        TRANSCRIPT,
        corrections,
        background,
        input_mode=BrainDumpInputMode.typed,
        mark_corrected=AsyncMock(return_value=True),
    )
    await background()

    assert dumps.row is not None
    assert dumps.row.transcript == f"{TRANSCRIPT}\n{corrections}"
    if stated is None:
        memory.assert_not_awaited()
    else:
        memory.assert_awaited_once_with(USER_ID, INTERVIEW_TAKE, stated)


@pytest.mark.asyncio
async def test_a_rerun_given_no_edits_writes_nothing_to_memory(
    dumps: DumpStore, memory: AsyncMock
):
    await _transcribed_take(dumps, INTERVIEW_TAKE)
    await dumps.update_dump(USER_ID, INTERVIEW_TAKE, status=BrainDumpStatus.completed)
    background = BackgroundTasks()

    await service.rerun_corrected_take(
        USER_ID,
        INTERVIEW_TAKE,
        f"{TRANSCRIPT} More words.",
        background,
        input_mode=BrainDumpInputMode.typed,
        mark_corrected=AsyncMock(return_value=True),
    )
    await background()

    memory.assert_not_awaited()


# --- The interview the plan's jobs read ----------------------------------

CALL_TAKE = f"{INTERVIEW_RECORDING_PREFIX}{'ab' * 16}"
WHOLESALE_PROPOSAL = "Shall your team start on the Friday wholesale order email?"
INTERVIEW_CONTEXT = plan_context.PlanContext(
    conversation=f"Otto: {WHOLESALE_PROPOSAL}\nPerson: Yes, that sounds right",
    first_task="Draft the Friday wholesale order email",
)
CORRECTION = "Your customers: wholesale cafes"


@pytest.fixture
def plan_jobs(
    mocker: MockerFixture,
    templates: AsyncMock,
    generate_team: AsyncMock,
    greeting: AsyncMock,
    extraction: dict[str, AsyncMock],
) -> dict[str, AsyncMock]:
    """Every job a take runs, each a stand-in that records what it was given."""
    mocker.patch.object(interview, "give_up_the_retired_take", new=AsyncMock())
    return {
        "greeting": greeting,
        "team": generate_team,
        "judge": mocker.patch.object(
            service.plan_job.plan, "judge_plan", new=AsyncMock(return_value=None)
        ),
        "picks": mocker.patch(
            "backend.api.features.onboarding_dump.recommend.generate_recommendations",
            new=AsyncMock(return_value=[]),
        ),
        "extract": extraction["extract_business_understanding"],
    }


async def _first_typed_hand_off(dumps: DumpStore) -> tuple[str, str]:
    background = BackgroundTasks()
    await interview.hand_off_interview_transcript(
        USER_ID, "session-1", TRANSCRIPT, background
    )
    await background()
    return INTERVIEW_TAKE, TRANSCRIPT


async def _owed_typed_hand_off(dumps: DumpStore) -> tuple[str, str]:
    """As an owed hand-off makes it: later, with the corrections it was
    owed with, its jobs run inline rather than after a response."""
    words = interview.with_corrections(TRANSCRIPT, CORRECTION)
    tasks = BackgroundTasks()
    await interview.hand_off_interview_transcript(
        USER_ID, "session-1", words, tasks, memory_words=TRANSCRIPT
    )
    await tasks()
    return INTERVIEW_TAKE, words


async def _call_hand_off(dumps: DumpStore) -> tuple[str, str]:
    background = BackgroundTasks()
    await service.finalize_typed_take(
        USER_ID,
        CALL_TAKE,
        TRANSCRIPT,
        background,
        input_mode=BrainDumpInputMode.voice,
        call_take=True,
    )
    await background()
    return CALL_TAKE, TRANSCRIPT


async def _corrected_rerun(dumps: DumpStore) -> tuple[str, str]:
    await _transcribed_take(dumps, INTERVIEW_TAKE)
    await dumps.update_dump(USER_ID, INTERVIEW_TAKE, status=BrainDumpStatus.completed)
    background = BackgroundTasks()
    await interview.correct_the_take(
        USER_ID,
        INTERVIEW_TAKE,
        TRANSCRIPT,
        CORRECTION,
        background,
        input_mode=BrainDumpInputMode.typed,
        mark_corrected=AsyncMock(return_value=True),
    )
    await background()
    return INTERVIEW_TAKE, f"{TRANSCRIPT}\n{CORRECTION}"


HAND_OFFS = pytest.mark.parametrize(
    "hand_off",
    [_first_typed_hand_off, _owed_typed_hand_off, _call_hand_off, _corrected_rerun],
    ids=["first hand-off", "owed hand-off", "call hand-off", "corrected re-run"],
)


@pytest.mark.asyncio
@HAND_OFFS
async def test_only_the_plan_s_jobs_get_the_interview(
    dumps: DumpStore,
    plan_jobs: dict[str, AsyncMock],
    interview_context: AsyncMock,
    memory: AsyncMock,
    quality_gate: AsyncMock,
    caplog: pytest.LogCaptureFixture,
    hand_off: Any,
):
    interview_context.return_value = INTERVIEW_CONTEXT
    caplog.set_level("DEBUG")

    take, words = await hand_off(dumps)

    interview_context.assert_awaited_once_with(USER_ID, take)
    assert plan_jobs["greeting"].await_args.kwargs["context"] == INTERVIEW_CONTEXT
    assert plan_jobs["team"].await_args.kwargs["context"] == INTERVIEW_CONTEXT
    assert plan_jobs["judge"].await_args.kwargs["context"] == INTERVIEW_CONTEXT
    assert plan_jobs["greeting"].await_args.args == (words,)
    assert plan_jobs["team"].await_args.args == (words,)
    assert plan_jobs["judge"].await_args.args[0] == words
    # Nothing else in the pipeline sees a word of Otto's.
    for job in (plan_jobs["picks"], plan_jobs["extract"], memory, quality_gate):
        assert WHOLESALE_PROPOSAL not in repr(job.await_args_list)
        assert "agreed_first_task" not in repr(job.await_args_list)
    assert WHOLESALE_PROPOSAL not in caplog.text
    assert INTERVIEW_CONTEXT.first_task not in caplog.text
    assert dumps.row is not None
    assert dumps.row.status == BrainDumpStatus.completed


@pytest.mark.asyncio
@HAND_OFFS
@pytest.mark.parametrize(
    "context", [None, INTERVIEW_CONTEXT], ids=["no interview read", "interview read"]
)
async def test_the_understanding_picks_and_memory_get_the_person_s_words_either_way(
    dumps: DumpStore,
    plan_jobs: dict[str, AsyncMock],
    interview_context: AsyncMock,
    memory: AsyncMock,
    hand_off: Any,
    context: plan_context.PlanContext | None,
):
    interview_context.return_value = context

    take, words = await hand_off(dumps)

    plan_jobs["picks"].assert_awaited_once_with(words)
    extracted = plan_jobs["extract"].await_args.args[0]
    assert words in extracted
    assert WHOLESALE_PROPOSAL not in extracted
    for call in memory.await_args_list:
        assert WHOLESALE_PROPOSAL not in repr(call)


@pytest.mark.asyncio
async def test_an_unreadable_interview_plans_from_the_person_s_words_alone(
    dumps: DumpStore,
    plan_jobs: dict[str, AsyncMock],
    interview_context: AsyncMock,
):
    interview_context.return_value = None

    await _first_typed_hand_off(dumps)

    assert plan_jobs["greeting"].await_args.kwargs["context"] is None
    assert plan_jobs["team"].await_args.kwargs["context"] is None
    assert plan_jobs["judge"].await_args.kwargs["context"] is None
    assert dumps.row is not None
    assert dumps.row.status == BrainDumpStatus.completed


@pytest.mark.asyncio
async def test_the_real_read_failing_does_not_fail_the_take(
    dumps: DumpStore,
    plan_jobs: dict[str, AsyncMock],
    interview_context: AsyncMock,
    mocker: MockerFixture,
):
    """The package stubs the read; here the real one runs and its session
    store raises."""
    interview_context.side_effect = real_read_plan_context
    mocker.patch.object(
        plan_context,
        "get_chat_session",
        new=AsyncMock(side_effect=RuntimeError("session store down")),
    )

    await _first_typed_hand_off(dumps)

    assert plan_jobs["greeting"].await_args.kwargs["context"] is None
    assert dumps.row is not None
    assert dumps.row.status == BrainDumpStatus.completed
    assert dumps.row.errorCode is None
