"""Guards on claiming the one-row-per-user brain dump."""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest
from prisma import Json
from prisma.enums import BrainDumpInputMode, BrainDumpStatus
from prisma.models import OnboardingBrainDump
from pytest_mock import MockerFixture

from backend.api.features.onboarding_dump import db

USER_ID = "user-1"
RECORDING_ID = "rec-1"


def _row(status: BrainDumpStatus, recording_id: str = RECORDING_ID):
    return OnboardingBrainDump.model_construct(
        userId=USER_ID,
        recordingId=recording_id,
        status=status,
        inputMode=BrainDumpInputMode.voice,
        transcript=None,
        errorCode=None,
    )


@pytest.fixture
def upsert(mocker: MockerFixture) -> AsyncMock:
    mock = AsyncMock(return_value=_row(BrainDumpStatus.recording_uploaded))
    mocker.patch.object(
        OnboardingBrainDump, "prisma", MagicMock(return_value=MagicMock(upsert=mock))
    )
    return mock


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status",
    [
        BrainDumpStatus.transcribing,
        BrainDumpStatus.transcribed,
        BrainDumpStatus.extracting,
        BrainDumpStatus.completed,
    ],
)
async def test_the_same_take_is_left_alone_once_it_is_moving(
    mocker: MockerFixture, upsert: AsyncMock, status: BrainDumpStatus
):
    """Recovery replays part 0, and finalize can be retried.

    Both land back here after the dump is already being processed. Left
    unguarded they reset the row to ``recording_uploaded`` underneath the
    running pipeline.
    """
    existing = _row(status)
    mocker.patch.object(db, "get_dump", AsyncMock(return_value=existing))

    result = await db.start_dump(USER_ID, RECORDING_ID, BrainDumpInputMode.voice)

    assert result is existing
    assert result.status == status
    upsert.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_failed_take_is_reclaimed_so_retry_works(
    mocker: MockerFixture, upsert: AsyncMock
):
    mocker.patch.object(
        db, "get_dump", AsyncMock(return_value=_row(BrainDumpStatus.failed))
    )

    await db.start_dump(USER_ID, RECORDING_ID, BrainDumpInputMode.voice)

    upsert.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_new_recording_id_always_claims_the_row(
    mocker: MockerFixture, upsert: AsyncMock
):
    """Re-recording is a new take, even mid-pipeline on the old one."""
    mocker.patch.object(
        db,
        "get_dump",
        AsyncMock(return_value=_row(BrainDumpStatus.extracting, "rec-previous")),
    )

    await db.start_dump(USER_ID, RECORDING_ID, BrainDumpInputMode.voice)

    upsert.assert_awaited_once()
    update = upsert.await_args.kwargs["data"]["update"]
    assert update["recordingId"] == RECORDING_ID
    # ``greetingSeen`` is only ever written True and short-circuits the
    # intro endpoint, so a new take that inherited it would run the whole
    # pipeline for a greeting that can never render.
    assert update["greetingSeen"] is False


EARLIER_CALL_TAKE = "interview-" + "a" * 32
LATER_CALL_TAKE = "interview-" + "b" * 32
TYPED_INTERVIEW_TAKE = "interview-1b4e28ba-2fa1-11d2-883f-0016d3cca427"
PROCESSING = [
    BrainDumpStatus.recording_uploaded,
    BrainDumpStatus.transcribed,
    BrainDumpStatus.extracting,
]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", PROCESSING)
async def test_a_later_calls_take_displaces_an_earlier_calls_in_any_status(
    mocker: MockerFixture, upsert: AsyncMock, status: BrainDumpStatus
):
    """The row named the later call when it started, so the two calls'
    takes are ordered, as two voice uploads are."""
    mocker.patch.object(
        db, "get_dump", AsyncMock(return_value=_row(status, EARLIER_CALL_TAKE))
    )

    await db.start_dump(
        USER_ID, LATER_CALL_TAKE, BrainDumpInputMode.voice, call_take=True
    )

    upsert.assert_awaited_once()
    update = upsert.await_args.kwargs["data"]["update"]
    assert (update["recordingId"], update["greeting"], update["transcript"]) == (
        LATER_CALL_TAKE,
        None,
        None,
    )
    # A call's words were spoken.
    assert update["inputMode"] == BrainDumpInputMode.voice


@pytest.mark.asyncio
@pytest.mark.parametrize("status", PROCESSING)
async def test_a_take_named_like_a_calls_displaces_nothing_unless_a_call_made_it(
    mocker: MockerFixture, upsert: AsyncMock, status: BrainDumpStatus
):
    """The name alone is no proof: only the call's hand-off says its take is
    a call's."""
    existing = _row(status, EARLIER_CALL_TAKE)
    mocker.patch.object(db, "get_dump", AsyncMock(return_value=existing))

    result = await db.start_dump(USER_ID, LATER_CALL_TAKE, BrainDumpInputMode.typed)

    assert result is existing
    upsert.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("status", PROCESSING)
@pytest.mark.parametrize(
    ("taking", "held"),
    [
        ("typed-dump", EARLIER_CALL_TAKE),
        ("typed-dump", RECORDING_ID),
        (LATER_CALL_TAKE, TYPED_INTERVIEW_TAKE),
        (LATER_CALL_TAKE, RECORDING_ID),
        (TYPED_INTERVIEW_TAKE, EARLIER_CALL_TAKE),
    ],
    ids=[
        "typed-over-a-call",
        "typed-over-a-brain-dump",
        "call-over-a-typed-interview",
        "call-over-a-brain-dump",
        "typed-interview-over-a-call",
    ],
)
async def test_no_take_without_a_recording_displaces_a_take_still_processing(
    mocker: MockerFixture,
    upsert: AsyncMock,
    status: BrainDumpStatus,
    taking: str,
    held: str,
):
    """A call's take is ``voice`` as an upload is, and still displaces only
    another call's."""
    existing = _row(status, held)
    mocker.patch.object(db, "get_dump", AsyncMock(return_value=existing))
    call_take = taking == LATER_CALL_TAKE

    result = await db.start_dump(
        USER_ID,
        taking,
        BrainDumpInputMode.voice if call_take else BrainDumpInputMode.typed,
        call_take=call_take,
    )

    assert result is existing
    upsert.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status",
    [BrainDumpStatus.recording_uploaded, BrainDumpStatus.extracting],
)
async def test_a_delayed_typed_finalize_cannot_replace_an_active_take(
    mocker: MockerFixture, upsert: AsyncMock, status: BrainDumpStatus
):
    existing = _row(status, "rec-newer")
    mocker.patch.object(db, "get_dump", AsyncMock(return_value=existing))

    result = await db.start_dump(USER_ID, RECORDING_ID, BrainDumpInputMode.typed)

    assert result is existing
    upsert.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_new_recording_id_clears_every_column_the_last_take_owned(
    mocker: MockerFixture, upsert: AsyncMock
):
    """A new take must not be able to answer with the old take's work.

    There is one row per user, so anything left behind here is served as
    if it belonged to the new recording: ``/recording`` hands back the
    previous audio, ``/intro`` its greeting and transcript,
    ``/recommended-providers`` its picks and ``/recommended-experts`` its
    team — for a take that may never get past its first part.
    """
    mocker.patch.object(
        db,
        "get_dump",
        AsyncMock(return_value=_row(BrainDumpStatus.completed, "rec-previous")),
    )

    await db.start_dump(USER_ID, RECORDING_ID, BrainDumpInputMode.voice)

    update = upsert.await_args.kwargs["data"]["update"]
    assert update["audioPath"] is None
    assert update["mimeType"] is None
    assert update["sizeBytes"] is None
    assert update["durationSecs"] is None
    assert update["transcript"] is None
    assert update["transcriptLang"] is None
    assert update["greeting"] is None
    assert update["recommendedProviders"] == Json(None)
    assert update["recommendedExperts"] == Json(None)
    # Non-nullable with a ``[]`` default, so it is emptied, not nulled.
    assert update["suggestedPrompts"] == Json([])


@pytest.mark.asyncio
async def test_retrying_the_same_take_keeps_what_that_take_produced(
    mocker: MockerFixture, upsert: AsyncMock
):
    """A retry is the same recording, not a replacement for it.

    Re-uploading part 0 after a failed finalize, or finalizing again, has
    to leave the audio and transcript that retry still needs.
    """
    mocker.patch.object(
        db, "get_dump", AsyncMock(return_value=_row(BrainDumpStatus.failed))
    )

    await db.start_dump(USER_ID, RECORDING_ID, BrainDumpInputMode.voice)

    create = upsert.await_args.kwargs["data"]["create"]
    update = upsert.await_args.kwargs["data"]["update"]
    assert create["recommendedProviders"] == Json(None)
    assert create["recommendedExperts"] == Json(None)
    assert set(update) == {
        "recordingId",
        "status",
        "inputMode",
        "errorCode",
        "errorReason",
    }


@pytest.mark.asyncio
async def test_greeting_only_create_sets_recommended_providers(
    upsert: AsyncMock,
):
    await db.mark_greeting_seen(USER_ID)

    create = upsert.await_args.kwargs["data"]["create"]
    assert create["recommendedProviders"] == Json(None)
    assert create["recommendedExperts"] == Json(None)
    assert create["greetingSeen"] is True


@pytest.mark.asyncio
async def test_ownership_is_lost_as_soon_as_another_take_claims_the_row(
    mocker: MockerFixture,
):
    """Guards the one write that is not scoped to a take.

    The business understanding is shared user context, so the background
    job checks this before writing there.
    """
    mocker.patch.object(
        db,
        "get_dump",
        AsyncMock(return_value=_row(BrainDumpStatus.transcribing, "rec-2")),
    )
    assert await db.owns_dump(USER_ID, RECORDING_ID) is False

    mocker.patch.object(db, "get_dump", AsyncMock(return_value=None))
    assert await db.owns_dump(USER_ID, RECORDING_ID) is False

    mocker.patch.object(
        db, "get_dump", AsyncMock(return_value=_row(BrainDumpStatus.transcribing))
    )
    assert await db.owns_dump(USER_ID, RECORDING_ID) is True


@pytest.mark.asyncio
async def test_a_write_for_a_superseded_take_hits_nothing(mocker: MockerFixture):
    """Post-claim writes are scoped to the take that made them.

    One row per user means a second tab's take can own the row by the time
    a long transcription finishes. On ``userId`` alone the old take's
    transcript and greeting land on the new take's row.
    """
    update_many = AsyncMock(return_value=0)
    mocker.patch.object(
        OnboardingBrainDump,
        "prisma",
        MagicMock(return_value=MagicMock(update_many=update_many)),
    )

    updated = await db.update_dump(USER_ID, RECORDING_ID, transcript="anything")

    assert updated is False
    assert update_many.await_args.kwargs["where"] == {
        "userId": USER_ID,
        "recordingId": RECORDING_ID,
    }


@pytest.mark.asyncio
async def test_a_first_take_creates_the_row(mocker: MockerFixture, upsert: AsyncMock):
    mocker.patch.object(db, "get_dump", AsyncMock(return_value=None))

    await db.start_dump(USER_ID, RECORDING_ID, BrainDumpInputMode.voice)

    upsert.assert_awaited_once()


@pytest.mark.asyncio
async def test_clear_audio_paths_nulls_only_the_audio_in_batches(
    mocker: MockerFixture,
):
    update_many = AsyncMock(side_effect=lambda **_: 1)
    mocker.patch.object(
        OnboardingBrainDump,
        "prisma",
        MagicMock(return_value=MagicMock(update_many=update_many)),
    )
    paths = [
        f"gcs://bucket/uploads/users/u{i}/x/brain-dump-r.webm" for i in range(1001)
    ]

    cleared = await db.clear_audio_paths(paths)

    assert cleared == 2
    batches = [call.kwargs for call in update_many.await_args_list]
    assert [len(b["where"]["audioPath"]["in"]) for b in batches] == [1000, 1]
    assert all(b["data"] == {"audioPath": None} for b in batches)


@pytest.mark.asyncio
async def test_clear_audio_paths_with_nothing_to_clear_skips_the_query(
    mocker: MockerFixture,
):
    update_many = AsyncMock()
    mocker.patch.object(
        OnboardingBrainDump,
        "prisma",
        MagicMock(return_value=MagicMock(update_many=update_many)),
    )

    assert await db.clear_audio_paths([]) == 0
    update_many.assert_not_awaited()


_PROMPTS = ([{"title": "Plan\x00 my week"}], [{"title": "Plan my week"}])
_TEAM = ({"name": "Ops\x00 lead"}, {"name": "Ops lead"})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "write, column, value",
    [
        (
            lambda prompts: db.replace_suggested_prompts(
                USER_ID, datetime.now(timezone.utc), prompts
            ),
            "suggestedPrompts",
            _PROMPTS,
        ),
        (
            lambda prompts: db.store_greeting(USER_ID, RECORDING_ID, "Hi", prompts),
            "suggestedPrompts",
            _PROMPTS,
        ),
        (
            lambda prompts: db.replace_plan(
                USER_ID, RECORDING_ID, datetime.now(timezone.utc), prompts, {}
            ),
            "suggestedPrompts",
            _PROMPTS,
        ),
        (
            lambda team: db.replace_team(
                USER_ID, RECORDING_ID, datetime.now(timezone.utc), team
            ),
            "recommendedExperts",
            _TEAM,
        ),
        (
            lambda team: db.replace_plan(
                USER_ID, RECORDING_ID, datetime.now(timezone.utc), [], team
            ),
            "recommendedExperts",
            _TEAM,
        ),
    ],
    ids=[
        "replace_suggested_prompts",
        "store_greeting",
        "replace_plan",
        "replace_team-team",
        "replace_plan-team",
    ],
)
async def test_json_columns_are_stored_without_nul_characters(
    mocker: MockerFixture, write, column, value
):
    """Postgres refuses a NUL inside jsonb text, which failed the whole write."""
    update_many = AsyncMock(return_value=1)
    mocker.patch.object(
        OnboardingBrainDump,
        "prisma",
        MagicMock(return_value=MagicMock(update_many=update_many)),
    )
    sent, kept = value

    await write(sent)

    stored = update_many.await_args.kwargs["data"][column]
    assert isinstance(stored, Json)
    assert stored.data == kept
