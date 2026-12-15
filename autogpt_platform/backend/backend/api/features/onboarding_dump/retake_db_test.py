"""A new take after a finished one, against Postgres.

``service_test.py`` runs the service on an in-memory copy of ``start_dump``'s
rules, so only the database shows which takes the real claim lets through.
"""

import asyncio
import io
import uuid
from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from fastapi import BackgroundTasks, HTTPException, UploadFile
from prisma import Json
from prisma.enums import BrainDumpInputMode, BrainDumpStatus
from prisma.models import User
from pytest_mock import MockerFixture
from starlette.datastructures import Headers

from backend.api.features.onboarding_dump import db, routes, service
from backend.data import redis_client

TYPED_TEXT = "I run a bakery and spend Mondays reconciling supplier invoices."


@pytest_asyncio.fixture(loop_scope="session")
async def user_id(server) -> AsyncGenerator[str, None]:
    user_id = str(uuid.uuid4())
    await User.prisma().create(data={"id": user_id, "email": f"{user_id}@example.com"})
    yield user_id
    await User.prisma().delete(where={"id": user_id})


@pytest.fixture(autouse=True)
def admitted(mocker: MockerFixture) -> None:
    mocker.patch.object(service, "enforce_personalization_budget", new=AsyncMock())
    mocker.patch(
        "backend.api.features.onboarding_dump.quality.check_transcript_quality",
        new=AsyncMock(return_value=None),
    )


async def test_a_typed_take_after_a_skip_is_processed(user_id: str):
    await service.finalize_skipped_dump(user_id, "rec-skip")
    tasks = BackgroundTasks()

    response = await service.finalize_typed_dump(
        user_id, "rec-typed", TYPED_TEXT, tasks
    )

    assert response.status == BrainDumpStatus.transcribed
    assert len(tasks.tasks) == 1
    dump = await db.get_dump(user_id)
    assert dump is not None
    assert (dump.recordingId, dump.inputMode, dump.transcript) == (
        "rec-typed",
        BrainDumpInputMode.typed,
        TYPED_TEXT,
    )

    repeat = BackgroundTasks()
    again = await service.finalize_typed_dump(user_id, "rec-typed", TYPED_TEXT, repeat)
    assert again.status == BrainDumpStatus.transcribed
    assert repeat.tasks == []


async def test_a_typed_take_displaces_a_skip_whose_tool_plan_is_still_running(
    user_id: str,
):
    await db.start_dump(user_id, "rec-skip", BrainDumpInputMode.skipped)
    assert await db.claim_transition(
        user_id,
        "rec-skip",
        expected=BrainDumpStatus.recording_uploaded,
        new=BrainDumpStatus.extracting,
    )
    tasks = BackgroundTasks()

    response = await service.finalize_typed_dump(
        user_id, "rec-typed", TYPED_TEXT, tasks
    )

    assert response.status == BrainDumpStatus.transcribed
    assert len(tasks.tasks) == 1
    dump = await db.get_dump(user_id)
    assert dump is not None
    assert (dump.recordingId, dump.inputMode, dump.transcript) == (
        "rec-typed",
        BrainDumpInputMode.typed,
        TYPED_TEXT,
    )


async def test_a_skip_after_a_completed_take_replaces_it(user_id: str):
    await _completed_typed_take(user_id, "rec-typed")

    await service.finalize_skipped_dump(user_id, "rec-skip")

    dump = await db.get_dump(user_id)
    assert dump is not None
    assert (dump.recordingId, dump.status, dump.inputMode) == (
        "rec-skip",
        BrainDumpStatus.completed,
        BrainDumpInputMode.skipped,
    )
    assert dump.transcript is None
    assert dump.greeting is None
    assert dump.recommendedExperts is None


async def test_a_skip_after_an_abandoned_upload_lets_the_next_take_through(
    user_id: str, mocker: MockerFixture
):
    """Part 0 claimed the row, a later part never arrived, and the user skipped."""
    mocker.patch.object(routes.storage, "discard_parts", new=AsyncMock())
    await db.start_dump(user_id, "rec-voice", BrainDumpInputMode.voice)

    await routes.discard_brain_dump(user_id=user_id, recording_id="rec-voice")
    await service.finalize_skipped_dump(user_id, "rec-skip")

    skipped = await db.get_dump(user_id)
    assert skipped is not None
    assert (skipped.recordingId, skipped.inputMode) == (
        "rec-skip",
        BrainDumpInputMode.skipped,
    )
    response = await service.finalize_typed_dump(
        user_id, "rec-typed", TYPED_TEXT, BackgroundTasks()
    )
    assert response.status == BrainDumpStatus.transcribed


async def test_an_abandoned_upload_is_closed_even_when_its_buffer_cannot_be_dropped(
    user_id: str, mocker: MockerFixture
):
    mocker.patch.object(
        routes.storage, "discard_parts", new=AsyncMock(side_effect=OSError("redis"))
    )
    await db.start_dump(user_id, "rec-voice", BrainDumpInputMode.voice)

    with pytest.raises(OSError):
        await routes.discard_brain_dump(user_id=user_id, recording_id="rec-voice")

    dump = await db.get_dump(user_id)
    assert dump is not None
    assert (dump.status, dump.errorCode) == (BrainDumpStatus.failed, "discarded")


async def test_a_late_first_part_of_a_skipped_take_cannot_reopen_it(user_id: str):
    """Part 0 was still on the wire when the user skipped, and lands afterwards."""
    await routes.discard_brain_dump(user_id=user_id, recording_id="rec-voice")
    await service.finalize_skipped_dump(user_id, "rec-skip")

    with pytest.raises(HTTPException) as refused:
        await _upload_part(user_id, "rec-voice")

    assert refused.value.status_code == 409
    dump = await db.get_dump(user_id)
    assert dump is not None
    assert (dump.recordingId, dump.inputMode) == (
        "rec-skip",
        BrainDumpInputMode.skipped,
    )


async def test_a_skipped_take_resent_from_the_browser_starts_again(user_id: str):
    """Back from Hire, then "Use that recording", sends the discarded take on purpose."""
    await routes.discard_brain_dump(user_id=user_id, recording_id="rec-voice")
    await service.finalize_skipped_dump(user_id, "rec-skip")

    await _upload_part(user_id, "rec-voice", resent=True)

    dump = await db.get_dump(user_id)
    assert dump is not None
    assert (dump.recordingId, dump.status) == (
        "rec-voice",
        BrainDumpStatus.recording_uploaded,
    )


@pytest.mark.parametrize(
    ("part_index", "claim", "resent"),
    [
        (0, (db, "start_dump"), False),
        (0, (routes.storage, "claim_recording_slot"), False),
        (1, (routes.storage, "append_part"), False),
        (1, (routes.storage, "append_part"), True),
    ],
    ids=[
        "first part, before the row",
        "first part, before its slot",
        "next part",
        "next part, resent",
    ],
)
async def test_a_late_part_landing_after_the_discard_gives_back_what_it_claimed(
    user_id: str,
    mocker: MockerFixture,
    part_index: int,
    claim: tuple[object, str],
    resent: bool,
):
    """The part passed its discard check just before the user threw the take away,
    and gives back the row, the buffer and the open-recording slot it then takes.
    A part resending the take on purpose keeps its buffer, and the slot with it."""
    upload, resume = await _late_part_held_before(
        user_id, mocker, claim, part_index, resent
    )

    await routes.discard_brain_dump(user_id=user_id, recording_id="rec-voice")
    resume.set()

    assert await _status_of(upload) == (200 if resent else 409)
    redis = await redis_client.get_redis_async()
    live = routes.storage._live_recordings_key(user_id)
    buffered = await routes.storage.buffered_size(user_id, "rec-voice") > 0
    held = await redis.zscore(live, "rec-voice") is not None
    await routes.storage.discard_parts(user_id, "rec-voice")
    assert (buffered, held) == (resent, resent)
    response = await service.finalize_typed_dump(
        user_id, "rec-typed", TYPED_TEXT, BackgroundTasks()
    )
    assert response.status == BrainDumpStatus.transcribed


async def test_a_resent_part_written_mid_discard_keeps_its_buffer_counted(
    user_id: str, mocker: MockerFixture
):
    """The discard drops the slot before the buffer, so a part that writes and
    claims between the two can leave a slot with no buffer, never the reverse."""
    upload, resume = await _late_part_held_before(
        user_id, mocker, (routes.storage, "append_part"), part_index=1, resent=True
    )
    redis = await redis_client.get_redis_async()
    halfway, finish_discard = asyncio.Event(), asyncio.Event()
    held_delete, held_zrem = _hold_the_first_to_return(
        redis.delete, redis.zrem, reached=halfway, resume=finish_discard
    )
    mocker.patch.object(redis, "delete", new=held_delete)
    mocker.patch.object(redis, "zrem", new=held_zrem)

    discard = asyncio.create_task(
        routes.discard_brain_dump(user_id=user_id, recording_id="rec-voice")
    )
    try:
        await asyncio.wait_for(halfway.wait(), timeout=5)
        resume.set()
        status = await _status_of(upload)
    finally:
        resume.set()
        finish_discard.set()
        await discard

    buffered = await routes.storage.buffered_size(user_id, "rec-voice") > 0
    live = routes.storage._live_recordings_key(user_id)
    held = await redis.zscore(live, "rec-voice") is not None
    await routes.storage.discard_parts(user_id, "rec-voice")
    assert status == 200
    assert held or not buffered


async def test_a_late_first_part_claiming_the_row_mid_discard_gives_it_back(
    user_id: str, mocker: MockerFixture
):
    upload, claim_row = await _late_part_held_before(user_id, mocker)
    halfway, finish_discard = asyncio.Event(), asyncio.Event()
    held_mark, held_claim = _hold_the_first_to_return(
        routes.storage.mark_discarded,
        routes.db.claim_transition,
        reached=halfway,
        resume=finish_discard,
    )
    mocker.patch.object(routes.storage, "mark_discarded", new=held_mark)
    mocker.patch.object(routes.db, "claim_transition", new=held_claim)

    discard = asyncio.create_task(
        routes.discard_brain_dump(user_id=user_id, recording_id="rec-voice")
    )
    await asyncio.wait_for(halfway.wait(), timeout=5)
    claim_row.set()
    try:
        status = await _status_of(upload)
    finally:
        finish_discard.set()
        await discard

    assert status == 409
    response = await service.finalize_typed_dump(
        user_id, "rec-typed", TYPED_TEXT, BackgroundTasks()
    )
    assert response.status == BrainDumpStatus.transcribed


# Another tab's take may be the one running, so neither kind of new take
# can reset it.
@pytest.mark.parametrize("second", ["typed", "skipped"])
async def test_a_new_take_cannot_displace_one_still_being_processed(
    user_id: str, second: str
):
    await service.finalize_typed_dump(
        user_id, "rec-first", TYPED_TEXT, BackgroundTasks()
    )
    tasks = BackgroundTasks()

    if second == "typed":
        response = await service.finalize_typed_dump(
            user_id, "rec-second", "Something else entirely.", tasks
        )
        assert response.error_code == "superseded"
    else:
        await service.finalize_skipped_dump(user_id, "rec-second")

    assert tasks.tasks == []
    dump = await db.get_dump(user_id)
    assert dump is not None
    assert (dump.recordingId, dump.status, dump.transcript) == (
        "rec-first",
        BrainDumpStatus.transcribed,
        TYPED_TEXT,
    )


@pytest.mark.parametrize(
    "status", [BrainDumpStatus.transcribed, BrainDumpStatus.extracting]
)
async def test_a_retired_take_still_in_the_pipeline_gives_the_row_up_to_the_new_one(
    user_id: str, status: BrainDumpStatus
):
    await service.finalize_typed_dump(
        user_id, "interview-earlier", TYPED_TEXT, BackgroundTasks()
    )
    await db.update_dump(user_id, "interview-earlier", status=status)

    assert await service.give_up_retired_take(
        user_id, "interview-earlier", db.SUPERSEDED_TAKE
    )
    assert not await db.owns_dump(user_id, "interview-earlier")
    tasks = BackgroundTasks()
    response = await service.finalize_typed_dump(
        user_id, "interview-new", "I run a flower shop.", tasks
    )

    assert response.status == BrainDumpStatus.transcribed
    assert len(tasks.tasks) == 1
    dump = await db.get_dump(user_id)
    assert dump is not None
    assert (dump.recordingId, dump.status) == (
        "interview-new",
        BrainDumpStatus.transcribed,
    )


async def test_a_finished_take_is_never_given_up_as_retired(user_id: str):
    await _completed_typed_take(user_id, "interview-earlier")

    assert not await service.give_up_retired_take(
        user_id, "interview-earlier", db.SUPERSEDED_TAKE
    )
    dump = await db.get_dump(user_id)
    assert dump is not None and dump.status == BrainDumpStatus.completed


async def test_queued_jobs_of_a_take_given_up_do_not_claim_it(
    user_id: str, mocker: MockerFixture
):
    await service.finalize_typed_dump(
        user_id, "interview-earlier", TYPED_TEXT, BackgroundTasks()
    )
    assert await service.give_up_unrun_take(
        user_id, "interview-earlier", db.SUPERSEDED_TAKE
    )
    understanding = mocker.patch.object(
        service, "upsert_business_understanding", new=AsyncMock()
    )

    await service._run_background_jobs(
        user_id, "interview-earlier", TYPED_TEXT, BrainDumpInputMode.typed
    )

    understanding.assert_not_awaited()
    dump = await db.get_dump(user_id)
    assert dump is not None
    assert (dump.status, dump.errorCode) == (
        BrainDumpStatus.failed,
        db.SUPERSEDED_TAKE,
    )


async def _completed_typed_take(user_id: str, recording_id: str) -> None:
    await db.start_dump(user_id, recording_id, BrainDumpInputMode.typed)
    await db.update_dump(
        user_id,
        recording_id,
        status=BrainDumpStatus.completed,
        transcript=TYPED_TEXT,
        greeting="You run a bakery.",
        recommendedExperts=Json({"experts": []}),
    )


async def _upload_part(
    user_id: str, recording_id: str, resent: bool = False, part_index: int = 0
):
    part = UploadFile(
        file=io.BytesIO(b"opus"), headers=Headers({"content-type": "audio/webm"})
    )
    return await routes.upload_brain_dump_part(
        user_id=user_id,
        file=part,
        recording_id=recording_id,
        part_index=part_index,
        resent=resent,
    )


async def _late_part_held_before(
    user_id: str,
    mocker: MockerFixture,
    claim: tuple[object, str] = (db, "start_dump"),
    part_index: int = 0,
    resent: bool = False,
) -> tuple[asyncio.Task, asyncio.Event]:
    """Upload a part of ``rec-voice`` and hold it just before ``claim``, by
    default part 0 before the row's."""
    checked, claim_row = asyncio.Event(), asyncio.Event()
    owner, name = claim
    real_claim = getattr(owner, name)

    async def held_claim(*args, **kwargs):
        checked.set()
        await claim_row.wait()
        return await real_claim(*args, **kwargs)

    mocker.patch.object(owner, name, new=held_claim)
    upload = asyncio.create_task(
        _upload_part(user_id, "rec-voice", resent=resent, part_index=part_index)
    )
    await asyncio.wait_for(checked.wait(), timeout=5)
    return upload, claim_row


def _hold_the_first_to_return(*calls, reached: asyncio.Event, resume: asyncio.Event):
    """Wrap ``calls`` so whichever of them returns first waits for ``resume``."""
    returned = 0

    def wrap(real):
        async def held(*args, **kwargs):
            nonlocal returned
            result = await real(*args, **kwargs)
            returned += 1
            if returned == 1:
                reached.set()
                await resume.wait()
            return result

        return held

    return [wrap(call) for call in calls]


async def _status_of(upload: asyncio.Task) -> int:
    try:
        await upload
    except HTTPException as refused:
        return refused.status_code
    return 200
