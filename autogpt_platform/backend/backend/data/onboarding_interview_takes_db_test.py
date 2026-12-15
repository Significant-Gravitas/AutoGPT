"""The onboarding interview's take rows, against the real database.

Needs the database (``server`` starts the test stack). A mocked Prisma client
can't show which writes a conditional update leaves alone.
"""

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from prisma.models import OnboardingInterviewTake, User

from backend.data import onboarding_interview_takes as takes
from backend.data.onboarding_interview_takes import AnswerCounts
from backend.util.test import SpinTestServer

STARTED = datetime(2026, 12, 6, 9, 0, tzinfo=UTC)
ENDED = STARTED + timedelta(minutes=4)


@pytest.fixture
async def new_user(server: SpinTestServer):
    user_id = f"onboarding-take-{uuid.uuid4()}"
    await User.prisma().create(data={"id": user_id, "email": f"{user_id}@example.com"})
    yield user_id
    await User.prisma().delete_many(where={"id": user_id})


def _counts(*words: int) -> AnswerCounts:
    return AnswerCounts(answers=len(words), words=sum(words), answer_words=list(words))


async def _row(take_id: str) -> OnboardingInterviewTake:
    return await OnboardingInterviewTake.prisma().find_unique_or_raise(
        where={"takeId": take_id}
    )


async def _end(user_id: str, take_id: str, reason, counts: AnswerCounts, **kw):
    await takes.end_take(
        user_id,
        take_id,
        mode=kw.get("mode", "typed"),
        started_at=STARTED,
        ended_at=kw.get("ended_at", ENDED),
        end_reason=reason,
        counts=counts,
        first_task_agreed=kw.get("first_task_agreed", True),
    )


async def test_a_typed_take_is_created_once_when_first_opened(new_user: str):
    take_id = str(uuid.uuid4())

    await takes.open_take(new_user, take_id, mode="typed", started_at=STARTED)
    await takes.open_take(
        new_user, take_id, mode="typed", started_at=STARTED + timedelta(hours=1)
    )

    rows = await OnboardingInterviewTake.prisma().find_many(where={"userId": new_user})
    assert [(row.takeId, row.mode, row.startedAt) for row in rows] == [
        (take_id, "typed", STARTED)
    ]
    assert (rows[0].endedAt, rows[0].endReason, rows[0].answers) == (None, None, 0)
    assert (rows[0].firstTaskAgreed, rows[0].profile) == (None, None)


async def test_counts_follow_each_accepted_message_and_stop_at_the_end(
    new_user: str,
):
    take_id = str(uuid.uuid4())
    await takes.open_take(new_user, take_id, mode="typed", started_at=STARTED)

    for counts in (_counts(5), _counts(5, 3)):
        await takes.set_take_counts(
            new_user, take_id, mode="typed", started_at=STARTED, counts=counts
        )
    abandoned = await _row(take_id)
    await _end(new_user, take_id, "otto", _counts(5, 3, 2))
    await takes.set_take_counts(
        new_user, take_id, mode="typed", started_at=STARTED, counts=_counts(9)
    )

    ended = await _row(take_id)
    assert (abandoned.answers, abandoned.words, abandoned.answerWords) == (
        2,
        8,
        [5, 3],
    )
    assert (ended.answers, ended.words, ended.answerWords) == (3, 10, [5, 3, 2])
    assert (ended.endReason, ended.endedAt, ended.firstTaskAgreed) == (
        "otto",
        ENDED,
        True,
    )


async def test_a_second_close_changes_nothing(new_user: str):
    take_id = str(uuid.uuid4())
    await _end(new_user, take_id, "user_done", _counts(4))

    await _end(
        new_user,
        take_id,
        "superseded",
        _counts(4, 4),
        ended_at=ENDED + timedelta(minutes=1),
        first_task_agreed=False,
    )

    row = await _row(take_id)
    assert (row.endReason, row.endedAt, row.answers, row.firstTaskAgreed) == (
        "user_done",
        ENDED,
        1,
        True,
    )


async def test_a_call_is_recorded_at_its_end_then_again_at_its_transcript(
    new_user: str,
):
    call_id = uuid.uuid4().hex
    await _end(
        new_user,
        call_id,
        "hangup",
        _counts(3, 1),
        mode="voice",
        first_task_agreed=False,
    )
    at_end = await _row(call_id)

    await takes.settle_call_take(
        new_user,
        call_id,
        started_at=STARTED + timedelta(hours=1),
        counts=_counts(4, 2, 6),
        first_task_agreed=True,
        end_reason="cut_off",
    )

    row = await _row(call_id)
    assert (at_end.mode, at_end.answers, at_end.endReason) == ("voice", 2, "hangup")
    assert (row.answers, row.words, row.answerWords) == (3, 12, [4, 2, 6])
    assert (row.firstTaskAgreed, row.endReason, row.startedAt) == (
        True,
        "hangup",
        STARTED,
    )


async def test_a_call_whose_server_died_gets_its_end_reason_from_its_transcript(
    new_user: str,
):
    call_id = uuid.uuid4().hex

    await takes.settle_call_take(
        new_user,
        call_id,
        started_at=STARTED,
        counts=_counts(2),
        first_task_agreed=False,
        end_reason="cut_off",
    )

    row = await _row(call_id)
    assert (row.mode, row.endReason, row.endedAt, row.answers) == (
        "voice",
        "cut_off",
        None,
        1,
    )


@pytest.mark.parametrize("edited, profile", [(False, "unchanged"), (True, "edited")])
async def test_a_confirmed_profile_is_recorded_once_with_or_without_edits(
    new_user: str, edited: bool, profile: str
):
    take_id = str(uuid.uuid4())
    await takes.open_take(new_user, take_id, mode="typed", started_at=STARTED)

    await takes.confirm_take_profile(
        new_user, take_id, mode="typed", started_at=STARTED, edited=edited
    )
    first = await _row(take_id)
    await takes.confirm_take_profile(
        new_user, take_id, mode="typed", started_at=STARTED, edited=edited
    )

    row = await _row(take_id)
    assert first.profile == profile
    assert first.profileConfirmedAt is not None
    assert (row.profile, row.profileConfirmedAt) == (
        profile,
        first.profileConfirmedAt,
    )


async def test_an_edited_profile_stays_edited(new_user: str):
    take_id = str(uuid.uuid4())

    await takes.confirm_take_profile(
        new_user, take_id, mode="voice", started_at=STARTED, edited=True
    )
    await takes.confirm_take_profile(
        new_user, take_id, mode="voice", started_at=STARTED, edited=False
    )

    assert (await _row(take_id)).profile == "edited"


async def test_an_unchanged_profile_becomes_edited_once_it_is(new_user: str):
    take_id = str(uuid.uuid4())

    await takes.confirm_take_profile(
        new_user, take_id, mode="voice", started_at=STARTED, edited=False
    )
    await takes.confirm_take_profile(
        new_user, take_id, mode="voice", started_at=STARTED, edited=True
    )

    assert (await _row(take_id)).profile == "edited"


async def test_a_take_goes_with_its_user(new_user: str):
    take_id = str(uuid.uuid4())
    await takes.open_take(new_user, take_id, mode="typed", started_at=STARTED)

    await User.prisma().delete_many(where={"id": new_user})

    assert (
        await OnboardingInterviewTake.prisma().find_unique(where={"takeId": take_id})
        is None
    )
