"""The interview's endings: where each is offered, the voice call's
experiment, a tester's pick and the screen's ending."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock

import pytest
from prisma.errors import PrismaError
from pytest_mock import MockerFixture

from backend.api.features.onboarding_dump import interview_endings
from backend.api.features.onboarding_dump.interview_endings import (
    MODE_ENDINGS,
    VOICE_ENDING_EXPERIMENT,
    InterviewEnding,
    assigned_ending,
)
from backend.data.experiments import Experiment, ExperimentAssignment


def test_every_ending_is_an_arm_of_a_mode() -> None:
    offered = MODE_ENDINGS["text"] | MODE_ENDINGS["voice"]
    assert offered == set(InterviewEnding)


def test_each_mode_offers_exactly_the_arms_that_fit_it() -> None:
    """The variant keys each mode's flag carries."""
    offered = {
        mode: {ending.value for ending in endings}
        for mode, endings in MODE_ENDINGS.items()
    }
    assert offered == {
        "text": {"02-profile-card", "06-coverage-ring"},
        "voice": {"02-profile-card"},
    }


def test_only_the_voice_call_reads_an_ending_experiment() -> None:
    assert VOICE_ENDING_EXPERIMENT is Experiment.ONBOARDING_INTERVIEW_ENDING_VOICE
    assert VOICE_ENDING_EXPERIMENT.value == "onboarding-interview-ending-voice"
    assert "onboarding-interview-ending-text" not in {
        experiment.value for experiment in Experiment
    }


@pytest.mark.asyncio
async def test_an_arm_of_an_earlier_release_is_read_as_stored(
    mocker: MockerFixture,
) -> None:
    """A person enrolled on an arm this code dropped keeps it on their call;
    every arm hands off as the call closes, and the step shows it as
    Default."""
    mocker.patch.object(
        interview_endings.experiments,
        "assign",
        new=AsyncMock(return_value=_assignment("09-first-task")),
    )

    assert await assigned_ending("user-1") == "09-first-task"


def _assignment(variant: str) -> ExperimentAssignment:
    return ExperimentAssignment(
        experiment_key=VOICE_ENDING_EXPERIMENT.value,
        variant=variant,
        source="backend",
        assigned_at=datetime(2026, 11, 3, tzinfo=UTC),
    )


@pytest.mark.asyncio
async def test_a_call_reads_the_voice_experiment(mocker: MockerFixture) -> None:
    assign = mocker.patch.object(
        interview_endings.experiments,
        "assign",
        new=AsyncMock(return_value=_assignment("02-profile-card")),
    )

    assert await assigned_ending("user-1") == "02-profile-card"

    assign.assert_awaited_once_with("user-1", VOICE_ENDING_EXPERIMENT)


@pytest.mark.asyncio
async def test_an_unenrolled_person_has_no_arm(mocker: MockerFixture) -> None:
    mocker.patch.object(
        interview_endings.experiments, "assign", new=AsyncMock(return_value=None)
    )

    assert await assigned_ending("user-1") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [PrismaError("down"), RuntimeError("posthog down")])
async def test_an_arm_that_cannot_be_read_never_holds_up_the_call(
    mocker: MockerFixture, error: Exception
) -> None:
    mocker.patch.object(
        interview_endings.experiments, "assign", new=AsyncMock(side_effect=error)
    )

    assert await assigned_ending("user-1") is None


# ---------- a tester's pick ----------


@pytest.fixture
def picker(mocker: MockerFixture) -> AsyncMock:
    return mocker.patch.object(
        interview_endings,
        "evaluate_feature_flag",
        new=AsyncMock(return_value=(True, True)),
    )


@pytest.fixture
def pick_store(mocker: MockerFixture):
    from fakeredis.aioredis import FakeRedis

    redis = FakeRedis(decode_responses=True)
    mocker.patch.object(
        interview_endings, "get_redis_async", new=AsyncMock(return_value=redis)
    )
    return redis


@pytest.mark.asyncio
async def test_a_testers_typed_pick_is_kept_until_the_close(picker, pick_store):
    await interview_endings.keep_text_pick("user-1", "06-coverage-ring")

    assert await interview_endings.text_pick("user-1") == "06-coverage-ring"


@pytest.mark.asyncio
async def test_default_in_the_picker_forgets_the_pick(picker, pick_store):
    await interview_endings.keep_text_pick("user-1", "06-coverage-ring")
    await interview_endings.keep_text_pick("user-1", None)

    # No pick: the screen decides.
    assert await interview_endings.text_pick("user-1") is None


@pytest.mark.asyncio
async def test_a_pick_is_ignored_while_the_picker_is_off(picker, pick_store):
    picker.return_value = (False, True)

    await interview_endings.keep_text_pick("user-1", "06-coverage-ring")

    assert await pick_store.keys("*") == []
    assert await interview_endings.text_pick("user-1") is None


@pytest.mark.asyncio
async def test_a_pick_kept_while_the_picker_was_on_lapses_once_it_is_off(
    picker, pick_store
):
    await interview_endings.keep_text_pick("user-1", "02-profile-card")
    picker.return_value = (False, True)

    # The screen decides once the picker is off.
    assert await interview_endings.text_pick("user-1") is None


@pytest.mark.asyncio
async def test_a_pick_that_cannot_be_read_leaves_the_screen_to_decide(
    picker, mocker: MockerFixture
):
    mocker.patch.object(
        interview_endings,
        "get_redis_async",
        new=AsyncMock(side_effect=ConnectionError("redis down")),
    )

    assert await interview_endings.text_pick("user-1") is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "pick", "honoured"),
    [
        ("voice", "02-profile-card", True),
        ("voice", "06-coverage-ring", False),
        ("voice", "09-first-task", False),
        ("text", "06-coverage-ring", True),
        ("text", "99-an-arm-from-a-later-release", False),
        ("voice", None, False),
    ],
)
async def test_only_an_arm_that_fits_the_mode_is_honoured(picker, mode, pick, honoured):
    expected = pick if honoured else None
    assert await interview_endings.honoured_pick("user-1", mode, pick) == expected


@pytest.mark.asyncio
async def test_an_unreadable_picker_flag_honours_no_pick(picker):
    picker.side_effect = RuntimeError("flag vendor down")

    assert (
        await interview_endings.honoured_pick("user-1", "voice", "02-profile-card")
        is None
    )


# ---------- the screen's ending ----------


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["06-coverage-ring", "02-profile-card"])
async def test_the_screens_ending_is_kept_for_the_interview(pick_store, ending):
    await interview_endings.keep_screen_ending("session-1", ending)

    assert await interview_endings.screen_ending("session-1") == ending
    assert await interview_endings.screen_ending("session-2") is None


@pytest.mark.asyncio
async def test_the_last_start_before_the_close_decides_the_screens_ending(
    pick_store,
):
    await interview_endings.keep_screen_ending("session-1", "06-coverage-ring")
    await interview_endings.keep_screen_ending("session-1", "02-profile-card")

    assert await interview_endings.screen_ending("session-1") == "02-profile-card"


@pytest.mark.asyncio
@pytest.mark.parametrize("sent", [None, "09-first-task", "", "06-COVERAGE-RING"])
async def test_a_start_that_names_no_typed_ending_keeps_none(pick_store, sent):
    await interview_endings.keep_screen_ending("session-1", "06-coverage-ring")
    await interview_endings.keep_screen_ending("session-1", sent)

    assert await interview_endings.screen_ending("session-1") is None
    assert await pick_store.keys("*") == []


@pytest.mark.asyncio
async def test_a_screens_ending_that_cannot_be_kept_or_read_is_none(
    mocker: MockerFixture,
):
    mocker.patch.object(
        interview_endings,
        "get_redis_async",
        new=AsyncMock(side_effect=ConnectionError("redis down")),
    )

    await interview_endings.keep_screen_ending("session-1", "06-coverage-ring")

    assert await interview_endings.screen_ending("session-1") is None


@pytest.mark.asyncio
async def test_the_screens_ending_reads_no_experiment_and_no_flag(
    pick_store, picker, mocker: MockerFixture
):
    assign = mocker.patch.object(interview_endings.experiments, "assign")

    await interview_endings.keep_screen_ending("session-1", "06-coverage-ring")
    await interview_endings.screen_ending("session-1")

    assign.assert_not_called()
    picker.assert_not_awaited()
