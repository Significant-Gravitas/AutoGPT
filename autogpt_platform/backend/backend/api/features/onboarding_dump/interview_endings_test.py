"""The interview's endings: the one every voice call has, a tester's pick
of the typed one, and the screen's ending."""

from unittest.mock import AsyncMock

import pytest
from pytest_mock import MockerFixture

from backend.api.features.onboarding_dump import interview_endings
from backend.api.features.onboarding_dump.interview_endings import (
    TEXT_ENDINGS,
    VOICE_ENDING,
    InterviewEnding,
)
from backend.data.experiments import Experiment


def test_the_typed_interview_offers_both_endings() -> None:
    assert {ending.value for ending in TEXT_ENDINGS} == {
        "02-profile-card",
        "06-coverage-ring",
    }
    assert TEXT_ENDINGS == set(InterviewEnding)


def test_every_voice_call_ends_on_the_profile_card() -> None:
    assert VOICE_ENDING.value == "02-profile-card"


def test_no_interview_ending_is_an_experiment() -> None:
    keys = {experiment.value for experiment in Experiment}
    assert "onboarding-interview-ending-voice" not in keys
    assert "onboarding-interview-ending-text" not in keys
    assert not hasattr(interview_endings, "experiments")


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


@pytest.mark.parametrize(
    ("pick", "fits"),
    [
        ("02-profile-card", True),
        ("06-coverage-ring", True),
        ("99-an-arm-from-a-later-release", False),
        (None, False),
    ],
)
def test_only_a_typed_ending_fits_the_typed_interview(pick, fits) -> None:
    assert interview_endings.fits_text(pick) is fits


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
async def test_the_screens_ending_reads_no_flag(pick_store, picker):

    await interview_endings.keep_screen_ending("session-1", "06-coverage-ring")
    await interview_endings.screen_ending("session-1")

    picker.assert_not_awaited()
