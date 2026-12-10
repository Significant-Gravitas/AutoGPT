"""The onboarding interview's take rows: the end-reason mapping, and every
write's best effort. What the writes leave in the table is in
``onboarding_interview_takes_db_test.py``."""

import asyncio
import logging
from datetime import UTC, datetime
from typing import get_args
from unittest.mock import AsyncMock, MagicMock

import pytest
from prisma.errors import UniqueViolationError
from pytest_mock import MockerFixture

from backend.copilot.onboarding_interview import InterviewEndReason
from backend.data import onboarding_interview_takes as takes
from backend.data.onboarding_interview_takes import AnswerCounts, take_end_reason
from backend.voice_relay.postcall import CRASHED
from backend.voice_relay.session import EndReason

TAKE_ID = "0f9d311b-79a4-4c43-9d1e-5f1c2b9e0a77"
USER_ID = "user-1"
STARTED = datetime(2026, 12, 6, 9, 0, tzinfo=UTC)
COUNTS = AnswerCounts(answers=2, words=7, answer_words=[3, 4])


@pytest.mark.parametrize(
    "reason, expected",
    [
        ("confirmed", "otto"),
        ("cap", "turn_cap"),
        ("idle", "idle"),
        ("scope", "scope"),
        ("user", "user_done"),
        ("superseded", "superseded"),
    ],
)
def test_each_typed_ending_maps_to_its_take_reason(reason: str, expected: str):
    assert take_end_reason("typed", reason) == expected


@pytest.mark.parametrize(
    "reason, expected",
    [
        ("finished", "otto"),
        ("wall_clock", "clock"),
        ("turn_cap", "turn_cap"),
        ("idle", "idle"),
        ("scope", "scope"),
        ("spend_cap", "spend_cap"),
        ("user_hangup", "hangup"),
        ("superseded", "superseded"),
        ("client_gone", "cut_off"),
        ("vendor_error", "cut_off"),
        ("room_error", "cut_off"),
        ("server_restart", "cut_off"),
        (CRASHED, "cut_off"),
    ],
)
def test_each_call_ending_maps_to_its_take_reason(reason: str, expected: str):
    assert take_end_reason("voice", reason) == expected


def test_every_ending_the_code_has_is_mapped():
    """A reason added to the interview or the relay without a mapping would
    land as ``other``."""
    typed = set(get_args(InterviewEndReason))
    calls = set(get_args(EndReason)) | {CRASHED}

    assert typed <= set(takes.TYPED_END_REASONS)
    assert calls <= set(takes.CALL_END_REASONS)
    assert set(takes.TYPED_END_REASONS.values()) | set(
        takes.CALL_END_REASONS.values()
    ) <= set(get_args(takes.TakeEndReason))


@pytest.mark.parametrize("mode", ["typed", "voice"])
def test_an_ending_the_mapping_does_not_know_is_other(mode):
    assert take_end_reason(mode, "a_later_reason") == "other"


@pytest.fixture
def table(mocker: MockerFixture) -> MagicMock:
    table = MagicMock()
    table.upsert = AsyncMock()
    table.update_many = AsyncMock(return_value=1)
    mocker.patch.object(takes, "_table", return_value=table)
    return table


@pytest.mark.asyncio
async def test_opening_creates_the_row_once_and_changes_nothing_else(
    table: MagicMock,
):
    await takes.open_take(USER_ID, TAKE_ID, mode="typed", started_at=STARTED)

    table.upsert.assert_awaited_once_with(
        where={"takeId": TAKE_ID},
        data={
            "create": {
                "userId": USER_ID,
                "takeId": TAKE_ID,
                "mode": "typed",
                "startedAt": STARTED,
            },
            "update": {},
        },
    )
    table.update_many.assert_not_awaited()


@pytest.mark.asyncio
async def test_two_first_writes_at_once_both_find_the_row(table: MagicMock):
    table.upsert.side_effect = UniqueViolationError(
        {"user_facing_error": {"meta": {"target": "takeId"}}}
    )

    await takes.set_take_counts(
        USER_ID, TAKE_ID, mode="typed", started_at=STARTED, counts=COUNTS
    )

    table.update_many.assert_awaited_once()


@pytest.mark.asyncio
async def test_counts_are_set_as_they_stand_only_while_the_take_runs(
    table: MagicMock,
):
    await takes.set_take_counts(
        USER_ID, TAKE_ID, mode="typed", started_at=STARTED, counts=COUNTS
    )

    table.update_many.assert_awaited_once_with(
        where={"takeId": TAKE_ID, "userId": USER_ID, "endedAt": None},
        data={"answers": 2, "words": 7, "answerWords": {"set": [3, 4]}},
    )


@pytest.mark.asyncio
async def test_the_first_end_recorded_wins(table: MagicMock):
    ended = datetime(2026, 12, 6, 9, 5, tzinfo=UTC)

    await takes.end_take(
        USER_ID,
        TAKE_ID,
        mode="typed",
        started_at=STARTED,
        ended_at=ended,
        end_reason="otto",
        counts=COUNTS,
        first_task_agreed=True,
    )

    table.update_many.assert_awaited_once_with(
        where={"takeId": TAKE_ID, "userId": USER_ID, "endedAt": None},
        data={
            "answers": 2,
            "words": 7,
            "answerWords": {"set": [3, 4]},
            "endedAt": ended,
            "endReason": "otto",
            "firstTaskAgreed": True,
        },
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("end_reason", ["cut_off", None])
async def test_a_calls_transcript_sets_its_counts_and_only_a_missing_end_reason(
    table: MagicMock, end_reason
):
    await takes.settle_call_take(
        USER_ID,
        TAKE_ID,
        started_at=STARTED,
        counts=COUNTS,
        first_task_agreed=False,
        end_reason=end_reason,
    )

    first = table.update_many.await_args_list[0]
    assert first.kwargs == {
        "where": {"takeId": TAKE_ID, "userId": USER_ID},
        "data": {
            "answers": 2,
            "words": 7,
            "answerWords": {"set": [3, 4]},
            "firstTaskAgreed": False,
        },
    }
    if end_reason is None:
        assert table.update_many.await_count == 1
    else:
        assert table.update_many.await_args_list[1].kwargs == {
            "where": {"takeId": TAKE_ID, "userId": USER_ID, "endReason": None},
            "data": {"endReason": end_reason},
        }
    assert table.upsert.await_args.kwargs["data"]["create"]["mode"] == "voice"


@pytest.mark.asyncio
async def test_an_edited_profile_is_edited_whatever_it_was(table: MagicMock):
    await takes.confirm_take_profile(
        USER_ID, TAKE_ID, mode="voice", started_at=STARTED, edited=True
    )

    confirmed_at, profile = table.update_many.await_args_list
    assert confirmed_at.kwargs["where"] == {
        "takeId": TAKE_ID,
        "userId": USER_ID,
        "profileConfirmedAt": None,
    }
    assert profile.kwargs == {
        "where": {"takeId": TAKE_ID, "userId": USER_ID},
        "data": {"profile": "edited"},
    }


@pytest.mark.asyncio
async def test_an_unchanged_profile_never_replaces_an_edited_one(table: MagicMock):
    await takes.confirm_take_profile(
        USER_ID, TAKE_ID, mode="typed", started_at=STARTED, edited=False
    )

    _, profile = table.update_many.await_args_list
    assert profile.kwargs == {
        "where": {"takeId": TAKE_ID, "userId": USER_ID, "profile": None},
        "data": {"profile": "unchanged"},
    }


def _writes():
    return {
        "open": lambda: takes.open_take(
            USER_ID, TAKE_ID, mode="typed", started_at=STARTED
        ),
        "counts": lambda: takes.set_take_counts(
            USER_ID, TAKE_ID, mode="typed", started_at=STARTED, counts=COUNTS
        ),
        "end": lambda: takes.end_take(
            USER_ID,
            TAKE_ID,
            mode="voice",
            started_at=STARTED,
            ended_at=STARTED,
            end_reason="hangup",
            counts=COUNTS,
            first_task_agreed=False,
        ),
        "transcript": lambda: takes.settle_call_take(
            USER_ID,
            TAKE_ID,
            started_at=STARTED,
            counts=COUNTS,
            first_task_agreed=True,
            end_reason="cut_off",
        ),
        "profile": lambda: takes.confirm_take_profile(
            USER_ID, TAKE_ID, mode="typed", started_at=STARTED, edited=True
        ),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("write", list(_writes()))
async def test_a_write_that_fails_is_logged_and_never_raised(
    table: MagicMock, caplog: pytest.LogCaptureFixture, write: str
):
    table.upsert.side_effect = ConnectionError("database is down")

    with caplog.at_level(logging.WARNING):
        await _writes()[write]()

    assert f"take {TAKE_ID[:12]}:" in caplog.text
    assert TAKE_ID not in caplog.text
    assert "ConnectionError" in caplog.text
    assert "database is down" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("write", list(_writes()))
async def test_a_write_that_hangs_is_given_up_and_logged(
    table: MagicMock,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    write: str,
):
    monkeypatch.setattr(takes, "TAKE_WRITE_TIMEOUT_S", 0.01)
    never = asyncio.Event()

    async def hang(**_):
        await never.wait()

    table.upsert.side_effect = hang

    with caplog.at_level(logging.WARNING):
        await _writes()[write]()

    assert "TimeoutError" in caplog.text
