"""Changing a call, and marking one as spam."""

from typing import Any

import pytest
from aiohttp import ClientConnectionError

from backend.blocks.callrail._fake_callrail_test import (
    CALL,
    CALL_ID,
    fake_callrail,
    reply,
    run,
)
from backend.blocks.callrail.call_updates import (
    CallRailMarkCallAsSpamBlock,
    CallRailUpdateCallBlock,
)
from backend.util.exceptions import BlockError, BlockExecutionError, BlockUnknownError


async def update(current_note: str | None = None, **inputs) -> tuple[Any, list[str]]:
    """What was sent, if anything, and what the block says it updated."""
    with fake_callrail() as callrail:
        callrail.on(f"GET {CALL}", reply(b'{"note": null}'))
        if current_note is not None:
            callrail.on(f"GET {CALL}", {"note": current_note})
        callrail.on(f"PUT {CALL}", {"id": CALL_ID})
        got = await run(CallRailUpdateCallBlock(), call_id=CALL_ID, **inputs)
        sent = [call["json"] for call in callrail.sent(f"PUT {CALL}")]
    assert len(sent) <= 1
    return (sent[0] if sent else None), got["updated"]


async def test_tags_are_added_to_the_ones_there_unless_told_otherwise():
    sent, updated = await update(tags=[" Quote ", "Quote", ""])
    assert sent == {"tags": ["Quote"], "append_tags": True}
    assert updated == ["tags"]


async def test_tags_can_take_the_place_of_the_ones_there():
    sent, _ = await update(tags=["Quote"], replace_tags=True)
    assert sent == {"tags": ["Quote"], "append_tags": False}


async def test_a_note_goes_below_the_one_already_there():
    sent, _ = await update("Left a message", note="Call back at 3")
    assert sent == {"note": "Left a message\n\nCall back at 3"}


async def test_the_first_note_stands_alone():
    assert (await update(None, note="Call back at 3"))[0] == {"note": "Call back at 3"}


async def test_the_same_note_is_not_added_twice():
    current = "Left a message\r\n\r\nCall back\r\nat 3"
    assert await update(current, note="Call back\nat 3") == (None, [])


async def test_a_note_that_is_only_part_of_a_line_is_still_added():
    sent, _ = await update("Call back at 3 or 4", note="Call back at 3")
    assert sent == {"note": "Call back at 3 or 4\n\nCall back at 3"}


async def test_a_note_can_take_the_place_of_the_one_there():
    sent, _ = await update("Left a message", note="Booked", replace_note=True)
    assert sent == {"note": "Booked"}


@pytest.mark.parametrize(
    ("status", "sent"),
    [("good_lead", "good_lead"), ("not_a_lead", "not_a_lead"), ("not_scored", None)],
)
async def test_a_lead_status_is_set_or_cleared(status: str, sent: str | None):
    assert await update(lead_status=status) == ({"lead_status": sent}, ["lead_status"])


@pytest.mark.parametrize(("value", "sent"), [(1250.5, "1250.50"), (0, "0.00")])
async def test_a_value_is_sent_to_the_cent(value: float, sent: str):
    assert await update(value=value) == ({"value": sent}, ["value"])


@pytest.mark.parametrize(
    ("inputs", "problem"),
    [
        ({}, "Give a note, tags, a lead status or a value"),
        ({"note": " ", "tags": [""]}, "Give a note, tags, a lead status or a value"),
        ({"value": -1}, "value: must be >= 0"),
        ({"value": 1.005}, "more than two decimal places"),
        ({"value": float("nan")}, "less than or equal to 1000000000"),
        ({"value": float("inf")}, "value: must be <= 1000000000"),
        ({"replace_note": True, "tags": ["Quote"]}, "Give the note to put in place"),
        ({"replace_tags": True, "note": "Hi"}, "Give the tags to put in place"),
    ],
)
async def test_a_change_that_makes_no_sense_is_not_sent(
    inputs: dict[str, Any], problem: str
):
    with fake_callrail() as callrail:
        with pytest.raises((BlockError, ValueError), match=problem):
            await run(CallRailUpdateCallBlock(), call_id=CALL_ID, **inputs)
        assert callrail.calls == []


async def test_a_refused_change_shows_callrails_own_reason():
    with fake_callrail() as callrail:
        callrail.on(f"PUT {CALL}", reply({"error": "value is too high"}, 400))
        with pytest.raises(BlockExecutionError, match="value is too high"):
            await run(
                CallRailUpdateCallBlock(), call_id=CALL_ID, lead_status="good_lead"
            )


@pytest.mark.parametrize(
    ("block", "inputs"),
    [
        (CallRailUpdateCallBlock(), {"tags": ["Quote"]}),
        (CallRailMarkCallAsSpamBlock(), {}),
    ],
    ids=["update", "spam"],
)
@pytest.mark.parametrize(
    ("failure", "error"),
    [
        (reply({}, 503), BlockUnknownError),
        (ClientConnectionError("x"), BlockExecutionError),
        (TimeoutError(), BlockExecutionError),
    ],
    ids=["503", "dropped", "timeout"],
)
async def test_a_write_goes_out_once_and_an_unknown_outcome_says_to_check(
    failure, error, block, inputs
):
    with fake_callrail() as callrail:
        callrail.on(f"PUT {CALL}", failure)
        with pytest.raises(error, match="Check the call in CallRail"):
            await run(block, call_id=CALL_ID, **inputs)
        assert len(callrail.sent(f"PUT {CALL}")) == 1


async def test_marking_as_spam_changes_nothing_else():
    with fake_callrail() as callrail:
        callrail.on(f"PUT {CALL}", {"id": CALL_ID})
        got = await run(CallRailMarkCallAsSpamBlock(), call_id=f" {CALL_ID} ")
        [sent] = callrail.sent(f"PUT {CALL}")
    assert sent["json"] == {"spam": True}
    assert got == {"call_id": CALL_ID}
