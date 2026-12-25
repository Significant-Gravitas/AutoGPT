import pytest

from .hidden_rows import HIDDEN_FROM_MODEL_KEY
from .markers import append_error_marker
from .model import ChatMessage, ChatSession
from .stream_registry import CANCELLED_MESSAGE
from .turn_ending import how_it_ended, note_broke_off
from .turn_queue import _refusal

_ASKED = ChatMessage(role="user", content="plan my week", sequence=0)
_CARD = '{"type": "approval_required", "review_id": "r1"}'

# What a turn wrote, by the row it left last.
_WRITTEN = {
    "its reply": [("assistant", "Here is your week")],
    "a call's result": [("assistant", ""), ("tool", "{}")],
    "a card": [("assistant", ""), ("tool", _CARD)],
    "a message it took up": [
        ("assistant", ""),
        ("tool", "{}"),
        ("user", "only Monday"),
    ],
    "a thought": [("assistant", "Here is your week"), ("reasoning", "hm")],
    "only a thought": [("reasoning", "hm")],
}


def _rows(ends_on: str, *, duration_ms: int | None = None) -> list[ChatMessage]:
    """The turn's rows. The duration goes where ``set_turn_duration`` puts it: on the
    last reply row."""
    rows = [ChatMessage(role=r, content=text) for r, text in _WRITTEN[ends_on]]
    for row in rows:
        if row.role == "assistant" and not row.content:
            row.tool_calls = [{"id": "a"}]
    replies = [row for row in rows if row.role == "assistant"]
    if replies:
        replies[-1].duration_ms = duration_ms
    return rows


def _notice() -> ChatMessage:
    return ChatMessage(
        role="assistant",
        content="A run was skipped",
        metadata={HIDDEN_FROM_MODEL_KEY: True},
    )


@pytest.mark.parametrize("notice", ["none", "during the turn", "after the turn"])
@pytest.mark.parametrize("has_duration", [False, True])
@pytest.mark.parametrize("ends_on", list(_WRITTEN))
def test_a_turn_that_broke_off_is_never_anything_else(ends_on, has_duration, notice):
    """Also when a later turn's duration landed on its last reply."""
    written = _rows(ends_on, duration_ms=5 if has_duration else None)
    if notice == "during the turn":
        written.append(_notice())

    note_broke_off(written)

    after = [_notice()] if notice == "after the turn" else []
    assert how_it_ended([_ASKED, *written, *after]) == "broke off"


@pytest.mark.parametrize("notice", [False, True])
@pytest.mark.parametrize(
    "ends_on, with_duration",
    [
        ("its reply", "well"),
        ("a call's result", "well"),
        ("a card", "well"),
        ("a thought", "well"),
        # Its answer to that message is missing.
        ("a message it took up", "unknown"),
        ("only a thought", "unknown"),
    ],
)
def test_a_turn_ended_well_only_when_its_duration_says_so(
    ends_on, with_duration, notice
):
    after = [_notice()] if notice else []

    for duration_ms, ending in ((None, "unknown"), (5, with_duration)):
        rows = [_ASKED, *_rows(ends_on, duration_ms=duration_ms), *after]
        assert how_it_ended(rows) == ending


@pytest.mark.parametrize(
    "marker, ending",
    [(CANCELLED_MESSAGE, "stopped"), ("The model is down", "broke off")],
)
def test_a_marker_says_how_it_ended(marker, ending):
    chat = ChatSession.new("user-1", dry_run=False)
    chat.messages = [_ASKED, *_rows("its reply", duration_ms=5)]
    append_error_marker(chat, marker, retryable=False)

    note_broke_off(chat.messages)

    assert how_it_ended([*chat.messages, _notice()]) == ending
    assert not chat.messages[-1].metadata
    assert not chat.messages[-1].stamps_pending_save


def test_a_turn_refused_in_the_queue():
    note = ChatMessage(role="assistant", content="No credits", metadata=_refusal("t"))

    assert how_it_ended([_ASKED, note, _notice()]) == "refused"


def test_the_note_is_of_its_own_turn_only():
    broken = _rows("its reply")
    note_broke_off(broken)
    after = [_ASKED, *_rows("its reply", duration_ms=5)]

    assert how_it_ended([_ASKED, *broken, *after]) == "well"


def test_a_turn_that_wrote_nothing_has_nothing_to_note():
    note_broke_off([])
