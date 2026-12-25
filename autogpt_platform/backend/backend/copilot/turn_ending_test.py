import pytest

from .markers import append_error_marker
from .model import ChatMessage, ChatSession
from .turn_ending import note_broke_off


@pytest.mark.parametrize("last", ["what the person wrote", "the error"])
def test_only_a_row_of_the_reply_is_noted(last):
    """The person's message isn't unfinished, and an error says so already."""
    chat = ChatSession.new("user-1", dry_run=False)
    chat.messages = [ChatMessage(role="user", content="plan my week", sequence=0)]
    if last == "the error":
        append_error_marker(chat, "The model is down", retryable=False)

    note_broke_off(chat.messages)

    assert chat.messages[-1].metadata is None
    assert not chat.messages[-1].stamps_pending_save


def test_a_turn_that_wrote_nothing_has_nothing_to_note():
    note_broke_off([])
