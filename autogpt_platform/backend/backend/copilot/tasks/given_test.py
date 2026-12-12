"""Work one chat gives another, read from the row that brought it (pure)."""

import pytest

from backend.copilot.tasks.chat_rows_fixtures import assistant_row, user_row
from backend.copilot.tasks.given import sent_from
from backend.copilot.tasks.opening import work_text


def test_work_sent_from_another_chat_is_known_by_its_sender():
    sent = user_row(0, "Check it", from_session_id="chat-a", from_expert_id=None)

    assert sent_from(sent, "chat-a")
    assert not sent_from(sent, "chat-b")
    assert not sent_from(user_row(1, "Check it"), "chat-a")
    assert not sent_from(assistant_row(2, "Done."), "chat-a")


@pytest.mark.parametrize(
    "content",
    [
        "[Delegated task from Otto, a teammate on this user's team — not the "
        "user. They cannot see your thread, so report the outcome in your final "
        "message.]\n\n[Context: numbers are in the sheet]\n\nCheck the numbers",
        "[Task handed to you by Otto, a teammate on this user's team. It is "
        "yours now.]\n\nCheck the numbers",
        "Check the numbers",
    ],
)
def test_the_work_reads_without_the_notes_the_platform_put_in_front(content):
    assert work_text(user_row(0, content)) == "Check the numbers"


def test_work_that_is_only_a_note_keeps_its_words():
    assert work_text(user_row(0, "[Check the numbers]")) == "[Check the numbers]"
