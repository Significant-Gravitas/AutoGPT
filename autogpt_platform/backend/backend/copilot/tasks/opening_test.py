"""The work in a row another chat sent, read without the notes the platform
puts in front of it, however many paragraphs a note runs to: the title a
handed-over task was created with is cut from that work, so the checks that
a title is still plain must read the same work."""

import pytest

from backend.copilot.model import ChatMessage
from backend.copilot.tasks import opening, plain_titles
from backend.copilot.tasks.chat_rows_fixtures import user_row
from backend.copilot.tasks.keeper_fixtures import make_task
from backend.copilot.tasks.words import fallback_title
from backend.copilot.tools.delegate_to_expert import _handoff_message

WORK = (
    "Please gather the week's sales numbers and write them up as a one-page "
    "weekly report"
)
CUT = fallback_title([], WORK)
# Otto's background, as Otto writes it: two paragraphs.
BACKGROUND = "The person reads it on Monday mornings.\n\nKeep it to one page."


def _sent(text: str) -> ChatMessage:
    return user_row(
        0,
        text,
        from_session_id="otto-chat",
        from_expert_id=None,
        from_expert_name="Otto",
    )


def test_work_another_chat_sent_is_read_without_notes_that_span_paragraphs():
    sent = _sent(_handoff_message("Otto", BACKGROUND, WORK))

    assert opening.work_text(sent) == WORK
    assert plain_titles.is_fallback_title(
        make_task(title=CUT), plain_titles.asks_of([sent])
    )


@pytest.mark.parametrize(
    "text, work",
    [
        (_handoff_message("Otto", "", WORK), WORK),
        (_handoff_message("Otto", "One line of background.", WORK), WORK),
        (
            "[Delegated task from Otto, a teammate.]\n\n"
            "[Context: the list is in [1], the sheet.]\n\n" + WORK,
            WORK,
        ),
        (WORK, WORK),
        ("[Urgent] fix the invoice", "[Urgent] fix the invoice"),
    ],
    ids=["no-background", "one-paragraph", "nested-brackets", "no-notes", "typed"],
)
def test_work_text_reads_what_it_read_before(text: str, work: str):
    """Rows the notes reading already got right stay as they were."""
    assert opening.work_text(_sent(text)) == work


@pytest.mark.parametrize(
    "text, work",
    [
        (
            "[Delegated task from Otto, a teammate.]\n\n"
            "[Context: the list is in [1].\n\nKeep it short.]\n\n" + WORK,
            WORK,
        ),
        (
            "[Delegated task from Otto, a teammate.]\n\n"
            "[Context: a smiley :] in the note]\n\n" + WORK,
            WORK,
        ),
        (
            "[Urgent] fix the invoice\n\nand the receipt]\n\nthen file them",
            "[Urgent] fix the invoice\n\nand the receipt]\n\nthen file them",
        ),
    ],
    ids=["nested-across-paragraphs", "unpaired-one-paragraph", "unpaired-typed"],
)
def test_a_note_ends_at_its_matching_bracket_or_else_its_first_paragraph(
    text: str, work: str
):
    """A note runs to the bracket that closes it, past brackets and blank
    lines of its own. One whose brackets do not pair up is read as before:
    a first paragraph that ends with "]"."""
    assert opening.work_text(_sent(text)) == work
