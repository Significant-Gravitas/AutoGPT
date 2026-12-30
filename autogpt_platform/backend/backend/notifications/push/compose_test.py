import re
import time

import pytest

from backend.notifications.alert_causes import AwaitingReviewCause
from backend.notifications.push.compose import (
    BODY_LIMIT,
    ReplyContext,
    compose_approval,
    compose_reply,
    plain_preview,
)
from backend.notifications.push.models import PushMessage


def _reply(**overrides) -> ReplyContext:
    fields = {
        "session_id": "sess-1",
        "sender_name": "Otto",
        "status": "completed",
        "reply_text": "**Done.** The report is ready.",
        "question_text": None,
    }
    return ReplyContext(**(fields | overrides))


def _cause() -> AwaitingReviewCause:
    return AwaitingReviewCause(
        agent="Weekly digest",
        count=2,
        since_label="9:00 AM",
        cta_path="/library/agents/lib-1?review=1",
    )


@pytest.mark.parametrize(
    "markdown, expected",
    [
        (
            "**Done.** The report is [here](https://x.co/r).",
            "Done. The report is here.",
        ),
        ("```py\nprint(1)\n```\nAll set.", "All set."),
        ("| a | b |\n|---|---|\n| 1 | 2 |\nTotals are up.", "Totals are up."),
        ("# Heading\n\n- one\n- two", "Heading one two"),
        ("```py\nprint(1)\n```", ""),
        ("![chart](https://x.co/c.png) Sales `rose` _fast_.", "Sales rose fast."),
        ("> Quoted\n1. first\n2. second", "Quoted first second"),
        ("Done.\n\n---\n\nNext steps\n***\n_ _ _\nEnd", "Done. Next steps End"),
    ],
)
def test_plain_preview(markdown, expected):
    assert plain_preview(markdown) == expected


def test_plain_preview_cuts_long_text_at_a_word():
    out = plain_preview("word " * 5000)
    assert len(out) <= BODY_LIMIT == 178
    assert out.endswith("…") and not out.endswith(" …")
    assert out[:-1].split(" ")[-1] == "word"


def test_plain_preview_keeps_short_text_whole():
    assert plain_preview("Short and sweet.", limit=16) == "Short and sweet."


# Text that makes a backtracking pattern take seconds; the first three once did.
@pytest.mark.parametrize(
    "markdown",
    ["[" * 20000, "![" * 10000, "\n" * 20000 + "x", "- " * 10000 + "x"],
    ids=["brackets", "image-brackets", "blank-lines", "rule-dashes"],
)
def test_plain_preview_stays_fast_on_hostile_text(markdown):
    started = time.thread_time()
    plain_preview(markdown)
    assert time.thread_time() - started < 0.5


def test_plain_preview_of_a_long_reply_matches_its_start():
    unit = "## Notes\n\n- **Item** with a [link](https://x.co/a) and `code`.\n\n"
    long_reply = unit * (20000 // len(unit) + 1)
    assert len(long_reply) > 20000
    assert plain_preview(long_reply) == plain_preview(unit * 10)


def test_completed_reply_shows_the_text():
    message = compose_reply(_reply())
    assert message == PushMessage(
        kind="reply",
        title="Otto",
        body="Done. The report is ready.",
        private_body="Otto replied",
        href="/copilot?sessionId=sess-1",
        category="reply",
        thread_id="sess-1",
    )


def test_reply_uses_the_question_when_one_is_open():
    message = compose_reply(
        _reply(sender_name="Ada", question_text="Which **region** should I use?")
    )
    assert message is not None
    assert message.title == "Ada"
    assert message.body == "Which region should I use?"
    assert message.private_body == "Ada has a question"
    assert message.collapse_id is None


@pytest.mark.parametrize("reply_text", ["", "   \n ", "```py\nprint(1)\n```", None])
def test_a_reply_with_nothing_to_show_sends_nothing(reply_text):
    assert compose_reply(_reply(reply_text=reply_text)) is None


def test_a_failed_turn_says_so_without_the_error_text():
    message = compose_reply(
        _reply(status="failed", reply_text="RuntimeError: boom at line 3")
    )
    assert message is not None
    expected = "Something went wrong. Open the chat to try again."
    assert message.body == expected
    assert message.private_body == expected
    assert "boom" not in message.body + message.private_body


def test_approval_reads_like_the_alert_email():
    cause = _cause()
    message = compose_approval(cause, "review:user-1:graph-1", badge=3)
    assert message == PushMessage(
        kind="approval",
        title=cause.headline,
        body=cause.preheader,
        private_body="Something is waiting on your review",
        href=cause.cta_path,
        category="needs_you",
        collapse_id="review:user-1:graph-1",
        badge=3,
        time_sensitive=True,
    )


def test_no_composed_text_says_agent_or_graph():
    messages = [
        compose_reply(_reply()),
        compose_reply(_reply(question_text="Which one?")),
        compose_reply(_reply(status="failed")),
        compose_approval(_cause(), "review:user-1:graph-1", badge=1),
    ]
    banned = re.compile(r"\b(agents?|graphs?)\b", re.IGNORECASE)
    for message in messages:
        assert message is not None
        for text in (message.title, message.body, message.private_body):
            assert not banned.search(text), text
