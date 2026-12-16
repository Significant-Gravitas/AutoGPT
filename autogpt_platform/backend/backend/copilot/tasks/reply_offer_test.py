"""A repeat a reply offers in its last question, read so the keeper can make
it the task's next-step row (pure).

A model may still write the offer as text ("Want your expert to run this
every Friday at 8:00?"). The keeper turns it into the same row every other
next step uses: a cron in the person's time zone, the server's button for
it, and the question as asked when a card may show it, else the server's own
plain question. Defaults are safe because the button names the result before
anything runs: no time is 9:00, "every week" is Monday, "every month" is day
1, and 1 to 6 without am or pm is the afternoon.
"""

import pytest

from backend.copilot.tasks.offered_step import next_step_from
from backend.copilot.tasks.reply_offer import repeat_offer

# The server's own question for a Friday 8:00 repeat.
SERVER_ASK = "Want this done every Friday at 8:00 AM?"


@pytest.mark.parametrize(
    "reply, cron, ask",
    [
        (
            "Here is this week's summary.\n\n"
            "Want your expert to run this every Friday at 8:00?",
            "0 8 * * 5",
            "Want your expert to run this every Friday at 8:00?",
        ),
        (
            "Done.\n\nWant Scout to run this every Friday at 8:00?",
            "0 8 * * 5",
            "Want Scout to run this every Friday at 8:00?",
        ),
        (
            "**Want me to do this every Monday morning?**",
            "0 9 * * 1",
            "Want me to do this every Monday morning?",
        ),
        (
            "_Want this every day at 6 PM?_",
            "0 18 * * *",
            "Want this every day at 6 PM?",
        ),
        (
            "Want this every weekday at 5:30 PM?",
            "30 17 * * 1-5",
            "Want this every weekday at 5:30 PM?",
        ),
        ("Want it daily at 7am?", "0 7 * * *", "Want it daily at 7am?"),
        (
            "Want me to send this each day at 9:15 AM?",
            "15 9 * * *",
            "Want me to send this each day at 9:15 AM?",
        ),
        (
            "Want this every Friday at 8 a.m.?",
            "0 8 * * 5",
            "Want this every Friday at 8 a.m.?",
        ),
        ("Want this on Fridays at 8:00?", "0 8 * * 5", "Want this on Fridays at 8:00?"),
    ],
    ids=[
        "the preview's question",
        "a teammate named",
        "bold, no time",
        "italics, every day",
        "every weekday with minutes",
        "daily at 7am",
        "each day",
        "a.m. with full stops",
        "on Fridays",
    ],
)
def test_a_repeat_offered_in_the_last_question_is_read(reply, cron, ask):
    offer = repeat_offer(reply)

    assert offer is not None
    assert (offer.cron, offer.ask) == (cron, ask)


@pytest.mark.parametrize(
    "said, cron",
    [
        ("Want this every Tuesday?", "0 9 * * 2"),
        ("Want this every week?", "0 9 * * 1"),
        ("Want this weekly at 10:00?", "0 10 * * 1"),
        ("Want this every month?", "0 9 1 * *"),
        ("Want this monthly at 8:00?", "0 8 1 * *"),
        ("Want this every Friday at 3?", "0 15 * * 5"),
        ("Want this every Friday at 6?", "0 18 * * 5"),
        ("Want this every Friday at 7?", "0 7 * * 5"),
        ("Want this every Friday at 10?", "0 10 * * 5"),
        ("Want this every Friday at 12?", "0 12 * * 5"),
    ],
    ids=[
        "no time is 9:00",
        "every week is Monday",
        "weekly with a time",
        "every month is day 1",
        "monthly with a time",
        "3 is the afternoon",
        "6 is the evening",
        "7 is the morning",
        "10 is the morning",
        "12 is noon",
    ],
)
def test_what_the_question_leaves_out_has_a_default(said, cron):
    offer = repeat_offer(f"The summary is ready.\n\n{said}")

    assert offer is not None and offer.cron == cron


@pytest.mark.parametrize(
    "said",
    [
        "Want your expert to put this same summary together for you again every "
        "Friday at 8:00 in the morning?",
        "Want me to send the PM this every Friday at 8:00?",
        "Want the agent to run this every Friday at 8:00?",
    ],
    ids=["19 words", "a short form", "a word cards never use"],
)
def test_a_question_a_card_may_not_show_takes_the_server_s_words(said):
    """The row still offers the repeat, in the server's plain question,
    which every next step's checks accept."""
    offer = repeat_offer(f"The summary is ready.\n\n{said}")

    assert offer is not None
    assert (offer.cron, offer.ask) == ("0 8 * * 5", SERVER_ASK)
    step, problem = next_step_from(
        {
            "ask": offer.ask,
            "button": "Yes",
            "title": "Weekly summary of new posts",
            "prompt": "Write the summary again.",
            "cron": offer.cron,
        }
    )
    assert problem == ""
    assert step is not None and step.button == "Yes, every Friday at 8:00 AM"


@pytest.mark.parametrize(
    "reply",
    [
        "Here is the summary.\n\nWant me to draft the posts?",
        "I checked every source.",
        "Here is the summary. I can run this every Friday at 8:00.",
        "Want this every Friday at 8:00?\n\nThe summary is in summary.md.",
        "",
    ],
    ids=[
        "a one-time offer",
        "not a question",
        "a repeat that is not a question",
        "a question that does not end the reply",
        "no reply",
    ],
)
def test_a_reply_that_offers_no_repeat_gives_none(reply):
    """A one-time offer stays level 3's to write; a repeat must be what the
    reply ends by asking."""
    assert repeat_offer(reply) is None
