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

from backend.copilot.tasks.cadence import repeat_button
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
    "said, cron, button",
    [
        (
            "Want me to run this every week on Thursday at 2pm?",
            "0 14 * * 4",
            "Yes, every Thursday at 2:00 PM",
        ),
        (
            "Want me to run this every week on Tuesday and Friday at 9?",
            "0 9 * * 2,5",
            "Yes, every Tuesday and Friday at 9:00 AM",
        ),
        (
            "Want me to run this weekly, on Wednesdays?",
            "0 9 * * 3",
            "Yes, every Wednesday at 9:00 AM",
        ),
        (
            "Want me to do this every month on the 15th?",
            "0 9 15 * *",
            "Yes, on day 15 of each month at 9:00 AM",
        ),
        (
            "Want this on the 15th of each month at 10?",
            "0 10 15 * *",
            "Yes, on day 15 of each month at 10:00 AM",
        ),
        (
            "Want this every Friday at noon?",
            "0 12 * * 5",
            "Yes, every Friday at 12:00 PM",
        ),
        (
            "Want this every Friday at midnight?",
            "0 0 * * 5",
            "Yes, every Friday at 12:00 AM",
        ),
        (
            "Want this every Friday evening at 7?",
            "0 19 * * 5",
            "Yes, every Friday at 7:00 PM",
        ),
        ("Want this every evening at 6?", "0 18 * * *", "Yes, every day at 6:00 PM"),
        ("Want this every morning at 6?", "0 6 * * *", "Yes, every day at 6:00 AM"),
        ("Want this every Friday, 8am?", "0 8 * * 5", "Yes, every Friday at 8:00 AM"),
        (
            "Want me to compare the top 5 tools every Monday?",
            "0 9 * * 1",
            "Yes, every Monday at 9:00 AM",
        ),
        (
            "Want me to look at 5 new tools every Monday?",
            "0 9 * * 1",
            "Yes, every Monday at 9:00 AM",
        ),
        (
            "Want me to send it at 8 on Fridays?",
            "0 8 * * 5",
            "Yes, every Friday at 8:00 AM",
        ),
    ],
    ids=[
        "every week on a day",
        "every week on two days",
        "weekly, on a day",
        "every month on a day",
        "a day of each month",
        "noon",
        "midnight",
        "an evening's hour",
        "every evening",
        "a morning's hour",
        "a time right after the days",
        "a count is not a time",
        "a count after at is not a time",
        "an hour before the days",
    ],
)
def test_every_day_and_time_the_question_names_is_in_the_cron(said, cron, button):
    """The question is kept as asked, so the button a yes runs must say the
    same days and time: a day, a day of the month or a part of the day the
    reader left out would set up something the question never offered."""
    offer = repeat_offer(f"The summary is ready.\n\n{said}")

    assert offer is not None
    assert (offer.cron, offer.ask, repeat_button(offer.cron)) == (cron, said, button)


@pytest.mark.parametrize(
    "said",
    [
        "Want this every Friday evening?",
        "Want this every night?",
        "Want me to run it every Friday, before your 10 am meeting?",
        "Want me to check every morning at 7 and every evening at 6?",
        "Want this every Friday at 8am in the evening?",
        "Want this every weekday except Friday?",
        "Want this every Friday or Monday?",
        "Want me to send the 3rd one every Friday?",
        "Want this every other Friday?",
        "Want this on the last day of every month?",
        "Want me to run this every two weeks?",
    ],
    ids=[
        "an evening with no time",
        "a night with no time",
        "a time said for something else",
        "two times",
        "a time its part of the day contradicts",
        "a day left out",
        "a day it may not be",
        "a day of the month on a weekly repeat",
        "every other week",
        "the month's last day",
        "every two weeks",
    ],
)
def test_a_question_naming_more_than_the_cron_holds_gives_no_row(said):
    """No row is safer than a button that says a different day or time from
    the question above it."""
    assert repeat_offer(f"The summary is ready.\n\n{said}") is None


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
        "Here is the summary.\n\nWant me to look at each day's numbers in detail?",
        "Here is the summary.\n\nWant me to summarize what happened every day "
        "last week?",
        "Here is the summary.\n\nShould I break down what each month costs?",
        "Here is the summary.\n\nWant me to dig into every Monday meeting note?",
        "Here is the summary.\n\nShould I check every weekday listing for errors?",
        "Here is the summary.\n\nWant me to pull the weekly report too?",
        "Here is the summary.\n\nWant me to send it on Friday at 8:00?",
        "I checked every source.",
        "Here is the summary. I can run this every Friday at 8:00.",
        "Want this every Friday at 8:00?\n\nThe summary is in summary.md.",
        "",
    ],
    ids=[
        "a one-time offer",
        "a day's numbers",
        "every day last week",
        "what each month costs",
        "every Monday meeting note",
        "every weekday listing",
        "the weekly report",
        "on Friday, once",
        "not a question",
        "a repeat that is not a question",
        "a question that does not end the reply",
        "no reply",
    ],
)
def test_a_reply_that_offers_no_repeat_gives_none(reply):
    """A one-time offer stays level 3's to write, also one that names days
    or months as things ("each day's numbers", "every Monday meeting note");
    a repeat must be what the reply ends by asking."""
    assert repeat_offer(reply) is None
