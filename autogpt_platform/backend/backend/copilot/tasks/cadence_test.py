"""The button of a next step that repeats says when it repeats, in words the
server writes from its cron, so a click never sets up a repeat the button
did not name."""

import pytest

from backend.copilot.tasks.cadence import repeat_button


@pytest.mark.parametrize(
    "cron, button",
    [
        ("0 9 * * 1", "Yes, every Monday at 9:00 AM"),
        ("30 8 * * 1-5", "Yes, every weekday at 8:30 AM"),
        ("0 9 * * mon-fri", "Yes, every weekday at 9:00 AM"),
        ("0 9 * * *", "Yes, every day at 9:00 AM"),
        ("0 9 * * 0-6", "Yes, every day at 9:00 AM"),
        ("0 10 * * 0,6", "Yes, on weekends at 10:00 AM"),
        ("0 18 * * 1,4", "Yes, every Mon and Thu at 6:00 PM"),
        ("0 18 * * 2", "Yes, every Tuesday at 6:00 PM"),
        ("0 7 * * 1,3,5", "Yes, every Mon, Wed and Fri at 7:00 AM"),
        ("0 7 * * 7", "Yes, every Sunday at 7:00 AM"),
        ("0 0 * * *", "Yes, every day at 12:00 AM"),
        ("30 12 * * *", "Yes, every day at 12:30 PM"),
        ("0 9 1 * *", "Yes, on day 1 of each month at 9:00 AM"),
        ("15 * * * *", "Yes, every hour"),
    ],
)
def test_a_repeat_s_button_names_when_it_repeats(cron, button):
    assert repeat_button(cron) == button


@pytest.mark.parametrize(
    "cron",
    ["*/15 9-17 * * 1-5", "0 9 1 1 *", "0 9 1 * 1", "0 9,17 * * *", "not a cron"],
)
def test_a_repeat_the_words_cannot_name_still_says_it_repeats(cron):
    assert repeat_button(cron) == "Yes, repeat on a schedule"


def test_a_repeat_s_button_fits_on_the_button():
    assert len(repeat_button("0 23 * * 0,1,2,3,4,6")) <= 40
