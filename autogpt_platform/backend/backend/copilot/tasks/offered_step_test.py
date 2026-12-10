"""The checks every offered next step passes, whoever wrote it. Pure."""

import pytest

from backend.copilot.tasks.offered_step import next_step_from

_STEP = {
    "ask": "Want this every Monday?",
    "button": "Yes, send it Mondays",
    "title": "Monday funnel digest",
    "prompt": "Send the funnel digest.",
}


def test_a_plain_step_is_kept_as_written():
    step, problem = next_step_from(_STEP)

    assert problem == ""
    assert step is not None
    assert (step.ask, step.button, step.title) == (
        "Want this every Monday?",
        "Yes, send it Mondays",
        "Monday funnel digest",
    )


@pytest.mark.parametrize(
    "key, words",
    [
        ("ask", "Want me to run three subtasks on this?"),
        ("button", "Yes, set up the sandbox"),
        ("title", "Weekly agent run"),
        ("ask", "Want the [digest](https://example.com) weekly?"),
    ],
    ids=["subtask in the ask", "sandbox on the button", "agent in the title", "a link"],
)
def test_a_step_a_card_may_not_show_is_refused_with_what_to_fix(key, words):
    """The ask, button and title are what the customer reads on the card;
    the model is told which to write again, as for a missing or long one."""
    step, problem = next_step_from({**_STEP, key: words})

    assert step is None
    assert key in problem
    assert "plain" in problem


def test_a_repeat_s_button_is_the_server_s_words_so_its_own_is_not_checked():
    step, problem = next_step_from(
        {**_STEP, "button": "Yes, in the sandbox", "cron": "0 8 * * 1"}
    )

    assert problem == ""
    assert step is not None and "sandbox" not in step.button


def test_the_prompt_is_never_shown_so_its_words_are_not_checked():
    step, _ = next_step_from({**_STEP, "prompt": "Run the subtask in the sandbox."})

    assert step is not None
