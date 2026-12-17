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


# A next step's question is plain and under 15 words: at most 14.
FOURTEEN_WORDS = "Want me to turn the brief into a one-page summary for the whole team?"
FIFTEEN_WORDS = (
    "Want me to turn the brief into a one-page summary for the whole sales team?"
)
# The question the test saw on a card, 19 words.
LONG_ASK = (
    "Want me to run a review-mining pass across the top three tools to see what "
    "real users complain about?"
)


@pytest.mark.parametrize("ask", [FIFTEEN_WORDS, LONG_ASK], ids=["15 words", "19 words"])
def test_a_question_of_15_words_or_more_is_refused(ask):
    """Refused inside the writer's turn, so it writes the question again,
    as for a missing or long field."""
    step, problem = next_step_from({**_STEP, "ask": ask})

    assert step is None
    assert "ask" in problem and "under 15 words" in problem


def test_a_question_of_14_words_is_kept():
    assert len(FOURTEEN_WORDS.split()) == 14
    step, problem = next_step_from({**_STEP, "ask": FOURTEEN_WORDS})

    assert problem == ""
    assert step is not None and step.ask == FOURTEEN_WORDS


@pytest.mark.parametrize(
    "key, words",
    [
        ("ask", "Want me to brief the PM?"),
        ("ask", "Want me to set the KPIs for March?"),
        ("title", "PM brief"),
        ("button", "Yes, send it to QA"),
    ],
    ids=["PM in the ask", "a plural in the ask", "PM in the title", "QA on the button"],
)
def test_a_short_form_on_the_card_is_refused(key, words):
    step, problem = next_step_from({**_STEP, key: words})

    assert step is None
    assert key in problem and "short form" in problem


@pytest.mark.parametrize(
    "ask",
    ["Want this every Friday at 5:00 PM?", "Want me to update the CRM notes?"],
    ids=["a clock", "a name read as a word"],
)
def test_a_clock_or_a_name_read_as_a_word_is_kept(ask):
    step, problem = next_step_from({**_STEP, "ask": ask})

    assert problem == ""
    assert step is not None and step.ask == ask


@pytest.mark.parametrize(
    "title", ["Weekly KPI report", "Weekly agent run"], ids=["a short form", "agent"]
)
def test_the_task_s_own_title_is_kept_in_the_person_s_words(title):
    """The keeper's step from a reply takes the task's own title, which the
    person wrote and the card already shows: only its length is checked."""
    step, problem = next_step_from(
        {**_STEP, "title": title, "cron": "0 8 * * 5"}, own_title=True
    )

    assert problem == ""
    assert step is not None and step.title == title


def test_with_the_task_s_own_title_the_question_is_still_checked():
    step, problem = next_step_from(
        {**_STEP, "ask": "Want me to brief the PM?", "cron": "0 8 * * 5"},
        own_title=True,
    )

    assert step is None and "ask" in problem and "short form" in problem
