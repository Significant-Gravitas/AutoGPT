"""The ``answered`` entries level 1 logs for a run (pure): where the answer
to the task's question came from rides on its entry, never what it said."""

from prisma.enums import ExpertTaskStatus

from backend.copilot.tasks.chat_rows_fixtures import user_row
from backend.copilot.tasks.facts import RowFacts, TaskFacts, row_facts
from backend.copilot.tasks.level1_answers import answered_events
from backend.copilot.tasks.signals import HOME_ANSWER_KEY


def _waiting_on_its_question(rows: RowFacts) -> TaskFacts:
    return TaskFacts(
        outcome="completed",
        paused=False,
        archived=False,
        question_open=False,
        waiting_approvals=0,
        scheduled=False,
        status=ExpertTaskStatus.NEEDS_YOU,
        steps=[],
        result=None,
        waiting_on="Your answer",
        rows=rows,
    )


def _logged(*rows) -> list[dict]:
    facts = _waiting_on_its_question(row_facts(list(rows), after_sequence=0))
    return [event.data for event in answered_events(facts, [], "turn-1")]


def test_an_answer_picked_on_home_says_so():
    picked = user_row(3, "In May", **{HOME_ANSWER_KEY: True})

    assert _logged(picked) == [{"kind": "question", "surface": "home"}]


def test_an_answer_typed_in_the_chat_names_no_surface():
    assert _logged(user_row(3, "In May")) == [{"kind": "question"}]


def test_the_first_answer_after_the_question_is_the_one_counted():
    """A pick on Home, then a line typed in the chat before the turn ends:
    the pick answered the question."""
    picked = user_row(3, "In May", **{HOME_ANSWER_KEY: True})
    typed = user_row(4, "And book a hotel")

    assert _logged(typed, picked) == [{"kind": "question", "surface": "home"}]
    assert _logged(user_row(2, "Go"), picked) == [{"kind": "question"}]
