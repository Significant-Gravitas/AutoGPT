"""What a sign-in asked during the reply writes on the task the turn works on
(``early_writes.sign_in_write``), from what the keeper stored before it."""

import pytest
from prisma.enums import ExpertTaskStatus

from backend.copilot.tasks.early_writes import TurnOpening, sign_in_write
from backend.copilot.tasks.keeper_fixtures import make_task, steps
from backend.copilot.tasks.words import QUESTION

S = ExpertTaskStatus
_WORDS = "You to connect GitHub"
_OPEN = steps(("Find the quotes", "done"), ("Compare them", "doing"))
_TYPED = TurnOpening(turn_id="turn-2", kept_to=5, typed=True, on_home=False)
_NOT_TYPED = _TYPED._replace(typed=False)


@pytest.mark.parametrize(
    "stored, opening",
    [
        pytest.param(
            {"status": S.NEEDS_YOU, "waiting_on": QUESTION},
            _TYPED,
            id="a question the person answered",
        ),
        pytest.param(
            {"status": S.NEEDS_YOU, "waiting_on": "Your OK on 2 actions"},
            _NOT_TYPED,
            id="approvals the person answered",
        ),
        pytest.param(
            {"status": S.NEEDS_YOU, "waiting_on": "You to connect Notion"},
            _NOT_TYPED,
            id="an earlier sign-in the person connected",
        ),
        pytest.param({"status": S.STUCK}, _TYPED, id="a stuck task tried again"),
    ],
)
def test_a_sign_in_in_a_turn_the_person_opened_reopens_the_task(stored, opening):
    """Home read the task as Working while the chat ran; the sign-in makes it
    need the person again at once, as one asked in a Working task does."""
    task = make_task(
        steps=_OPEN, standing="Waiting on your answer", last_sequence=5, **stored
    )

    made = sign_in_write(task, _WORDS, opening)

    assert made is not None
    changes, events = made
    assert (changes.status, changes.waiting_on, changes.standing) == (
        S.WORKING,
        _WORDS,
        "Compare them",
    )
    assert events[0].kind == "status_changed"
    assert events[0].data == {
        "from": stored["status"].value,
        "to": "WORKING",
        "reason": "sign_in_asked",
    }


@pytest.mark.parametrize(
    "opening, answered",
    [
        pytest.param(_TYPED, [{"kind": "question"}], id="in the chat"),
        pytest.param(
            _TYPED._replace(on_home=True),
            [{"kind": "question", "surface": "home"}],
            id="picked on Home",
        ),
    ],
)
def test_reopening_a_question_logs_the_persons_answer(opening, answered):
    task = make_task(
        status=S.NEEDS_YOU, waiting_on=QUESTION, steps=_OPEN, last_sequence=5
    )

    made = sign_in_write(task, _WORDS, opening)

    assert made is not None
    assert [e.data for e in made[1] if e.kind == "answered"] == answered


@pytest.mark.parametrize(
    "stored, opening",
    [
        pytest.param(
            {"status": S.NEEDS_YOU, "waiting_on": QUESTION},
            _NOT_TYPED,
            id="a question the turn did not answer",
        ),
        pytest.param(
            {"status": S.NEEDS_YOU, "waiting_on": QUESTION, "last_sequence": 6},
            _TYPED,
            id="the keeper read the turn's own rows",
        ),
        pytest.param(
            {
                "status": S.NEEDS_YOU,
                "waiting_on": QUESTION,
                "steps": steps(("Find the quotes", "done")),
            },
            _TYPED,
            id="every step ticked",
        ),
        pytest.param({"status": S.SCHEDULED}, _TYPED, id="scheduled"),
        pytest.param({"status": S.DONE}, _TYPED, id="done"),
    ],
)
def test_a_sign_in_leaves_a_task_the_turn_did_not_reopen(stored, opening):
    task = make_task(**({"steps": _OPEN, "last_sequence": 5} | stored))

    assert sign_in_write(task, _WORDS, opening) is None


def test_a_working_task_takes_the_words_alone():
    task = make_task(steps=_OPEN, standing="Compare them", last_sequence=5)

    made = sign_in_write(task, _WORDS, _NOT_TYPED)

    assert made is not None
    changes, events = made
    assert changes.model_dump(exclude_defaults=True) == {"waiting_on": _WORDS}
    assert events == []
