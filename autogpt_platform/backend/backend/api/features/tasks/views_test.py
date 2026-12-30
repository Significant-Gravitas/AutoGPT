"""A task as the API shows it when the saved record has no words for it yet:
the plain standing line of an open task and the plain result line of a
finished one, worded from the record as the keeper words them. Pure."""

import pytest

from backend.copilot.tasks.keeper_fixtures import steps
from backend.data.expert_task_models import ExpertTaskFile, ExpertTaskResult

from .answered import TaskAnswered
from .feed_fixtures import (
    MAX,
    NOW,
    OFFSITE,
    RESULT_LEADS,
    S,
    chat_row,
    compose,
    task_row,
)
from .views import ViewInputs, task_view

_TRIP = steps(("Find flights", "done"), ("Book the hotel", "doing"), ("Pack", "todo"))
_FILES = [ExpertTaskFile(id="f1", name="report.md")]


def _view(**fields):
    return task_view(task_row("t", **fields), ViewInputs())


@pytest.mark.parametrize(
    "status, waiting_on, standing",
    [
        (S.WORKING, None, "Book the hotel"),
        (S.SCHEDULED, None, "Book the hotel"),
        (S.STUCK, None, "Book the hotel"),
        (S.NEEDS_YOU, "Your OK on 1 action", "Waiting on your OK on 1 action"),
    ],
)
def test_an_open_task_with_no_standing_line_shows_the_plain_one(
    status, waiting_on, standing
):
    view = _view(status=status, steps=_TRIP, waiting_on=waiting_on)

    assert view.standing == standing


def test_a_stored_standing_line_is_shown_as_it_is():
    view = _view(status=S.WORKING, steps=_TRIP, standing="Waiting on the venue")

    assert view.standing == "Waiting on the venue"


@pytest.mark.parametrize("status", [S.DONE, S.CANCELLED])
def test_a_closed_task_shows_no_standing_line(status):
    assert _view(status=status, steps=_TRIP).standing is None


@pytest.mark.parametrize(
    "result, summary",
    [
        (None, "Finished"),
        (ExpertTaskResult(files=_FILES, sent=2), "Finished: report.md"),
        (ExpertTaskResult(summary="Booked the hotel in Lisbon"), None),
    ],
)
def test_a_finished_task_with_no_result_line_shows_the_plain_one(result, summary):
    view = _view(status=S.DONE, finished_at=NOW, result=result)

    assert view.result is not None
    assert view.result.summary == (summary or "Booked the hotel in Lisbon")
    assert view.plain_result == (summary is not None)
    assert view.result.sent == (result.sent if result else 0)
    assert view.result.files == (result.files if result else [])


@pytest.mark.parametrize("status", [S.WORKING, S.STUCK, S.CANCELLED])
def test_an_unfinished_task_gets_no_result_line(status):
    view = _view(status=status, result=ExpertTaskResult(sent=1))

    assert view.result == ExpertTaskResult(sent=1)
    assert _view(status=status).result is None
    assert view.plain_result is False


def test_a_result_card_with_only_the_plain_line_still_asks_in_first_person():
    plain = task_row("plain", S.DONE, finished_at=NOW, result=None)
    told = task_row(
        "told", S.DONE, finished_at=NOW, result=ExpertTaskResult(summary="All set")
    )

    cards = {card.task.id: card for card in compose([], finished=[plain, told]).cards}

    assert cards["plain"].ask == "I finished “Task plain”."
    assert cards["plain"].task.result is not None
    assert cards["plain"].task.result.summary == "Finished"
    assert cards["told"].ask == "All set"


@pytest.mark.parametrize("chat_status, running", [("running", True), ("idle", False)])
def test_a_working_task_is_worked_on_only_while_its_chat_runs(chat_status, running):
    task = task_row("t", S.WORKING, steps=_TRIP)
    chat = chat_row(task.session_id, chat_status)

    view = task_view(task, ViewInputs(chats={task.session_id: chat}))

    assert (view.live_status, view.chat_running) == (S.WORKING, running)


def test_an_answered_task_reads_as_working_with_the_answered_line():
    """Nothing is written back: the record still waits on the person, and
    the view says the answer is with the Expert until the keeper reads it."""
    task = task_row("t", S.NEEDS_YOU, steps=_TRIP, waiting_on="Your OK on 5 actions")
    answered = TaskAnswered(approved=3, declined=2, at=NOW)
    inputs = ViewInputs(
        chats={task.session_id: chat_row(task.session_id)},
        experts={"max": MAX},
        answered={task.id: answered},
    )

    view = task_view(task, inputs)

    assert (view.status, view.live_status) == (S.NEEDS_YOU, S.WORKING)
    assert view.standing == "3 approved. Max is on it."
    assert view.answered is not None
    assert (view.answered.approved, view.answered.declined) == (3, 2)
    assert view.answered.line == view.standing
    assert view.chat_running is False


def test_a_task_with_no_answer_in_flight_has_none():
    view = _view(status=S.NEEDS_YOU, steps=_TRIP, waiting_on="Your OK on 1 action")

    assert view.answered is None and view.live_status == S.NEEDS_YOU


@pytest.mark.parametrize("result, lead", RESULT_LEADS)
def test_home_s_result_card_and_the_task_lead_with_the_same_words(result, lead):
    """Home's result card asks with the task's lead, which the chat card
    reads, so the two never lead a result with different words."""
    done = task_row("t", S.DONE, finished_at=NOW, title=OFFSITE, result=result)

    [card] = compose([], finished=[done]).cards

    assert card.kind == "result"
    assert card.ask == card.task.result_lead == lead


@pytest.mark.parametrize("status", [S.WORKING, S.NEEDS_YOU, S.SCHEDULED, S.CANCELLED])
def test_only_a_finished_task_has_a_lead(status):
    found = ExpertTaskResult(found="Three venues are free that day.")

    assert _view(status=status, result=found).result_lead is None
