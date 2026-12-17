"""The "Your team" row: one state per member, counted from the same cards
Home shows. Pure: no database, no clock."""

import pytest

from backend.copilot.tasks.words import QUESTION, approvals_line, fallback_standing
from backend.data.expert_task_models import ExpertTaskStep

from .feed_fixtures import NOW, S, chat_row, compose, task_row


def test_team_row_counts_match_the_cards():
    feed = compose(
        [
            task_row("a", S.STUCK, expert_id="max"),
            task_row("b", S.STUCK, expert_id="max"),
            task_row("c", S.SCHEDULED, expert_id="remy"),
            task_row("o", S.STUCK, expert_id=None),
        ],
        finished=[task_row("d", S.DONE, expert_id="remy", finished_at=NOW)],
    )
    rows = {row.expert.id if row.expert else "otto": row for row in feed.team}

    assert rows["max"].state == "needs_you" and rows["max"].needs_you == 2
    assert rows["otto"].state == "needs_you" and rows["otto"].needs_you == 1
    assert rows["remy"].state == "new_result" and rows["remy"].scheduled == 1
    needs = sum(row.needs_you for row in feed.team)
    assert needs == feed.summary.needs_you == 3
    assert sum(row.new_results for row in feed.team) == feed.summary.new_results == 1
    assert [row.state for row in feed.team] == ["needs_you", "needs_you", "new_result"]
    assert [view.id for view in feed.scheduled] == ["c"]


def test_a_quiet_day_has_the_whole_team_ready():
    feed = compose([])
    assert feed.cards == []
    assert [row.state for row in feed.team] == ["ready", "ready", "ready"]
    assert feed.team[0].expert is None


def test_a_working_member_says_what_their_newest_working_task_is_doing():
    feed = compose(
        [
            task_row("old", S.WORKING, standing="Reading 8 requests", age_hours=5),
            task_row("new", S.WORKING, standing="Found 9 of 15", age_hours=1),
            task_row("plan", S.SCHEDULED, expert_id="remy", standing="Every Monday"),
        ]
    )
    rows = {row.expert.id if row.expert else "otto": row for row in feed.team}

    assert rows["max"].state == "working" and rows["max"].line == "Found 9 of 15"
    assert rows["remy"].line is None and rows["otto"].line is None


def test_a_working_task_with_no_words_gives_its_member_no_line():
    feed = compose([task_row("w", S.WORKING)])
    [max_row] = [row for row in feed.team if row.expert and row.expert.id == "max"]

    assert max_row.state == "working" and max_row.line is None


@pytest.mark.parametrize(
    "status, waiting_on, line",
    [
        (S.NEEDS_YOU, QUESTION, "Max has your answer."),
        (S.NEEDS_YOU, approvals_line(10), "Schedule it for Thursday"),
        (S.STUCK, None, "Schedule it for Thursday"),
    ],
    ids=["question", "approvals", "stuck"],
)
def test_a_task_working_only_because_its_chat_runs_never_says_it_waits(
    status, waiting_on, line
):
    """Right after the person answers, the task's chat runs while its record
    still waits on them: the row never says the keeper's "Waiting on you"
    line, which no card is behind any more. A closed question is the
    person's answer, which the Expert carries on with; otherwise the step in
    progress stands in."""
    steps = [
        ExpertTaskStep(name="Wrote the draft", state="done"),
        ExpertTaskStep(name="Schedule it for Thursday", state="todo"),
    ]
    standing = fallback_standing(steps, status, waiting_on)
    task = task_row("q", status, steps=steps, standing=standing, waiting_on=waiting_on)
    feed = compose([task], chats={"chat-q": chat_row("chat-q", "running")})
    [max_row] = [row for row in feed.team if row.expert and row.expert.id == "max"]

    assert feed.cards == []
    assert max_row.state == "working"
    assert max_row.line == line


def test_a_task_working_only_because_its_chat_runs_with_no_steps_has_no_line():
    standing = fallback_standing([], S.STUCK, None)
    task = task_row("q", S.STUCK, standing=standing)
    feed = compose([task], chats={"chat-q": chat_row("chat-q", "running")})
    [max_row] = [row for row in feed.team if row.expert and row.expert.id == "max"]

    assert max_row.state == "working" and max_row.line is None


def test_a_new_result_ranks_above_working_so_the_row_agrees_with_the_cards():
    feed = compose(
        [task_row("w", S.WORKING, standing="Found 9 of 15")],
        finished=[task_row("d", S.DONE, finished_at=NOW)],
    )
    rows = {row.expert.id if row.expert else "otto": row for row in feed.team}

    assert rows["max"].state == "new_result"
    assert (rows["max"].new_results, rows["max"].working) == (1, 1)
    assert feed.team[0].expert is not None and feed.team[0].expert.id == "max"


def test_each_working_task_is_listed_newest_first_with_what_it_is_doing():
    feed = compose(
        [
            task_row(
                "old", S.WORKING, title="Weekly report", standing="Reading", age_hours=5
            ),
            task_row("new", S.WORKING, title="Find agencies", standing="Found 9"),
            task_row("plan", S.SCHEDULED, title="Every Monday"),
        ]
    )
    [max_row] = [row for row in feed.team if row.expert and row.expert.id == "max"]

    assert [(t.id, t.title, t.line) for t in max_row.working_tasks] == [
        ("new", "Find agencies", "Found 9"),
        ("old", "Weekly report", "Reading"),
    ]
