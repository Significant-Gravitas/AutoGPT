"""The "Your team" row: one state per member, counted from the same cards
Home shows. Pure: no database, no clock."""

from .feed_fixtures import NOW, S, compose, task_row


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
