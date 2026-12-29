"""Whose turns keep tasks (pure)."""

from datetime import UTC, datetime, timedelta

import pytest

from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.tasks.whose import (
    WAKE_ROW_KEY,
    creators_turns,
    handed_over_task_keeping,
    keeps_tasks,
)
from backend.copilot.trial_cost_context import TrialCostContext

BASE = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


def _chat(**metadata: object) -> ChatSession:
    session = ChatSession.new("creator-1", dry_run=False)
    session.metadata = session.metadata.model_copy(update=metadata)
    return session


def test_the_creators_own_turn_keeps_tasks():
    assert keeps_tasks(_chat(), "creator-1")


@pytest.mark.parametrize("user_id", ["guest-1", None, ""])
def test_a_turn_someone_else_sent_keeps_none(user_id):
    """A task is its creator's own: another participant's turn touches none."""
    assert not keeps_tasks(_chat(), user_id)


@pytest.mark.parametrize(
    "metadata",
    [
        {"team_expert": True},
        {"team_expert": True, "team_routine_id": "routine-1"},
    ],
    ids=["a chat with a team's expert", "a run of its routine"],
)
def test_a_teams_chat_keeps_none_even_for_its_creator(metadata):
    assert not keeps_tasks(_chat(**metadata), "creator-1")


def test_a_thread_a_turn_that_kept_no_tasks_opened_keeps_none():
    """A participant's delegation or handoff opens the thread under them, so
    its own turns are theirs; the giving turn kept no task, nor may the
    thread."""
    assert not keeps_tasks(_chat(keeps_no_tasks=True), "creator-1")


def test_a_thread_the_creators_turn_opens_is_created_as_before_tasks():
    """Nothing is passed, so the chat is created with exactly the call it was
    created with before tasks existed."""
    assert handed_over_task_keeping(_chat(), "creator-1") == {}


@pytest.mark.parametrize(
    "chat, user_id",
    [
        (_chat(), "guest-1"),
        (_chat(team_expert=True), "creator-1"),
        (_chat(keeps_no_tasks=True), "creator-1"),
    ],
    ids=["another participant's turn", "a team's chat", "a thread that keeps none"],
)
def test_a_thread_a_turn_that_keeps_no_tasks_opens_keeps_none(chat, user_id):
    assert handed_over_task_keeping(chat, user_id) == {"keeps_no_tasks": True}


def _rows(*rows: tuple[str, str | None]) -> list[ChatMessage]:
    """Rows by role and author, one second apart from sequence 1."""
    return [
        ChatMessage(
            id=f"msg-{sequence}",
            role=role,
            content=f"row {sequence}",
            sequence=sequence,
            author_user_id=author,
            created_at=BASE + timedelta(seconds=sequence),
        )
        for sequence, (role, author) in enumerate(rows, start=1)
    ]


def _sequences(rows: list[ChatMessage]) -> list[int | None]:
    return [row.sequence for row in rows]


def test_a_turn_someone_else_sent_is_left_out_follow_ups_and_all():
    """A follow-up sent while a turn runs is saved with no author: it is part
    of the turn it joins, so another participant's follow-up stays theirs."""
    rows = _rows(
        ("user", "creator-1"),
        ("assistant", None),
        ("user", "guest-1"),
        ("assistant", None),
        ("user", None),
        ("assistant", None),
    )

    assert _sequences(creators_turns(rows, "creator-1")) == [1, 2]


def test_the_turn_being_kept_is_the_creators_even_with_no_author():
    """A turn that waited in the queue before the queue named its sender was
    saved with no author; the turn the keeper runs for is the creator's own,
    so its rows always count."""
    rows = _rows(
        ("user", "guest-1"),
        ("assistant", None),
        ("user", None),
        ("assistant", None),
    )

    kept = creators_turns(rows, "creator-1", turn_started=BASE + timedelta(seconds=3))

    assert _sequences(kept) == [3, 4]


def test_the_turns_own_row_is_the_creators_however_it_was_saved():
    """A turn that waited in the queue, or a held call's wake, saved its row
    before the turn started, with no author before they named their sender.
    That row starts a turn of the creator's, so it is kept, even after
    another participant's named turn."""
    rows = _rows(
        ("user", "guest-1"),
        ("assistant", None),
        ("user", None),
        ("assistant", None),
    )

    kept = creators_turns(
        rows,
        "creator-1",
        turn_started=BASE + timedelta(seconds=4),
        own_row_id="msg-3",
    )

    assert _sequences(kept) == [3, 4]


def _queued(rows: list[ChatMessage], sequence: int, sender: str) -> None:
    """Row *sequence* as the queue saves it: no author, as dev saves it, and
    the sender in the usage attribution it is run under."""
    row = rows[sequence - 1]
    row.metadata = {
        "cost_context": TrialCostContext(user_id=sender, trial_id=None).model_dump(
            mode="json"
        )
    }


def test_a_participants_queued_turn_stays_theirs():
    """A turn that waited in the queue is saved with no author, but the usage
    it runs under names its sender: another participant's queued turn, and
    the rows after it, are theirs even when the keeper's own turn is not."""
    rows = _rows(
        ("user", "creator-1"),
        ("assistant", None),
        ("user", None),
        ("assistant", None),
    )
    _queued(rows, 3, "guest-1")

    assert _sequences(creators_turns(rows, "creator-1")) == [1, 2]


def test_the_creators_queued_turn_is_theirs_after_a_participants():
    """Without being told which row its turn answers, the keeper reads the
    creator's queued row by the sender its usage names."""
    rows = _rows(
        ("user", "guest-1"),
        ("assistant", None),
        ("user", None),
        ("assistant", None),
    )
    _queued(rows, 3, "creator-1")

    assert _sequences(creators_turns(rows, "creator-1")) == [3, 4]


def test_a_participants_turn_inside_the_kept_turns_time_stays_theirs():
    """After a Stop, the kept turn's end can fall after the next turn's rows.
    Another person's named row always opens a turn of their own, so it and
    the to-do list after it are not the kept turn's, though both fall after
    it started and before it ended."""
    rows = _rows(
        ("user", "creator-1"),
        ("assistant", None),
        ("user", "guest-1"),
        ("assistant", None),
    )

    kept = creators_turns(rows, "creator-1", turn_started=BASE + timedelta(seconds=1))

    assert _sequences(kept) == [1, 2]


def test_rows_read_mid_turn_belong_to_whoever_started_that_turn():
    rows = _rows(("assistant", None), ("user", "creator-1"), ("assistant", None))

    assert _sequences(creators_turns(rows, "creator-1", first_owner="guest-1")) == [
        2,
        3,
    ]
    assert _sequences(creators_turns(rows, "creator-1")) == [1, 2, 3]


def test_a_chat_only_its_creator_talks_in_keeps_every_row():
    rows = _rows(("user", None), ("assistant", None), ("user", None))

    assert _sequences(creators_turns(rows, "creator-1")) == [1, 2, 3]


def test_a_held_calls_wake_is_the_creators_after_a_participants_turn():
    """A wake is saved with no author and no usage attribution, and only the
    chat's creator can wake one: it opens the creator's turn, even right after
    another participant's."""
    rows = _rows(
        ("user", "guest-1"),
        ("assistant", None),
        ("user", None),
        ("assistant", None),
    )
    rows[2].metadata = {WAKE_ROW_KEY: True}

    assert _sequences(creators_turns(rows, "creator-1")) == [3, 4]
