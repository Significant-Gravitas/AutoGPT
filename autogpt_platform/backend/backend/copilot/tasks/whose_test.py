"""Whose turns keep tasks (pure)."""

from datetime import UTC, datetime, timedelta

import pytest

from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.tasks.whose import creators_turns, keeps_tasks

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
