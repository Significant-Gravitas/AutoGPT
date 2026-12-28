"""Whose turns keep tasks (pure)."""

import pytest

from backend.copilot.model import ChatSession
from backend.copilot.tasks.whose import keeps_tasks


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
