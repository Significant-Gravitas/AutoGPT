import pytest

from backend.copilot.gate.held import _RESULT_KEY
from backend.copilot.model import ChatMessage, ChatSession

from .delegated_turn import delegated_turn

_TASK = {"from_session_id": "delegator"}


def _user(content: str, metadata: dict | None = None) -> ChatMessage:
    return ChatMessage(role="user", content=content, metadata=metadata)


def _said(content: str) -> ChatMessage:
    return ChatMessage(role="assistant", content=content)


@pytest.mark.parametrize("runs_last", [False, True])
@pytest.mark.parametrize(
    "rows, kept",
    [
        pytest.param([_user("a", _TASK), _said("b")], None, id="nobody went on"),
        pytest.param(
            [_user("a", _TASK), _said("b"), _user("mine"), _said("c")],
            ["a", "b"],
            id="the user went on",
        ),
        pytest.param(
            [_user("a", _TASK), _said("b"), _user("mine"), _user("d", _TASK)],
            None,
            id="a second task after the user",
        ),
        pytest.param(
            [_user("a", _TASK), _said("b"), _user("ran", {_RESULT_KEY: 1}), _said("c")],
            None,
            id="a card of the task was answered",
        ),
        pytest.param(
            [_user("a"), _said("b"), _user("mine")],
            ["a", "b"],
            id="sent before messages named their sender",
        ),
    ],
)
def test_the_turn_ends_where_the_user_goes_on(rows, kept, runs_last):
    thread = ChatSession.new("user-1", dry_run=False)
    thread.messages = rows

    turn = delegated_turn(thread, "delegator", runs_last=runs_last)

    if kept is None:
        assert turn is None
        return
    assert turn is not None and turn.ended
    assert [row.content for row in turn.messages] == kept


@pytest.mark.parametrize("rows", [[_user("mine"), _said("c")], [_said("c")]])
def test_a_task_older_than_the_loaded_messages_gives_nothing(rows):
    """A long chat is loaded from its end, maybe without any user message."""
    turn = delegated_turn(_loaded_from(400, rows), "delegator", runs_last=False)

    assert turn is not None
    assert (turn.ended, turn.messages) == (False, [])


def test_a_turn_longer_than_the_loaded_messages_is_its_own():
    thread = _loaded_from(400, [_said("still looking"), _said("found it")])

    assert delegated_turn(thread, "delegator", runs_last=True) is None


def test_a_thread_without_messages_has_no_turn():
    assert delegated_turn(_loaded_from(0, []), "delegator", runs_last=False) is None


def _loaded_from(sequence: int, rows: list[ChatMessage]) -> ChatSession:
    thread = ChatSession.new("user-1", dry_run=False)
    thread.messages = [
        row.model_copy(update={"sequence": sequence + index})
        for index, row in enumerate(rows)
    ]
    return thread
