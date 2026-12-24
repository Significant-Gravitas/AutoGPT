import pytest

from backend.copilot.background_task import BACKGROUND_STAGE_KEY, BACKGROUND_TASK_KEY
from backend.copilot.gate.held import _WAKE_KEY, HeldCall, _result_row
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.turn_queue import _REFUSED_KEY

from .delegated_turn import delegated_turn
from .expert_delegation import DELEGATED_TASK_KEY, SESSION_MESSAGE_OPENING
from .models import ApprovalRequiredResponse, SubSessionStatusResponse

_SENT = {"from_session_id": "delegator"}
_TASK = {**_SENT, DELEGATED_TASK_KEY: True}
_NOTE = f'{SESSION_MESSAGE_OPENING}"delegator">\nby the way\n</session_message>'
_WAKE = {_WAKE_KEY: True}


def _user(content: str, metadata: dict | None = None) -> ChatMessage:
    return ChatMessage(role="user", content=content, metadata=metadata)


def _said(content: str) -> ChatMessage:
    return ChatMessage(role="assistant", content=content)


def _calling() -> ChatMessage:
    return ChatMessage(role="assistant", content="", tool_calls=[{"id": "a"}])


def _tool(content: str) -> ChatMessage:
    return ChatMessage(role="tool", content=content, tool_call_id="a")


def _note(reason: str) -> ChatMessage:
    """What the queue leaves when it does not start a waiting turn."""
    return ChatMessage(role="assistant", content=reason, metadata={_REFUSED_KEY: True})


def _stub(review_id: str) -> str:
    return ApprovalRequiredResponse(
        message="Held", tool_name="lookup", reason="It asks first", review_id=review_id
    ).model_dump_json()


def _held(review_id: str) -> ChatMessage:
    """What a call held for approval leaves as its result, as the gate says it."""
    return _tool(_stub(review_id))


def _launched(task_id: str) -> str:
    """What ``run_sub_session`` gives back for a background subtask."""
    return SubSessionStatusResponse(
        message="Subtask accepted in the background.",
        status="queued",
        sub_session_id="child",
        background_task_id=task_id,
    ).model_dump_json()


def _late(review_id: str, output: str = "Done") -> ChatMessage:
    """The late result of an approved call, as the gate writes it. It names a call
    id the SDK engine makes up, not the saved one."""
    call = HeldCall(
        review_id=review_id, tool_name="lookup", tool_call_id="sdk-1", args={}
    )
    result = _result_row(call, output, "approved")
    return _user(result.content, result.metadata)


def _followup(task_id: str) -> dict:
    return {BACKGROUND_TASK_KEY: task_id, BACKGROUND_STAGE_KEY: "followup"}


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
            [_user("a", _TASK), _said("b"), _late("r1"), _said("c")],
            None,
            id="a turn of the task's took up a result",
        ),
        pytest.param(
            [
                _user("a", _TASK),
                _held("r1"),
                _said("b"),
                _user("I answered", _WAKE),
                _late("r1"),
                _said("c"),
            ],
            None,
            id="an answered card of the task woke it",
        ),
        pytest.param(
            [
                _user("mine"),
                _held("r1"),
                _said("waiting"),
                _user("a", _TASK),
                _said("b"),
                _user("I answered", _WAKE),
                _late("r1"),
                _said("private"),
            ],
            ["a", "b"],
            id="a card from before the task was answered after it",
        ),
        pytest.param(
            [
                _user("a", _TASK),
                _held("r1"),
                _said("b"),
                _user("I answered", _WAKE),
                _late("r1"),
                _said("c"),
                _user("I answered", _WAKE),
                _said("private"),
            ],
            ["a", _stub("r1"), "b", "I answered", _late("r1").content, "c"],
            id="woken again when the task has no card left",
        ),
        pytest.param(
            [
                _user("a", _TASK),
                _held("r1"),
                _said("b"),
                _user("I answered", _WAKE),
                _said("It is held again"),
                _user("I answered", _WAKE),
                _late("r1"),
                _said("c"),
            ],
            None,
            id="its card was held again, then answered",
        ),
        pytest.param(
            [
                _user("mine"),
                _held("r0"),
                _late("r0"),
                _said("settled"),
                _user("a", _TASK),
                _held("r1"),
                _said("b"),
                _user("I answered", _WAKE),
                _said("It is held again"),
            ],
            None,
            id="its card was held again, with none of the user's open",
        ),
        pytest.param(
            [
                _user("mine"),
                _tool(_launched("t1")),
                _user("a", _TASK),
                _tool('{"note": "see t1"}'),
                _said("b"),
                _user("done", _followup("t1")),
                _said("private"),
            ],
            ["a", '{"note": "see t1"}', "b"],
            id="a result of the task's only mentions the user's background work",
        ),
        pytest.param(
            [
                _user("a", _TASK),
                _held("r1"),
                _said("b"),
                _user("I answered", _WAKE),
                _note("No credits left"),
            ],
            None,
            id="its card's turn was refused",
        ),
        pytest.param(
            [
                _user("a", _TASK),
                _held("r1"),
                _said("b"),
                _user("I answered", _WAKE),
                _note("No credits left"),
                _user("mine"),
                _said("private"),
            ],
            ["a", _stub("r1"), "b", "I answered", "No credits left"],
            id="its card's turn was refused, and the user went on",
        ),
        pytest.param(
            [
                _user("a", _TASK),
                _said("b"),
                _user("I answered", _WAKE),
                _note("No credits left"),
            ],
            ["a", "b"],
            id="the turn of the user's card was refused",
        ),
        pytest.param(
            [
                _user("mine"),
                _held("r1"),
                _user("a", _TASK),
                _late("r1"),
                _said("b"),
            ],
            None,
            id="the task's turn took up an older result",
        ),
        pytest.param(
            [_user("a", _TASK), _held("r1"), _said("b"), _user("I answered", _WAKE)],
            None,
            id="woken, with nothing said yet",
        ),
        pytest.param(
            [_user("a", _TASK), _said("b"), _user("I answered", _WAKE), _said("c")],
            ["a", "b"],
            id="woken by nobody knows what",
        ),
        pytest.param(
            [
                _user("a", _TASK),
                _tool(_launched("t1")),
                _said("b"),
                _user("done", _followup("t1")),
                _said("c"),
            ],
            None,
            id="its background work came back",
        ),
        pytest.param(
            [
                _user("a", _TASK),
                _held("r1"),
                _said("b"),
                _user("I answered", _WAKE),
                _late("r1", _launched("t1")),
                _said("started"),
                _user("done", _followup("t1")),
                _said("c"),
            ],
            None,
            id="background work it was allowed to start came back",
        ),
        pytest.param(
            [
                _user("mine"),
                _held("r1"),
                _user("a", _TASK),
                _late("r1", _launched("t1")),
                _said("b"),
                _user("done", _followup("t1")),
                _said("private"),
            ],
            ["a", _late("r1", _launched("t1")).content, "b"],
            id="background work the user was allowed to start came back",
        ),
        pytest.param(
            [
                _user("mine"),
                _tool(_launched("t1")),
                _user("a", _TASK),
                _said("b"),
                _user("done", _followup("t1")),
                _said("private"),
            ],
            ["a", "b"],
            id="background work from before the task came back",
        ),
        pytest.param(
            [_user("a", _TASK), _said("b"), _user(_NOTE, _SENT), _said("c")],
            None,
            id="the delegator wrote again",
        ),
        pytest.param(
            [_user("a", _TASK), _calling(), _user(_NOTE, _SENT), _said("c")],
            None,
            id="the delegator wrote into its own turn",
        ),
        pytest.param(
            [
                _user("a", _TASK),
                _said("b"),
                _user("mine"),
                _calling(),
                _user(_NOTE, _SENT),
                _said("private"),
            ],
            ["a", "b"],
            id="the delegator wrote into the user's turn",
        ),
        pytest.param(
            [_user("a", _SENT), _said("b"), _user("mine"), _said("c")],
            ["a", "b"],
            id="sent before tasks were marked",
        ),
        pytest.param(
            [
                _user("a", _SENT),
                _said("b"),
                _user("mine, cancelled in the queue"),
                _user("a second task", _SENT),
                _said("its answer"),
            ],
            None,
            id="a second one after an unanswered message, before they were marked",
        ),
        pytest.param(
            [_user("a"), _said("b"), _user("mine")],
            ["a", "b"],
            id="sent before messages named their sender",
        ),
    ],
)
def test_the_turn_ends_where_the_user_goes_on(rows, kept, runs_last):
    turn = delegated_turn(_loaded_from(0, rows), "delegator", runs_last=runs_last)

    if kept is None:
        assert turn is None
        return
    assert turn is not None and turn.ended
    assert [row.content for row in turn.messages] == kept


@pytest.mark.parametrize("runs_last", [False, True])
def test_a_message_before_the_answer_belongs_to_the_turn_that_runs_last(runs_last):
    rows = [_user("a", _TASK), _calling(), _user("and Friday"), _said("both")]

    turn = delegated_turn(_loaded_from(0, rows), "delegator", runs_last=runs_last)

    if runs_last:
        assert turn is None
    else:
        assert turn is not None and not turn.ended


@pytest.mark.parametrize("runs_last", [False, True])
@pytest.mark.parametrize(
    "after",
    [
        pytest.param(
            [
                _user("I answered", _WAKE),
                _late("r1"),
                _late("r2"),
                _said("both"),
            ],
            id="cards of both were answered at once",
        ),
        pytest.param(
            [
                _user("done", _followup("t2")),
                _late("r1"),
                _said("both"),
            ],
            id="its background work came back with a card of the user's",
        ),
        pytest.param(
            [_user("I answered", _WAKE), _said("private")],
            id="woken for a card nobody names",
        ),
        pytest.param(
            [
                _user("I answered", _WAKE),
                _said("It is held again"),
                _user("I answered", _WAKE),
                _late("r2"),
                _said("c"),
            ],
            id="its card or the user's was held again",
        ),
    ],
)
def test_a_turn_that_can_be_the_users_too_leaves_the_task_unfinished(after, runs_last):
    """What the task said before it is not its answer: it waits for something."""
    rows = [
        _user("mine"),
        _held("r1"),
        _user("a", _TASK),
        _held("r2"),
        _tool(_launched("t2")),
        _said("Waiting for your approval"),
        *after,
    ]

    turn = delegated_turn(_loaded_from(0, rows), "delegator", runs_last=runs_last)

    assert turn is not None and not turn.ended


def test_a_card_held_again_in_a_chat_not_loaded_whole_leaves_it_unfinished():
    """A card of the user's can be open further back."""
    rows = [
        _user("a", _TASK),
        _held("r1"),
        _said("b"),
        _user("I answered", _WAKE),
        _said("It is held again, or private"),
    ]

    turn = delegated_turn(_loaded_from(400, rows), "delegator", runs_last=False)

    assert turn is not None and not turn.ended


def test_text_that_looks_like_a_late_result_proves_nothing():
    """Typed while the task ran, about background work from before it."""
    typed = _late("r1", _launched("t1")).content or ""
    rows = [
        _user("mine"),
        _tool(_launched("t1")),
        _user("a", _TASK),
        _held("r1"),
        _user(typed),
        _said("b"),
        _user("done", _followup("t1")),
        _said("private"),
    ]

    turn = delegated_turn(_loaded_from(0, rows), "delegator", runs_last=True)

    assert turn is not None and turn.ended
    assert [row.content for row in turn.messages] == ["a", _stub("r1"), typed, "b"]


@pytest.mark.parametrize(
    "rows",
    [
        [_user("mine"), _said("c")],
        [_said("c")],
        # Sent into a turn whose start isn't loaded: maybe the user's.
        [_user(_NOTE, _SENT), _said("c")],
    ],
)
def test_a_task_older_than_the_loaded_messages_gives_nothing(rows):
    """A long chat is loaded from its end, maybe without any user message."""
    turn = delegated_turn(_loaded_from(400, rows), "delegator", runs_last=False)

    assert turn is not None
    assert (turn.ended, turn.messages) == (False, [])


@pytest.mark.parametrize("woken", [False, True])
def test_a_turn_longer_than_the_loaded_messages_is_its_own(woken):
    """Its cards were opened further back too."""
    wake = [_user("I answered", _WAKE), _late("r1")]
    thread = _loaded_from(
        400, [_said("still looking"), *(wake if woken else []), _said("found it")]
    )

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
