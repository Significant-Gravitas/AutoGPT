import json

import pytest

from backend.copilot.background_task import (
    BACKGROUND_NOTICE_KEY,
    BACKGROUND_STAGE_KEY,
    BACKGROUND_TASK_KEY,
)
from backend.copilot.gate.held import _WAKE_KEY, HeldCall, _result_row
from backend.copilot.markers import append_error_marker
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.pending_messages import (
    PendingMessage,
    PendingReport,
    report_block,
)
from backend.copilot.stream_registry import CANCELLED_MESSAGE
from backend.copilot.tree import HELD_IN_TREES_KEY, TREE_KEY, root_envelope
from backend.copilot.turn_queue import _refusal

from .delegated_turn import delegated_turn
from .expert_delegation import DELEGATED_TASK_KEY, SESSION_MESSAGE_OPENING
from .models import ApprovalRequiredResponse, SubSessionStatusResponse

_SENT = {"from_session_id": "delegator"}
_TASK = {**_SENT, DELEGATED_TASK_KEY: True}
_NOTE = f'{SESSION_MESSAGE_OPENING}"delegator">\nby the way\n</session_message>'

# The trees of the task and of a turn of the user's.
_T, _M = "task-tree", "users-tree"


def _user(content: str, metadata: dict | None = None) -> ChatMessage:
    return ChatMessage(role="user", content=content, metadata=metadata)


def _said(content: str) -> ChatMessage:
    return ChatMessage(role="assistant", content=content)


def _calling() -> ChatMessage:
    return ChatMessage(role="assistant", content="", tool_calls=[{"id": "a"}])


def _starting(task_id: str, name: str = "run_sub_session", **args) -> list[ChatMessage]:
    """A call as the engines save it, and its result: a background subtask."""
    function = {"name": name, "arguments": json.dumps(args)}
    call = {"id": "launch", "type": "function", "function": function}
    return [
        ChatMessage(role="assistant", content="", tool_calls=[call]),
        ChatMessage(role="tool", content=_launched(task_id), tool_call_id="launch"),
    ]


def _tool(content: str) -> ChatMessage:
    return ChatMessage(role="tool", content=content, tool_call_id="a")


def _note(reason: str, tree: str | None = None) -> ChatMessage:
    """What the queue leaves when it does not start a waiting turn."""
    return ChatMessage(role="assistant", content=reason, metadata=_refusal(tree))


def _woken(*trees: str | None) -> ChatMessage:
    """What starts a turn for answered cards that turns in *trees* had opened."""
    return _user("I answered", {_WAKE_KEY: True, HELD_IN_TREES_KEY: [*trees]})


def _stub(review_id: str | None) -> str:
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


def _sent_to(chat_id: str) -> str:
    """What ``delegate_to_expert`` gives back while the expert works on."""
    return SubSessionStatusResponse(
        message="Ada is still running.", status="running", sub_session_id=chat_id
    ).model_dump_json()


def _delegating(chat_id: str) -> list[ChatMessage]:
    call, result = _starting("", "delegate_to_expert")
    return [call, result.model_copy(update={"content": _sent_to(chat_id)})]


def _late(
    review_id: str,
    tree: str | None = _T,
    output: str = "Done",
    tool: str = "run_sub_session",
) -> ChatMessage:
    """The late result of an approved call, as the gate writes it. It names a call
    id the SDK engine makes up, not the saved one."""
    call = HeldCall(
        review_id=review_id,
        tool_name=tool,
        tool_call_id="sdk-1",
        args={},
        envelope=root_envelope(tree) if tree else None,
    )
    result = _result_row(call, output, "approved")
    return _user(result.content, result.metadata)


def _followup(task_id: str, tree: str = _T) -> ChatMessage:
    return _user(
        "The subtask is done",
        {
            BACKGROUND_TASK_KEY: task_id,
            BACKGROUND_NOTICE_KEY: task_id,
            BACKGROUND_STAGE_KEY: "followup",
            TREE_KEY: tree,
        },
    )


def _notice(task_id: str) -> ChatMessage:
    """What is left for a subtask that gets no follow-up."""
    metadata = {BACKGROUND_NOTICE_KEY: task_id}
    return ChatMessage(role="assistant", content="It couldn't run", metadata=metadata)


def _report(chat_id: str = "child") -> ChatMessage:
    """What the end of a turn in another chat leaves in the one that asked for it."""
    report = PendingReport(
        from_session_id=chat_id, from_name="Ada", title="Ada finished"
    )
    pending = PendingMessage(content=report_block("Ada finished."), report=report)
    return _user(pending.content, pending.row_metadata())


_ASKED = _user("a", {**_TASK, TREE_KEY: _T})
_WAITING = _said("Waiting for your approval")
_PRIVATE = _said("private")


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param([_ASKED], id="it waits for its turn"),
        pytest.param([_ASKED, _calling(), _tool("{}"), _said("b")], id="it answered"),
        pytest.param(
            [_ASKED, _said("b"), _user("mine"), _user("d", _TASK)],
            id="a second task after the user",
        ),
        pytest.param(
            [
                _user("a", _SENT),
                _said("b"),
                _user("mine, cancelled in the queue"),
                _user("a second task", _SENT),
                _said("its answer"),
            ],
            id="a second one after an unanswered message, before they were marked",
        ),
        pytest.param(
            [_ASKED, _said("b"), _user(_NOTE, _SENT), _said("c")],
            id="the delegator wrote again",
        ),
        pytest.param(
            [_ASKED, _calling(), _user(_NOTE, _SENT), _said("c")],
            id="the delegator wrote into its own turn",
        ),
        pytest.param(
            [_ASKED, _held("r1"), _WAITING, _woken(_T), _late("r1"), _said("c")],
            id="its card was answered",
        ),
        pytest.param(
            [
                _ASKED,
                _held("r1"),
                _held("r2"),
                _WAITING,
                _woken(_T, _T),
                _late("r1"),
                _late("r2"),
                _said("c"),
            ],
            id="both its cards were answered at once",
        ),
        pytest.param(
            [_ASKED, _held("r1"), _calling(), _late("r1"), _said("c")],
            id="its running turn took up the result",
        ),
        pytest.param(
            [
                _ASKED,
                _held("r1"),
                _WAITING,
                _woken(_T),
                _said("It is held again"),
                _woken(_T),
                _late("r1"),
                _said("c"),
            ],
            id="its card was held again",
        ),
        pytest.param(
            [
                _ASKED,
                _held("r1"),
                _WAITING,
                _woken(_T),
                _late("r1", output=_stub("r2")),
                _WAITING,
                _woken(_T),
                _late("r2"),
                _said("c"),
            ],
            id="its approved call opened another card",
        ),
        pytest.param(
            [_ASKED, _held("r1"), _WAITING, _woken(_T), _note("No credits", _T)],
            id="its card's turn was refused",
        ),
        pytest.param(
            [_ASKED, *_starting("t1"), _said("b"), _followup("t1"), _said("c")],
            id="its background work came back",
        ),
        pytest.param(
            [
                _ASKED,
                _held("r1"),
                _WAITING,
                _woken(_T),
                _late("r1", output=_launched("t1")),
                _said("started"),
                _followup("t1"),
                _said("c"),
            ],
            id="background work it was allowed to start came back",
        ),
        pytest.param(
            [
                _ASKED,
                *_starting("t1"),
                _said("b"),
                _followup("t1"),
                _notice("t1"),
            ],
            id="its background work could not come back",
        ),
        pytest.param(
            [
                _ASKED,
                *_delegating("child"),
                _calling(),
                _report("child"),
                _said("c"),
            ],
            id="a chat it handed work to reported back",
        ),
        pytest.param(
            [
                _ASKED,
                _held("r1"),
                _WAITING,
                _woken(_T),
                _late("r1", output=_sent_to("child"), tool="delegate_to_expert"),
                _report("child"),
                _said("c"),
            ],
            id="one it was allowed to hand work to did",
        ),
    ],
)
def test_the_whole_thread_is_the_tasks(rows):
    assert delegated_turn(_loaded_from(0, rows), "delegator") is None


@pytest.mark.parametrize("sender", ["child", "else"])
def test_a_report_that_waited_does_not_cut_the_next_task(sender):
    """The turn of a task saves what waited for the chat right after the task."""
    first = [_ASKED, *_delegating("child"), _said("Asked Ada")]
    second = [_user("a2", {**_TASK, TREE_KEY: _M}), _report(sender), _said("b2")]

    turn = delegated_turn(_loaded_from(0, [*first, *second]), "delegator")

    assert turn is None or turn.went_on is None
    assert turn is None or [row.content for row in turn.messages] == [
        row.content for row in second
    ]


# Rows from before the task: a card and background work of the user's.
_BEFORE = [_user("mine"), _held("r0"), *_starting("t0"), _WAITING]


@pytest.mark.parametrize(
    "went_on",
    [
        pytest.param([_user("mine")], id="the user wrote"),
        pytest.param(
            [_user("mine"), _calling(), _user(_NOTE, _SENT)],
            id="the user wrote, and the delegator into their turn",
        ),
        pytest.param(
            [_user("mine"), _WAITING, _woken(_T), _late("r1")],
            id="the user wrote, and a card is answered",
        ),
        pytest.param([_woken(_M), _late("r0", _M)], id="the user's card was answered"),
        pytest.param([_woken(_M)], id="the user's card was held again"),
        pytest.param([_late("r0", _M)], id="a turn took up the result of their card"),
        pytest.param([_note("No credits", _M)], id="their card's turn was refused"),
        pytest.param(
            [_note("Limits lost")], id="a card's turn was, nobody knows whose"
        ),
        pytest.param([_followup("t0", _M)], id="their background work came back"),
        pytest.param(
            [_followup("t0", _T)], id="their background work ran in the task's tree"
        ),
        pytest.param([_notice("t0")], id="their background work could not come back"),
        pytest.param(
            [_woken(_T), _late("rA")],
            id="a card of another task of the same turn was answered",
        ),
        pytest.param(
            [_user("I answered", {_WAKE_KEY: True}), _late("r1", None)],
            id="a wake from before trees were kept",
        ),
        pytest.param(
            [_user("I answered", {_WAKE_KEY: True, TREE_KEY: _T})],
            id="one that waited in the queue names its latest card only",
        ),
        pytest.param([_woken(None)], id="a card whose tree was lost"),
        pytest.param([_user("from another chat", {"from_session_id": "else"})]),
    ],
)
@pytest.mark.parametrize(
    "own, ended",
    [
        pytest.param([_ASKED, _said("b")], True, id="answered"),
        pytest.param(
            [_ASKED, *_delegating("child"), _said("b"), _report("child")],
            True,
            id="answered before a chat it handed work to reported back",
        ),
        pytest.param(
            [_ASKED, _held("r1"), _WAITING, _woken(_T), _late("r1"), _said("b")],
            True,
            id="answered after its card",
        ),
        pytest.param(
            [
                _ASKED,
                *_starting("t1"),
                _said("Started it"),
                _followup("t1"),
                _said("b"),
            ],
            True,
            id="answered after its background work",
        ),
        pytest.param(
            [_ASKED, _tool(_stub(None)), _said("b")],
            True,
            id="answered after a call was refused",
        ),
        pytest.param([_ASKED, _note("Cancelled", _T)], True, id="cancelled"),
        pytest.param([_ASKED], False, id="not started"),
        pytest.param([_ASKED, _calling()], False, id="at work"),
    ],
)
def test_nothing_is_read_from_the_first_row_that_is_not_the_tasks(own, ended, went_on):
    rows = [*_BEFORE, *own, *went_on, _PRIVATE, _woken(_T), _late("r1"), _PRIVATE]

    turn = delegated_turn(_loaded_from(0, rows), "delegator")

    assert turn is not None and turn.went_on is not None
    assert [row.content for row in turn.messages] == [row.content for row in own]
    assert turn.went_on.content == went_on[0].content
    assert turn.ended is ended


@pytest.mark.parametrize(
    "went_on",
    [
        pytest.param([_user("and email Bob"), _held("r9")], id="the user wrote"),
        pytest.param([_woken(_T, _M), _late("r1")], id="woken for cards of both"),
        pytest.param([_woken(_T, None), _late("r1")], id="with one nobody can tell"),
        pytest.param([_woken(_T, _T, _T, _T), _late("r1")], id="more than it has"),
        pytest.param([_followup("t0")], id="background work of the user's came back"),
        pytest.param([_late("r1", _M)], id="a card of the user's with the same id"),
        pytest.param([_late("rA")], id="a turn took up the result of another task's"),
        pytest.param([_note("No credits", _M)], id="their card's turn was refused"),
    ],
)
@pytest.mark.parametrize(
    "waits_for",
    [
        pytest.param([_held("r1")], id="a card"),
        pytest.param([_held("r1"), *_starting("t1")], id="a card and a subtask"),
        pytest.param([_held("r1"), _held("r2"), _held("r3")], id="three cards"),
        pytest.param(
            [_held("r1"), _WAITING, _woken(_T), _said("It is held again")],
            id="a card that was held again",
        ),
    ],
)
def test_a_task_that_still_waited_has_no_answer(waits_for, went_on):
    rows = [*_BEFORE, _ASKED, *waits_for, _WAITING, *went_on, _PRIVATE]

    turn = delegated_turn(_loaded_from(0, rows), "delegator")

    assert turn is not None and not turn.ended
    assert len(turn.messages) == len(waits_for) + 2


@pytest.mark.parametrize(
    "refused",
    [
        pytest.param([_woken(_T), _note("No credits", _T)], id="named"),
        # Without its envelope the card's turn is refused before there is a wake.
        pytest.param([_note("No credits")], id="unnamed"),
    ],
)
def test_a_refused_turn_of_the_tasks_card_is_told_after_the_user_went_on(refused):
    """Its card is still open then, for the next turn."""
    rows = [_ASKED, _held("r1"), _WAITING, *refused, _user("mine"), _PRIVATE]

    turn = delegated_turn(_loaded_from(0, rows), "delegator")

    assert turn is not None and turn.ended
    assert turn.messages[-1].content == "No credits"


@pytest.mark.parametrize(
    "launch",
    [
        pytest.param([_calling(), _tool(_launched("t0"))], id="by another call"),
        pytest.param(_starting("t0", "web_fetch"), id="by another tool"),
        pytest.param(
            [_held("r1"), _late("r1", output=_launched("t0"), tool="lookup")],
            id="by an approved call of another tool",
        ),
    ],
)
def test_output_that_looks_like_a_launch_starts_nothing(launch):
    """What a tool reads can hold anything, the id of the user's subtask too."""
    rows = [*_BEFORE, _ASKED, *launch, _said("b"), _followup("t0"), _PRIVATE]

    turn = delegated_turn(_loaded_from(0, rows), "delegator")

    assert turn is not None and turn.ended
    assert [row.content for row in turn.messages][-1] == "b"


def test_background_work_started_through_the_dispatcher_is_the_tasks():
    launch = _starting("t1", "run_capability", id="tool:run_sub_session", input={})
    rows = [_ASKED, *launch, _said("Started it"), _followup("t1"), _said("b")]

    assert delegated_turn(_loaded_from(0, rows), "delegator") is None


def test_a_task_that_still_waited_for_its_background_work_has_no_answer():
    rows = [_ASKED, *_starting("t1"), _said("Started it"), _user("mine")]

    turn = delegated_turn(_loaded_from(0, rows), "delegator")

    assert turn is not None and not turn.ended


def test_a_row_taken_up_after_the_result_of_the_tasks_card_leaves_no_answer():
    """Both answers reached one turn, so what it says can be about either."""
    rows = [
        *_BEFORE,
        *[_ASKED, _held("r1"), _WAITING, _woken(_T), _late("r1")],
        *[_late("r0", _M), _PRIVATE],
    ]

    turn = delegated_turn(_loaded_from(0, rows), "delegator")

    assert turn is not None and not turn.ended
    assert _PRIVATE.content not in [row.content for row in turn.messages]


@pytest.mark.parametrize("waits_for", [[], [_held("r1"), *_starting("t1")]])
def test_a_task_that_was_stopped_is_told_as_stopped(waits_for):
    thread = _loaded_from(0, [_ASKED, *waits_for])
    append_error_marker(thread, CANCELLED_MESSAGE, retryable=False)
    thread.messages.append(_user("mine"))

    turn = delegated_turn(thread, "delegator")

    assert turn is not None and turn.ended


@pytest.mark.parametrize("task", [_user("a", _TASK), _user("a", _SENT), _user("a")])
def test_a_task_from_before_trees_ends_where_the_user_goes_on(task):
    """Before messages named their sender, it is what opened the thread."""
    rows = [task, _said("b"), _user("mine"), _PRIVATE]

    turn = delegated_turn(_loaded_from(0, rows), "delegator")

    assert turn is not None and turn.ended
    assert [row.content for row in turn.messages] == ["a", "b"]


def test_a_card_proves_nothing_for_a_task_without_a_tree():
    rows = [_user("a", _TASK), _held("r1"), _WAITING, _woken(None), _PRIVATE]

    turn = delegated_turn(_loaded_from(0, rows), "delegator")

    assert turn is not None and not turn.ended


def test_text_that_looks_like_a_late_result_ends_the_task():
    rows = [_ASKED, _held("r1"), _user(_late("r1").content or ""), _PRIVATE]

    turn = delegated_turn(_loaded_from(0, rows), "delegator")

    assert turn is not None and not turn.ended
    assert len(turn.messages) == 2


@pytest.mark.parametrize(
    "rows",
    [
        [_user("mine"), _said("c")],
        # Maybe after a message of the user's that isn't loaded either.
        [_said("c")],
        [_user(_NOTE, _SENT), _said("c")],
    ],
)
def test_a_task_older_than_the_loaded_messages_gives_nothing(rows):
    """A long chat is loaded from its end, maybe without any user message."""
    turn = delegated_turn(_loaded_from(400, rows), "delegator")

    assert turn is not None
    assert (turn.ended, turn.messages) == (False, [])


@pytest.mark.parametrize("after", [[], [_user("mine"), _PRIVATE]])
def test_what_it_thought_after_its_last_words_does_not_undo_them(after):
    thought = ChatMessage(role="reasoning", content="hm")
    rows = [_ASKED, _said("b"), thought, *after]

    turn = delegated_turn(_loaded_from(0, rows), "delegator")

    assert turn is None if not after else turn is not None and turn.ended


@pytest.mark.parametrize(
    "task_id, kept", [("t-1", ["a", "b"]), ("t-2", None), (None, None), ("t-9", [])]
)
def test_a_task_is_found_by_its_name_and_ends_at_the_next(task_id, kept):
    def task(content, name):
        return _user(content, {**_SENT, DELEGATED_TASK_KEY: name, TREE_KEY: _T})

    rows = [task("a", "t-1"), _said("b"), task("c", "t-2"), _said("d")]

    turn = delegated_turn(_loaded_from(0, rows), "delegator", task_id)

    if kept is None:
        assert turn is None
        return
    assert turn is not None and turn.ended is bool(kept)
    assert [row.content for row in turn.messages] == kept


def test_a_thread_without_messages_has_no_turn():
    assert delegated_turn(_loaded_from(0, []), "delegator") is None


def _loaded_from(sequence: int, rows: list[ChatMessage]) -> ChatSession:
    thread = ChatSession.new("user-1", dry_run=False)
    thread.messages = [
        row.model_copy(update={"sequence": sequence + index})
        for index, row in enumerate(rows)
    ]
    return thread
