"""Why a closed task closed, where a moved one went, and the words it started
from, as the API shows them from what was read in bulk. Pure."""

from datetime import timedelta

import pytest

from backend.data.expert_task_models import ExpertTaskEvent

from .feed_fixtures import MAX, NOW, REMY, S, chat_row, task_row
from .views import START_TEXT_MAX_CHARS, ViewInputs, task_view


def _event(task_id: str, kind: str, minutes: int = 0, **data) -> ExpertTaskEvent:
    return ExpertTaskEvent.model_validate(
        {
            "id": f"{task_id}-{kind}-{minutes}",
            "task_id": task_id,
            "user_id": "u1",
            "kind": kind,
            "level": None,
            "turn_id": None,
            "data": data,
            "created_at": NOW + timedelta(minutes=minutes),
        }
    )


def _inputs(*events: ExpertTaskEvent, **fields) -> ViewInputs:
    by_task: dict[str, list[ExpertTaskEvent]] = {}
    for event in events:
        by_task.setdefault(event.task_id, []).append(event)
    return ViewInputs(
        close_events=by_task, experts={"max": MAX, "remy": REMY}, **fields
    )


@pytest.mark.parametrize("reason", ["untracked", "reassigned", "expert_reset"])
def test_a_cancelled_task_says_why_it_closed(reason):
    task = task_row("t", S.CANCELLED)

    view = task_view(task, _inputs(_event("t", "cancelled", reason=reason)))

    assert view.cancel_reason == reason


def test_a_task_closed_with_its_chat_reads_as_archived():
    """The keeper closes the task of an archived chat with no reason of its
    own; an open task in an archived chat reads as closed the same way."""
    closed = task_row("c", S.CANCELLED, session_id="gone")
    still_open = task_row("o", S.NEEDS_YOU, session_id="gone")
    inputs = _inputs(
        _event("c", "cancelled"), chats={"gone": chat_row("gone", archived=True)}
    )

    assert task_view(closed, inputs).cancel_reason == "archived"
    assert task_view(still_open, inputs).cancel_reason == "archived"


def test_a_stopped_task_whose_chat_was_archived_since_reads_as_archived():
    """Tracking it again needs the chat; once the chat is archived (its
    Expert was reset), the task says it closed with its chat, so nothing
    offers to track it. One moved elsewhere, or closed by the reset, keeps
    its own reason."""
    gone = {"gone": chat_row("gone", archived=True)}
    stopped = task_row("s", S.CANCELLED, session_id="gone")
    moved = task_row("m", S.CANCELLED, session_id="gone")
    reset = task_row("r", S.CANCELLED, session_id="gone")
    inputs = _inputs(
        _event("s", "cancelled", reason="untracked"),
        _event("m", "cancelled", reason="reassigned"),
        _event("r", "cancelled", reason="expert_reset"),
        chats=gone,
    )

    assert task_view(stopped, inputs).cancel_reason == "archived"
    assert task_view(moved, inputs).cancel_reason == "reassigned"
    assert task_view(reset, inputs).cancel_reason == "expert_reset"


def test_an_open_or_finished_task_has_no_cancel_reason():
    for status in (S.WORKING, S.NEEDS_YOU, S.DONE):
        view = task_view(task_row("t", status), _inputs())
        assert view.cancel_reason is None and view.moved_to is None


def test_a_cancelled_task_with_an_unknown_reason_says_none():
    task = task_row("t", S.CANCELLED)

    view = task_view(task, _inputs(_event("t", "cancelled", reason="someday")))

    assert view.cancel_reason is None


def test_a_moved_task_says_who_has_it_now_and_where():
    """Where it went includes the organization and team the new chat is in
    now, which its link opens."""
    task = task_row("t", S.CANCELLED)
    moved = _event(
        "t",
        "reassigned",
        to_task_id="t2",
        to_session_id="chat-remy",
        to_expert_id="remy",
    )
    new_chat = chat_row("chat-remy", organization_id="acme", team_id="beta")

    view = task_view(
        task,
        _inputs(
            moved,
            _event("t", "cancelled", 1, reason="reassigned"),
            moved_chats={"chat-remy": new_chat},
        ),
    )

    assert view.moved_to is not None
    assert view.moved_to.model_dump() == {
        "task_id": "t2",
        "session_id": "chat-remy",
        "organization_id": "acme",
        "team_id": "beta",
        "expert_id": "remy",
        "expert_name": "Remy",
    }


def test_a_moved_task_whose_new_chat_did_not_load_names_no_place():
    task = task_row("t", S.CANCELLED)
    moved = _event("t", "reassigned", to_task_id="t2", to_session_id="chat-remy")

    view = task_view(
        task, _inputs(moved, _event("t", "cancelled", 1, reason="reassigned"))
    )

    assert view.moved_to is not None
    assert (view.moved_to.organization_id, view.moved_to.team_id) == (None, None)


def test_a_stopped_task_went_nowhere():
    task = task_row("t", S.CANCELLED)

    view = task_view(task, _inputs(_event("t", "cancelled", reason="untracked")))

    assert view.moved_to is None


def test_the_start_message_is_quoted_short_and_without_server_context():
    long_ask = "Follow up with every quote request from last week " * 10
    task = task_row("t", S.WORKING, start_message_id="m1")
    other = task_row("u", S.WORKING, start_message_id="m2")
    none = task_row("n", S.WORKING)
    inputs = _inputs(
        start_texts={
            "m1": "<user_context>\nplan: pro\n</user_context>\n\n" + long_ask,
            "m2": "Find  20 agencies\nin Berlin",
        }
    )

    quoted = task_view(task, inputs).start_text

    assert quoted is not None and len(quoted) <= START_TEXT_MAX_CHARS
    assert quoted.startswith("Follow up with every quote request")
    assert quoted.endswith("…")
    assert task_view(other, inputs).start_text == "Find 20 agencies in Berlin"
    assert task_view(none, inputs).start_text is None
