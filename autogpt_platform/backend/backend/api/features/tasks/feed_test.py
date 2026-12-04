"""The Home feed from task records: which cards, in which order, and the team
row that matches them. Pure: no database, no clock."""

from datetime import UTC, datetime, timedelta

from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus

from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskLink,
    ExpertTaskResult,
    ExpertTaskStep,
)
from backend.data.expert_task_reads import TaskChat

from .card_copy import idea_ask
from .feed import compose_home_feed
from .models import TaskExpert
from .views import ViewInputs

S = ExpertTaskStatus
NOW = datetime(2026, 12, 4, 9, 0, tzinfo=UTC)
MAX = TaskExpert(id="max", name="Max", role="Sales")
REMY = TaskExpert(id="remy", name="Remy", role="Email")


def _task(
    task_id: str,
    status: ExpertTaskStatus,
    *,
    session_id: str | None = None,
    expert_id: str | None = "max",
    age_hours: int = 1,
    **fields: object,
) -> ExpertTask:
    at = NOW - timedelta(hours=age_hours)
    values: dict[str, object] = {
        "id": task_id,
        "user_id": "u1",
        "expert_id": expert_id,
        "session_id": session_id or f"chat-{task_id}",
        "from_session_id": None,
        "start_message_id": None,
        "start_sequence": None,
        "origin_ref": f"ref-{task_id}",
        "title": f"Task {task_id}",
        "status": status,
        "origin": ExpertTaskOrigin.TODO_LIST,
        "steps": [],
        "standing": None,
        "waiting_on": None,
        "result": None,
        "next_step": None,
        "last_sequence": 0,
        "skipped_at": None,
        "seen_at": None,
        "finished_at": None,
        "last_turn_at": at,
        "version": 1,
        "created_at": at,
        "updated_at": at,
    }
    return ExpertTask.model_validate(values | fields)


def _chat(session_id: str, status: str = "idle", **fields: object) -> TaskChat:
    return TaskChat.model_validate(
        {
            "session_id": session_id,
            "expert_id": None,
            "title": None,
            "chat_status": status,
            "archived": False,
        }
        | fields
    )


def _approval(
    task_id: str, review_id: str, *, subject: str = "email", turn: str = "t1"
) -> ExpertTaskLink:
    return ExpertTaskLink(
        id=f"link-{review_id}",
        task_id=task_id,
        kind="approval",
        ref_id=review_id,
        tool_call_id=f"call-{review_id}",
        state="waiting",
        data={"subject_key": subject, "tool": "send_email", "turn": turn},
        created_at=NOW,
        updated_at=NOW,
    )


def _review(review_id: str, age_hours: int = 2) -> PendingHumanReviewModel:
    return PendingHumanReviewModel.model_validate(
        {
            "node_exec_id": review_id,
            "node_id": "",
            "user_id": "u1",
            "graph_exec_id": "",
            "graph_id": "",
            "graph_version": 0,
            "payload": {
                "tool": "send_email",
                "tool_call_id": f"call-{review_id}",
                "headline": {"ask": "Send an email", "object": review_id},
            },
            "instructions": None,
            "editable": True,
            "status": "WAITING",
            "created_at": NOW - timedelta(hours=age_hours),
        }
    )


def _feed(tasks, *, finished=(), links=None, reviews=(), chats=None, ideas=()):
    chats = chats or {}
    every = [*tasks, *finished]
    inputs = ViewInputs(
        links=links or {},
        chats={
            t.session_id: chats.get(t.session_id, _chat(t.session_id)) for t in every
        },
        reviews={review.node_exec_id: review for review in reviews},
        experts={"max": MAX, "remy": REMY},
    )
    return compose_home_feed(
        open_tasks=list(tasks),
        finished_tasks=list(finished),
        finished_this_week=len(finished),
        inputs=inputs,
        roster=[MAX, REMY],
        ideas=list(ideas),
    )


def test_needs_you_first_by_what_it_holds_up_then_oldest_then_results():
    question = _task(
        "q", S.NEEDS_YOU, session_id="shared", waiting_on="Your answer", age_hours=1
    )
    blocked = _task("a", S.NEEDS_YOU, session_id="shared", age_hours=1)
    stuck_old = _task("s1", S.STUCK, age_hours=30)
    stuck_new = _task("s2", S.STUCK, age_hours=2)
    done = _task(
        "d", S.DONE, finished_at=NOW, result=ExpertTaskResult(summary="All set")
    )

    feed = _feed(
        [stuck_new, blocked, stuck_old, question],
        finished=[done],
        links={"a": [_approval("a", "r1"), _approval("a", "r2")]},
        reviews=[_review("r1", 1), _review("r2", 1)],
        chats={
            "shared": _chat(
                "shared",
                question="Which list?",
                question_asked_at=NOW - timedelta(hours=1),
            )
        },
    )

    assert [card.task.id for card in feed.cards] == ["q", "s1", "s2", "a", "d"]
    assert feed.cards[0].kind == "question"
    assert feed.cards[0].ask == "Which list?"
    assert feed.cards[0].holds == 2
    assert feed.cards[-1].kind == "result"
    assert feed.idea is None


def test_approvals_of_one_kind_and_park_are_one_card_never_across_tasks():
    first = _task("t1", S.NEEDS_YOU)
    second = _task("t2", S.NEEDS_YOU)
    links = {
        "t1": [
            _approval("t1", "r1"),
            _approval("t1", "r2"),
            _approval("t1", "r3", turn="t2"),
            _approval("t1", "r4", subject="calendar"),
        ],
        "t2": [_approval("t2", "r5")],
    }

    feed = _feed(
        [first, second],
        links=links,
        reviews=[_review(f"r{n}") for n in range(1, 6)],
    )

    parts = sorted(
        sorted(part.review_id for part in card.approvals) for card in feed.cards
    )
    assert parts == [["r1", "r2"], ["r3"], ["r4"], ["r5"]]
    assert all(card.kind == "approvals" for card in feed.cards)
    assert {card.task.id for card in feed.cards if len(card.approvals) == 2} == {"t1"}
    assert len({card.id for card in feed.cards}) == 4


def test_an_answered_approval_is_not_a_part():
    task = _task("t1", S.NEEDS_YOU)
    feed = _feed(
        [task],
        links={"t1": [_approval("t1", "r1"), _approval("t1", "gone")]},
        reviews=[_review("r1")],
    )
    assert [p.review_id for card in feed.cards for p in card.approvals] == ["r1"]


def test_a_skipped_card_goes_to_the_back_and_stays_marked():
    skipped = _task("old", S.STUCK, age_hours=40, skipped_at=NOW)
    other = _task("new", S.STUCK, age_hours=1)
    done = _task("d", S.DONE, finished_at=NOW)

    feed = _feed([skipped, other], finished=[done])

    assert [card.task.id for card in feed.cards] == ["new", "d", "old"]
    assert feed.cards[-1].skipped
    assert feed.cards[-1].task.skipped


def test_a_turn_after_the_skip_brings_the_card_back():
    task = _task(
        "t",
        S.STUCK,
        age_hours=40,
        skipped_at=NOW - timedelta(hours=2),
        last_turn_at=NOW - timedelta(hours=1),
    )
    other = _task("new", S.STUCK, age_hours=0)

    feed = _feed([task, other])

    assert [card.task.id for card in feed.cards] == ["t", "new"]
    assert not feed.cards[0].skipped


def test_a_running_chat_shows_working_and_asks_nothing():
    task = _task("t", S.NEEDS_YOU, waiting_on="Your answer")
    feed = _feed([task], chats={"chat-t": _chat("chat-t", "running")})

    assert feed.cards == []
    assert feed.summary.working == 1
    max_row = next(row for row in feed.team if row.expert == MAX)
    assert max_row.state == "working"


def test_an_archived_chat_cancels_and_leaves_home():
    task = _task("t", S.STUCK)
    feed = _feed([task], chats={"chat-t": _chat("chat-t", archived=True)})
    assert feed.cards == []


def test_seen_results_are_not_cards_but_stay_in_the_finished_list():
    seen = _task("seen", S.DONE, finished_at=NOW, seen_at=NOW)
    new = _task("new", S.DONE, finished_at=NOW - timedelta(hours=1))
    feed = _feed([], finished=[seen, new])

    assert [card.task.id for card in feed.cards] == ["new"]
    assert [view.id for view in feed.finished] == ["seen", "new"]
    assert feed.finished_this_week == 2


def test_team_row_counts_match_the_cards():
    feed = _feed(
        [
            _task("a", S.STUCK, expert_id="max"),
            _task("b", S.STUCK, expert_id="max"),
            _task("c", S.SCHEDULED, expert_id="remy"),
            _task("o", S.STUCK, expert_id=None),
        ],
        finished=[_task("d", S.DONE, expert_id="remy", finished_at=NOW)],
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


def test_a_quiet_day_has_one_idea_and_the_team_ready():
    feed = _feed([], ideas=[])
    assert feed.cards == [] and feed.idea is None
    assert [row.state for row in feed.team] == ["ready", "ready", "ready"]
    assert feed.team[0].expert is None


def test_idea_asks_in_first_person():
    assert (
        idea_ask("Find 20 design agencies in Berlin")
        == "Want me to find 20 design agencies in Berlin?"
    )
    assert idea_ask("LinkedIn posts for the week.") == (
        "Want me to start “LinkedIn posts for the week”?"
    )
    assert idea_ask("A digest of yesterday's orders") == (
        "Want me to start “A digest of yesterday's orders”?"
    )


def test_stuck_names_the_step_that_failed():
    task = _task(
        "t",
        S.STUCK,
        steps=[
            ExpertTaskStep(name="List them", state="done"),
            ExpertTaskStep(name="Export the invoices", state="failed"),
        ],
    )
    card = _feed([task]).cards[0]
    assert card.kind == "stuck"
    assert "Export the invoices" in card.ask
