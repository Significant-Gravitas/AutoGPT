"""Task rows, chats and approval cards for the Home feed's pure tests, and
``compose`` to build the feed from them. No database, no clock."""

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

import pytest
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus

from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskFile,
    ExpertTaskLink,
    ExpertTaskResult,
)
from backend.data.expert_task_reads import AskingText, TaskChat

from .feed import compose_home_feed
from .models import HomeFeed, HomeIdea, TaskExpert
from .views import TaskCadence, ViewInputs, answers_by_task

S = ExpertTaskStatus
NOW = datetime(2026, 12, 4, 9, 0, tzinfo=UTC)
MAX = TaskExpert(id="max", name="Max", role="Sales")
REMY = TaskExpert(id="remy", name="Remy", role="Email")
OFFSITE = "Plan the offsite"
_FOUND = "Three venues are free that day."
# A finished task's result, and the words Home and the chat card lead it with.
RESULT_LEADS = [
    pytest.param(
        ExpertTaskResult(summary="Emailed all three venues", found=_FOUND),
        _FOUND,
        id="what was found",
    ),
    pytest.param(
        ExpertTaskResult(summary="Emailed all three venues"),
        "Emailed all three venues",
        id="the keeper's result line",
    ),
    pytest.param(None, f"I finished “{OFFSITE}”.", id="no result line"),
    pytest.param(
        ExpertTaskResult(files=[ExpertTaskFile(id="f1", name="venues.md")]),
        f"I finished “{OFFSITE}”.",
        id="only the plain line",
    ),
]


def task_row(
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


def chat_row(session_id: str, status: str = "idle", **fields: object) -> TaskChat:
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


def approval_link(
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


def waiting_card(review_id: str, age_hours: int = 2) -> PendingHumanReviewModel:
    return _card(review_id, "WAITING", NOW - timedelta(hours=age_hours))


def answered_card(
    review_id: str, approved: bool, at: datetime | None
) -> PendingHumanReviewModel:
    """An approval card answered at *at* (None: a row with no answer time),
    which no keeper run has read yet."""
    created = (at or NOW) - timedelta(hours=2)
    card = _card(review_id, "APPROVED" if approved else "REJECTED", created)
    return card.model_copy(update={"reviewed_at": at})


def _card(review_id: str, status: str, created_at: datetime) -> PendingHumanReviewModel:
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
            "status": status,
            "created_at": created_at,
        }
    )


def compose(
    tasks: Sequence[ExpertTask],
    *,
    finished: Sequence[ExpertTask] = (),
    links: dict[str, list[ExpertTaskLink]] | None = None,
    reviews: Sequence[PendingHumanReviewModel] = (),
    chats: dict[str, TaskChat] | None = None,
    ideas: Sequence[HomeIdea] = (),
    experts: dict[str, TaskExpert] | None = None,
    asking_texts: dict[str, AskingText] | None = None,
    asking_unread: bool = False,
    deliveries: dict[str, list[datetime]] | None = None,
    cadences: dict[str, TaskCadence] | None = None,
) -> HomeFeed:
    chats = chats or {}
    every = [*tasks, *finished]
    # As view_reads reads them: the cards still waiting, and apart from them
    # those answered since, read against NOW.
    waiting = {r.node_exec_id: r for r in reviews if str(r.status) == "WAITING"}
    answered = {r.node_exec_id: r for r in reviews if r.node_exec_id not in waiting}
    inputs = ViewInputs(
        links=links or {},
        chats={
            t.session_id: chats.get(t.session_id, chat_row(t.session_id)) for t in every
        },
        reviews=waiting,
        experts={"max": MAX, "remy": REMY} if experts is None else experts,
        asking_texts=None if asking_unread else asking_texts or {},
        deliveries=deliveries or {},
        cadences=cadences or {},
    )
    inputs.answered = answers_by_task(tasks, inputs, answered, NOW)
    return compose_home_feed(
        open_tasks=list(tasks),
        finished_tasks=list(finished),
        finished_this_week=len(finished),
        inputs=inputs,
        roster=[MAX, REMY],
        ideas=list(ideas),
        now=NOW,
    )


def idea(n: int) -> HomeIdea:
    return HomeIdea(
        suggested_task_id=f"idea-{n}",
        title=f"Idea {n}",
        prompt=f"Do idea {n}",
        ask=f"Want me to do idea {n}?",
        expert=None,
    )
