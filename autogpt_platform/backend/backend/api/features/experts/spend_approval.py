"""Spend-approval gate for expert work (SECRT-2599).

The weekly budget (``scheduling.enforce_expert_run_budget``) is the hard stop
that pauses an expert's schedules. This is the softer line below it: once her
credit spend in the window reaches the approval threshold, new work is parked
as a ``PendingHumanReview`` row — the row Home's "Needs You" list, the run
page and the chat card already render and decide — and proceeds once the
user approves. One approval unlocks the rest of the window.

An expert a team owns is approved for all its members at once, by someone who
manages the team's experts (`team_expert_spending.approve_more`). Until then its
members' work is refused, not parked: the row would ask the one who started it,
who may not be the one to decide.
"""

import logging
import uuid
from datetime import datetime
from typing import Literal

import prisma.models
from prisma.enums import OwnerType, ReviewStatus
from pydantic import BaseModel

from backend.copilot import db as chat_db
from backend.copilot.constants import (
    COPILOT_NODE_EXEC_ID_SEPARATOR,
    COPILOT_NODE_PREFIX,
    SPEND_REVIEW_MARKER,
)
from backend.data import expert_spend, human_review
from backend.data.execution import ExecutionStatus, update_graph_execution_stats
from backend.data.expert_access import owner_access_where, team_expert_at_work_where
from backend.data.expert_spend import (
    SpendWindow,
    get_spend,
    read_spends,
    spend_approved,
    window_start,
)
from backend.util.settings import Settings

logger = logging.getLogger(__name__)
settings = Settings()


_POST_NAMESPACE = uuid.UUID("2b7d1c4e-5a6f-4e8b-9c0d-1e2f3a4b5c6d")


class SpendApprovalParkFailed(Exception):
    """The execution could not be held, so it must not be allowed to run."""


class SpendApprovalNeeded(BaseModel):
    expert_id: str
    expert_name: str
    spent: int
    threshold: int
    window: SpendWindow
    # The expert's own scope, where its thread message is posted.
    organization_id: str | None = None
    team_id: str | None = None

    @property
    def refusal(self) -> str:
        """What to say of work refused for a team's expert."""
        return (
            f"{self.expert_name} has used {self.spent} credits {self.period}, and "
            f"needs approval to go past {self.threshold}, so nothing was run. "
            "Someone who manages the team's experts can approve more."
        )

    @property
    def period(self) -> str:
        return "this week" if self.window == "week" else "today"

    @property
    def headline(self) -> str:
        return (
            f"{self.expert_name} has used {self.spent} of {self.threshold} credits "
            f"{self.period} and needs your approval to keep spending"
        )


def approval_threshold() -> int | None:
    """Credits per window before work waits for approval; None = disabled."""
    value = settings.config.expert_spend_approval_threshold_default
    return value if value > 0 else None


def approval_window() -> Literal["week", "day"]:
    return settings.config.expert_spend_approval_window


def is_spend_review(node_exec_id: str) -> bool:
    return SPEND_REVIEW_MARKER in node_exec_id


def spend_review_id(expert_id: str, graph_exec_id: str) -> str:
    return f"{SPEND_REVIEW_MARKER}{expert_id}:{graph_exec_id}"


async def spend_approval_required(
    user_id: str, expert_id: str
) -> SpendApprovalNeeded | None:
    """What the user must approve before this expert spends more, or None
    when she may proceed: check disabled, spend below the threshold, or an
    approval already given in the current window.

    Like the weekly gate, the spend read is a snapshot: concurrent starts can
    each pass before any of them meters, bounded by their own cost."""
    if not settings.config.enable_credit:
        return None
    window = approval_window()
    expert = await prisma.models.Expert.prisma().find_first(
        where={
            "id": expert_id,
            "OR": [owner_access_where(user_id), team_expert_at_work_where(user_id)],
        }
    )
    teams = expert is not None and expert.ownerType == OwnerType.TEAM
    past = await _past(expert_id, threshold_of(expert))
    if past is None:
        return None
    spent, threshold = past
    if (
        await spend_approved(expert_id, window)
        if teams
        else await _approved_in_window(user_id, expert_id, window)
    ):
        return None
    return SpendApprovalNeeded(
        expert_id=expert_id,
        expert_name=expert.name if expert else "Your expert",
        spent=spent,
        threshold=threshold,
        window=window,
        organization_id=expert.organizationId if expert else None,
        team_id=expert.teamId if expert else None,
    )


async def approval_needed_by_team(
    expert: prisma.models.Expert,
    *,
    spent: int | None = None,
    now: datetime | None = None,
) -> tuple[int, int] | None:
    """What an expert a team owns has spent and its threshold, while its paid work is
    refused until someone who manages the team's experts approves more. *spent* is what
    the caller read of the window *now* falls in."""
    now = now or expert_spend.spend_now()
    past = await _past(expert.id, threshold_of(expert), spent=spent, now=now)
    if past is None or await spend_approved(expert.id, approval_window(), now):
        return None
    return past


async def approvals_needed_by_teams(
    experts: list[prisma.models.Expert], now: datetime
) -> dict[str, tuple[int, int]]:
    """:func:`approval_needed_by_team` of all of them, read at once; only of those that
    wait for it."""
    if not settings.config.enable_credit:
        return {}
    thresholds = {
        expert.id: threshold
        for expert in experts
        if (threshold := threshold_of(expert)) is not None
    }
    spends = await read_spends(list(thresholds), approval_window(), now)
    return {
        expert_id: (spend.spent, thresholds[expert_id])
        for expert_id, spend in spends.items()
        if spend.spent is not None
        and spend.spent >= thresholds[expert_id]
        and not spend.approved
    }


def threshold_of(expert: prisma.models.Expert | None) -> int | None:
    """The threshold that holds for it: what the managers of a team's expert set, else
    the platform's. None when it never waits."""
    if (
        expert is None
        or expert.ownerType != OwnerType.TEAM
        or expert.spendApprovalThreshold is None
    ):
        return approval_threshold()
    return expert.spendApprovalThreshold or None


async def _past(
    expert_id: str,
    threshold: int | None,
    *,
    spent: int | None = None,
    now: datetime | None = None,
) -> tuple[int, int] | None:
    """Its spend in the window *now* falls in, *spent* if that was read, and *threshold*, once it
    reached that."""
    if threshold is None or not settings.config.enable_credit:
        return None
    if spent is None:
        spent = await get_spend(expert_id, approval_window(), now)
    return (spent, threshold) if spent >= threshold else None


async def _approved_in_window(
    user_id: str, expert_id: str, window: SpendWindow
) -> bool:
    row = await prisma.models.PendingHumanReview.prisma().find_first(
        where={
            "userId": user_id,
            "nodeExecId": {"contains": f"{SPEND_REVIEW_MARKER}{expert_id}:"},
            "status": ReviewStatus.APPROVED,
            "reviewedAt": {"gte": window_start(window)},
        }
    )
    return row is not None


async def park_execution_for_spend_approval(
    user_id: str,
    graph_exec_id: str,
    graph_id: str,
    graph_version: int,
    needed: SpendApprovalNeeded,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> None:
    """Hold a just-created, unpublished execution: one review row keyed on
    it, status REVIEW so the run page shows the approval, and one message in
    the expert's thread per window."""
    review_id = spend_review_id(needed.expert_id, graph_exec_id)
    await human_review.get_or_create_human_review(
        user_id=user_id,
        node_exec_id=review_id,
        graph_exec_id=graph_exec_id,
        graph_id=graph_id,
        graph_version=graph_version,
        input_data=_review_payload(needed),
        message=needed.headline,
        editable=False,
        organization_id=organization_id,
        team_id=team_id,
    )
    if (
        await update_graph_execution_stats(
            graph_exec_id=graph_exec_id, status=ExecutionStatus.REVIEW
        )
        is None
    ):
        # The resume gate reads the durable status, so a waiting review over an
        # execution left in another status is worse than no gate: the run
        # requeues unapproved while the card still asks. Undo and fail instead.
        await human_review.delete_review_by_node_exec_id(review_id, user_id)
        raise SpendApprovalParkFailed(
            f"Execution #{graph_exec_id} could not be set to REVIEW"
        )
    await _post_thread_message(user_id, needed)


async def parked_spend_decision(
    user_id: str, expert_id: str, graph_exec_id: str
) -> ReviewStatus | None:
    """The user's decision on a parked execution; None when it was never parked."""
    review_id = spend_review_id(expert_id, graph_exec_id)
    reviews = await human_review.get_reviews_by_node_exec_ids([review_id], user_id)
    review = reviews.get(review_id)
    return review.status if review else None


async def open_chat_spend_review(
    user_id: str,
    session_id: str,
    needed: SpendApprovalNeeded,
    block_name: str,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> str:
    """Park a paid ``run_capability`` block run on the session's review rails and return the
    review id. An open row for the same expert is reused so a model retry
    does not stack cards."""
    node_id = f"{COPILOT_NODE_PREFIX}{SPEND_REVIEW_MARKER}{needed.expert_id}"
    for review in await human_review.get_pending_reviews_for_chat_session(
        session_id, user_id
    ):
        if review.node_id == node_id:
            return review.node_exec_id
    review_id = f"{node_id}{COPILOT_NODE_EXEC_ID_SEPARATOR}{uuid.uuid4().hex[:8]}"
    await human_review.get_or_create_human_review(
        user_id=user_id,
        node_exec_id=review_id,
        chat_session_id=session_id,
        input_data=_review_payload(needed, block=block_name),
        message=needed.headline,
        editable=False,
        organization_id=organization_id,
        team_id=team_id,
    )
    return review_id


def _review_payload(needed: SpendApprovalNeeded, block: str | None = None) -> dict:
    payload: dict = {
        "expert": needed.expert_name,
        "spent_credits": needed.spent,
        "threshold_credits": needed.threshold,
        "window": needed.window,
    }
    if block:
        payload["block"] = block
    return payload


async def _post_thread_message(user_id: str, needed: SpendApprovalNeeded) -> None:
    """Once per expert per window, deduplicated by message id. Never raises —
    a failed post must not affect the park."""
    if needed.organization_id is None:
        # The thread lives in the expert's scope; without one there is
        # nowhere to post, and the park itself already holds the run.
        return
    bucket = window_start(needed.window).date().isoformat()
    message_id = str(
        uuid.uuid5(_POST_NAMESPACE, f"spend-approval:{needed.expert_id}:{bucket}")
    )
    content = (
        f"I've used {needed.spent} of my {needed.threshold} credits "
        f"{needed.period}, so I'm holding new work until you approve more "
        "spending — it's waiting under Needs You on your Home page."
    )
    try:
        await chat_db.append_expert_run_message(
            user_id=user_id,
            expert_id=needed.expert_id,
            content=content,
            message_id=message_id,
            organization_id=needed.organization_id,
            team_id=needed.team_id,
        )
    except Exception as e:
        logger.warning(
            f"Failed to post spend-approval message for expert "
            f"#{needed.expert_id}: {type(e).__name__}: {e}"
        )
