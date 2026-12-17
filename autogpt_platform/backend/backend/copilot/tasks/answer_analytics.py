"""``expert_task_answered`` for approval cards, sent by the review service
once the answers are stored, with where they were given (Home, the chat, the
email; "other" for a caller that names none, such as the v2 API or a chat
bot).

One event per task per request: the cards of one task answered together are
one answer (``decision`` approved, declined or mixed, with the counts). The
review service passes only the cards the request itself answered: a card
another surface had already answered the same way (a stale tab, a retry of a
stored answer, two answers racing) was counted where it was answered, and an
answer that disagrees with a stored one raises before this runs. So a plain
retry of an answer already stored sends nothing, and a card no task holds
sends nothing. A card that names no call (an MCP tool's) counts for the task
Home and the email show it on, the one that linked it since it was parked
(``expert_task_approvals.find_tasks_by_approvals``). A request with no gate
card (a graph's own review) reads nothing at all; nothing is read with no
PostHog key, and no task is read for an account in no tasks group
(``analytics_group``). Never raises; the tasks read is cut off after a
second.
"""

import asyncio
import hashlib
import logging
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from backend.copilot.tasks.approvals import card_of
from backend.copilot.tasks.gating import TasksGroup
from backend.data.db_accessors import expert_tasks_db
from backend.data.expert_task_approval_models import AnsweredCard, ExpertTaskApproval
from backend.data.expert_task_models import AnswerSurface, ExpertTask
from backend.util.task_analytics import (
    SURFACES,
    TaskAnswerSurface,
    analytics_group,
    one_of,
    track_expert_task_approvals_answered,
)

logger = logging.getLogger(__name__)

_TASKS_READ_TIMEOUT_S = 1.0


async def track_review_answers(
    user_id: str,
    *,
    surface: AnswerSurface | None,
    payloads: Mapping[str, Any],
    approved: Mapping[str, bool],
    parked_at: Mapping[str, datetime] | None = None,
) -> None:
    """*payloads* are the answered cards' payloads by review id, *approved*
    each card's answer, *parked_at* when each was parked, which tells a card
    that names no call from an earlier park of its review id."""
    try:
        calls = {
            review_id: card.tool_call_id
            for review_id, payload in payloads.items()
            if review_id in approved and (card := card_of(review_id, payload))
        }
        if not calls:
            return
        group = await analytics_group(user_id)
        if group is None:
            return
        parked = parked_at or {}
        cards = [
            AnsweredCard(review_id=r, tool_call_id=c, parked_at=parked.get(r))
            for r, c in calls.items()
        ]
        async with asyncio.timeout(_TASKS_READ_TIMEOUT_S):
            held = await expert_tasks_db().find_tasks_by_approvals(user_id, cards)
        by_task: dict[str, tuple[ExpertTask, list[ExpertTaskApproval]]] = {}
        for card in held:
            by_task.setdefault(card.task.id, (card.task, []))[1].append(card)
        where: TaskAnswerSurface = one_of(surface, SURFACES)
        for task, answered in by_task.values():
            _send(task, group, where, answered, approved)
    except Exception:
        logger.warning("The answers' task events were not sent", exc_info=True)


def _send(
    task: ExpertTask,
    group: TasksGroup,
    surface: TaskAnswerSurface,
    answered: list[ExpertTaskApproval],
    approved: Mapping[str, bool],
) -> None:
    """Keyed by each card's link, one per park: a card parked again under its
    review id and answered alike is another answer, and a retry keeps its key."""
    answers = sorted(
        f"{a.review_id}:{a.tool_call_id}:{a.link_id}:{approved[a.review_id]}"
        for a in answered
    )
    digest = hashlib.sha256("|".join(answers).encode()).hexdigest()[:16]
    yes = sum(approved[a.review_id] for a in answered)
    track_expert_task_approvals_answered(
        task=task,
        group=group,
        surface=surface,
        approved=yes,
        declined=len(answered) - yes,
        answered_at=datetime.now(UTC),
        dedup_key=f"{task.id}:answered:{digest}",
    )
