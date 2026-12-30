"""
Data layer for Human In The Loop (HITL) review operations.
Handles all database operations for pending human reviews.
"""

import asyncio
import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

from prisma import Prisma
from prisma.bases import BasePendingHumanReview
from prisma.enums import ReviewStatus
from prisma.errors import UniqueViolationError
from prisma.models import (
    AgentGraphExecution,
    AgentNodeExecution,
    ChatSession,
    LibraryAgent,
    PendingHumanReview,
)
from prisma.types import (
    PendingHumanReviewCreateInput,
    PendingHumanReviewUpdateManyMutationInput,
    PendingHumanReviewWhereInput,
)
from pydantic import BaseModel, ValidationError

from backend.api.features.graph_executions.review.model import (
    PendingHumanReviewModel,
    SafeJsonData,
)
from backend.copilot.constants import (
    COPILOT_SESSION_PREFIX,
    COPILOT_STEP_CARD_PREFIX,
    SPEND_REVIEW_MARKER,
    is_copilot_synthetic_id,
    legacy_chat_session_id,
    parse_node_id_from_exec_id,
    step_card_id,
)
from backend.data.db import query_raw_with_schema, transaction
from backend.data.execution import get_graph_execution_meta
from backend.data.personal_scope import personal_org_ids
from backend.data.tenancy import tenancy_for_new_row
from backend.notifications.review_alerts import sync_awaiting_review
from backend.util.json import SafeJson
from backend.util.models import Pagination

logger = logging.getLogger(__name__)


class ReviewResult(BaseModel):
    """Result of a review operation."""

    data: Optional[SafeJsonData] = None
    status: ReviewStatus
    message: str = ""
    processed: bool
    node_exec_id: str


async def _sync_awaiting_review_safely(
    user_id: str,
    graph_id: str | None,
    chat_session_id: str | None = None,
    graph_exec_id: str | None = None,
) -> None:
    """Keep the awaiting-review alert from deciding whether a review succeeds.

    The alert is a notification side effect. Raising here would report failure
    for a review that was actually recorded — the node is already paused, or
    the rows are already marked REJECTED by the time this runs — and would roll
    the caller back over a notification problem.
    """
    try:
        await sync_awaiting_review(
            user_id,
            graph_id,
            chat_session_id=chat_session_id,
            graph_exec_id=graph_exec_id,
        )
    except Exception:
        logger.warning(
            "Could not sync the awaiting-review alert for %s",
            chat_session_id or graph_id,
            exc_info=True,
        )


class ProcessedReviews(dict[str, PendingHumanReviewModel]):
    def __init__(
        self,
        reviews: dict[str, PendingHumanReviewModel],
        *,
        should_resume: bool,
    ) -> None:
        super().__init__(reviews)
        self.should_resume = should_resume


def get_auto_approve_key(scope_id: str, node_id: str) -> str:
    """The nodeExecId of an auto-approval record; ``scope_id`` is the graph
    execution or the chat session the approval holds for."""
    return f"auto_approve_{scope_id}_{node_id}"


async def check_approval(
    node_exec_id: str,
    node_id: str,
    user_id: str,
    input_data: SafeJsonData | None = None,
    graph_exec_id: str | None = None,
    chat_session_id: str | None = None,
) -> Optional[ReviewResult]:
    """
    Check if there's an existing approval for this node execution.

    Checks both:
    1. Normal approval by node_exec_id (previous run of the same node execution)
    2. Auto-approval by special key pattern "auto_approve_{graph_exec_id}_{node_id}"

    Args:
        node_exec_id: ID of the node execution
        node_id: ID of the node definition (not execution)
        user_id: ID of the user (for data isolation)
        input_data: Current input data (used for auto-approvals to avoid stale data)
        graph_exec_id / chat_session_id: the graph execution or chat asking; one of them

    Returns:
        ReviewResult if approval found (either normal or auto), None otherwise
    """
    graph_exec_id, chat_session_id = _review_scope(graph_exec_id, chat_session_id)
    scope_id = graph_exec_id or chat_session_id
    assert scope_id
    auto_approve_keys = [get_auto_approve_key(scope_id, node_id)]
    if chat_session_id:
        # Records made before chat reviews had a session of their own.
        auto_approve_keys.append(
            get_auto_approve_key(f"{COPILOT_SESSION_PREFIX}{chat_session_id}", node_id)
        )

    # Check for either normal approval or auto-approval in a single query
    existing_review = await PendingHumanReview.prisma().find_first(
        where={
            "OR": [
                {"nodeExecId": node_exec_id},
                *({"nodeExecId": key} for key in auto_approve_keys),
            ],
            "status": ReviewStatus.APPROVED,
            "userId": user_id,
        },
    )

    if existing_review:
        is_auto_approval = existing_review.nodeExecId in auto_approve_keys
        logger.info(
            f"Found {'auto-' if is_auto_approval else ''}approval for node {node_id} "
            f"(exec: {node_exec_id}) in {scope_id}"
        )
        # For auto-approvals, use current input_data to avoid replaying stale payload
        # For normal approvals, use the stored payload (which may have been edited)
        return ReviewResult(
            data=(
                input_data
                if is_auto_approval and input_data is not None
                else existing_review.payload
            ),
            status=ReviewStatus.APPROVED,
            message=(
                "Auto-approved (user approved all future actions for this node)"
                if is_auto_approval
                else existing_review.reviewMessage or ""
            ),
            processed=True,
            node_exec_id=existing_review.nodeExecId,
        )

    return None


async def create_auto_approval_record(
    user_id: str,
    node_id: str,
    payload: SafeJsonData,
    graph_exec_id: str | None = None,
    graph_id: str | None = None,
    graph_version: int | None = None,
    chat_session_id: str | None = None,
) -> None:
    """
    Create an auto-approval record for a node in this execution.

    This is stored as a PendingHumanReview with a special nodeExecId pattern
    and status=APPROVED, so future executions of the same node can skip review.

    Raises:
        ValueError: If the graph execution doesn't belong to the user
    """
    graph_exec_id, chat_session_id = _review_scope(graph_exec_id, chat_session_id)
    # A chat review's session is the caller's by construction (the review row
    # was looked up by userId); a graph execution is checked here.
    run = (
        await get_graph_execution_meta(user_id=user_id, execution_id=graph_exec_id)
        if graph_exec_id is not None
        else None
    )
    if graph_exec_id is not None and not run:
        raise ValueError(
            f"Graph execution {graph_exec_id} not found or doesn't belong to user {user_id}"
        )

    scope_id = graph_exec_id or chat_session_id
    assert scope_id
    auto_approve_key = get_auto_approve_key(scope_id, node_id)

    await _find_or_create_review(
        user_id,
        {
            "nodeExecId": auto_approve_key,
            **_scope_columns(graph_exec_id, graph_id, graph_version, chat_session_id),
            "payload": SafeJson(payload),
            "instructions": "Auto-approval record",
            "editable": False,
            "status": ReviewStatus.APPROVED,
            "processed": True,
            "reviewedAt": datetime.now(timezone.utc),
        },
        run.organization_id if run else None,
        run.team_id if run else None,
    )


async def get_or_create_human_review(
    user_id: str,
    node_exec_id: str,
    input_data: SafeJsonData,
    message: str,
    editable: bool,
    graph_exec_id: str | None = None,
    graph_id: str | None = None,
    graph_version: int | None = None,
    chat_session_id: str | None = None,
    organization_id: str | None = None,
    team_id: str | None = None,
    alert: bool = True,
) -> Optional[ReviewResult]:
    """
    Get existing review or create a new pending review entry.

    An existing review is returned as it is; a new one is written only when
    there is none, also when an identical call opens it at the same moment.

    Args:
        user_id: ID of the user who owns this review
        node_exec_id: ID of the node execution
        input_data: The data to be reviewed
        message: Instructions for the reviewer
        editable: Whether the data can be edited
        graph_exec_id, graph_id, graph_version: the graph execution asking, or
        chat_session_id: the chat asking — exactly one of the two
        alert: False when the chat's approval card asks in its place

    Returns:
        ReviewResult if the review is complete, None if waiting for human input
    """
    graph_exec_id, chat_session_id = _review_scope(graph_exec_id, chat_session_id)
    if chat_session_id:
        graph_id = graph_version = None
    try:
        logger.debug(f"Getting or creating review for node {node_exec_id}")

        review, found = await _find_or_create_review(
            user_id,
            {
                "nodeExecId": node_exec_id,
                **_scope_columns(
                    graph_exec_id, graph_id, graph_version, chat_session_id
                ),
                "payload": SafeJson(input_data),
                "instructions": message,
                "editable": editable,
                "status": ReviewStatus.WAITING,
            },
            organization_id,
            team_id,
        )

        logger.info(
            f"Review {'retrieved' if found else 'created'} for node {node_exec_id} with status {review.status}"
        )
    except Exception as e:
        logger.error(
            f"Database error in get_or_create_human_review for node {node_exec_id}: {str(e)}"
        )
        raise

    # Early return if already processed
    if review.processed:
        return None

    # If pending, return None to continue waiting, otherwise return the review result
    if review.status == ReviewStatus.WAITING:
        # Nothing sends until a human acts, which is exactly the shape of an
        # Alert. The engine debounces and coalesces from here.
        if alert:
            await _sync_awaiting_review_safely(
                user_id,
                graph_id,
                chat_session_id,
                graph_exec_id if chat_session_id is None else None,
            )
        return None
    else:
        return ReviewResult(
            data=review.payload,
            status=review.status,
            message=review.reviewMessage or "",
            processed=review.processed,
            node_exec_id=review.nodeExecId,
        )


async def _find_or_create_review(
    user_id: str,
    create: PendingHumanReviewCreateInput,
    organization_id: str | None,
    team_id: str | None,
) -> tuple[PendingHumanReview, bool]:
    """The review of ``create["nodeExecId"]`` as it stands, or a new one of
    *user_id*'s written from *create*, and whether the read found it.

    The org and team are resolved only for a new row, so finding one, as a
    resumed run does, takes a single read. A row another call writes between
    the read and the write stands as it is: the upsert reads, then creates, so
    an identical call opening the same review at the same moment (two of one
    parallel tool batch share a review id) can create it in between. This
    one's create then fails on the id, and it reads back the row the other
    made, as the upsert would a moment later.
    """
    node_exec_id = create["nodeExecId"]
    review = await PendingHumanReview.prisma().find_unique(
        where={"nodeExecId": node_exec_id}
    )
    if review is not None:
        return review, True
    organization_id, team_id = await tenancy_for_new_row(
        user_id, organization_id, team_id
    )
    try:
        review = await PendingHumanReview.prisma().upsert(
            where={"nodeExecId": node_exec_id},
            data={
                "create": {
                    **create,
                    "userId": user_id,
                    "organizationId": organization_id,
                    **({"teamId": team_id} if team_id else {}),
                },
                "update": {},
            },
        )
    except UniqueViolationError:
        raced = await PendingHumanReview.prisma().find_unique(
            where={"nodeExecId": node_exec_id}
        )
        if raced is None:
            raise
        return raced, True
    return review, False


def _review_scope(
    graph_exec_id: str | None, chat_session_id: str | None
) -> tuple[str | None, str | None]:
    """``(graph_exec_id, chat_session_id)`` with exactly one set.

    Callers that still pass a chat as ``copilot-session-<id>`` in
    ``graph_exec_id`` are converted here, so their rows land in the chat shape.
    """
    legacy_session_id = legacy_chat_session_id(graph_exec_id)
    if legacy_session_id:
        return None, chat_session_id or legacy_session_id
    if (graph_exec_id is None) == (chat_session_id is None):
        raise ValueError("A review needs a graph execution or a chat session")
    return graph_exec_id, chat_session_id


def _alert_scope(
    review: PendingHumanReview,
) -> tuple[str, str | None, str | None, str | None]:
    """``(user, graph id, session id)`` of the alert a review counts toward;
    a chat's legacy and new rows share one."""
    chat_session_id = review.chatSessionId or legacy_chat_session_id(review.graphExecId)
    if chat_session_id:
        return review.userId, None, chat_session_id, None
    return review.userId, review.graphId, None, review.graphExecId


def _decision_scope(review: PendingHumanReview) -> str | None:
    """The run a review pauses, or its chat as ``copilot-session-<id>``. One
    call answers, and locks, one of them; a chat's legacy and new rows are
    the same chat."""
    chat_session_id = review.chatSessionId or legacy_chat_session_id(review.graphExecId)
    if chat_session_id:
        return f"{COPILOT_SESSION_PREFIX}{chat_session_id}"
    return review.graphExecId


def _decision_scope_where(scope: str | None) -> PendingHumanReviewWhereInput:
    """The rows of a :func:`_decision_scope`, a chat's in either shape."""
    chat_session_id = legacy_chat_session_id(scope)
    if chat_session_id is None:
        return {"graphExecId": scope}
    return {"OR": [{"graphExecId": scope}, {"chatSessionId": chat_session_id}]}


def _scope_columns(
    graph_exec_id: str | None,
    graph_id: str | None,
    graph_version: int | None,
    chat_session_id: str | None,
) -> dict:
    if chat_session_id:
        # The legacy graph values let pods on the previous deploy, which read
        # these columns as non-null, still load the row; drop with the cleanup.
        legacy_id = f"{COPILOT_SESSION_PREFIX}{chat_session_id}"
        return {
            "chatSessionId": chat_session_id,
            "graphExecId": legacy_id,
            "graphId": legacy_id,
            "graphVersion": 1,
        }
    return {
        "graphExecId": graph_exec_id,
        "graphId": graph_id,
        "graphVersion": graph_version,
    }


async def get_reviews_by_node_exec_ids(
    node_exec_ids: list[str], user_id: str
) -> dict[str, PendingHumanReviewModel]:
    """
    Get multiple reviews by their node execution IDs regardless of status.

    Unlike get_pending_reviews_by_node_exec_ids, this returns reviews in any status
    (WAITING, APPROVED, REJECTED). Used for validation in idempotent operations.

    Args:
        node_exec_ids: List of node execution IDs to look up
        user_id: User ID for authorization (only returns reviews belonging to this user)

    Returns:
        Dictionary mapping node_exec_id -> PendingHumanReviewModel for found reviews
    """
    if not node_exec_ids:
        return {}

    reviews = await PendingHumanReview.prisma().find_many(
        where={
            "nodeExecId": {"in": node_exec_ids},
            "userId": user_id,
        }
    )

    if not reviews:
        return {}

    # Split into ids that name their node and real IDs for different resolution paths
    named_ids = {r.nodeExecId for r in reviews if _names_its_node(r.nodeExecId)}
    real_ids = [r.nodeExecId for r in reviews if r.nodeExecId not in named_ids]

    # Batch fetch real node executions to avoid N+1 queries
    node_exec_id_to_node_id: dict[str, str] = {}
    if real_ids:
        node_execs = await AgentNodeExecution.prisma().find_many(
            where={"id": {"in": real_ids}},
        )
        node_exec_id_to_node_id = {ne.id: ne.agentNodeId for ne in node_execs}

    result = {}
    for review in reviews:
        if review.nodeExecId in named_ids:
            node_id = parse_node_id_from_exec_id(review.nodeExecId)
        else:
            node_id = node_exec_id_to_node_id.get(review.nodeExecId, review.nodeExecId)
        result[review.nodeExecId] = PendingHumanReviewModel.from_db(
            review, node_id=node_id
        )

    return result


async def has_pending_reviews_for_graph_exec(graph_exec_id: str) -> bool:
    """
    Check if a graph execution has any pending reviews.

    Args:
        graph_exec_id: The graph execution ID to check

    Returns:
        True if there are reviews waiting for human input, False otherwise
    """
    # Check if there are any reviews waiting for human input
    count = await PendingHumanReview.prisma().count(
        where={"graphExecId": graph_exec_id, "status": ReviewStatus.WAITING}
    )
    return count > 0


class AnsweredRun(BaseModel):
    """A paused run whose reviews are all answered."""

    id: str
    user_id: str
    graph_id: str
    graph_version: int
    organization_id: str
    team_id: str | None
    has_step_left: bool


async def get_answered_runs_not_resumed(
    *,
    answered_for: timedelta,
    answered_within: timedelta,
    limit: int,
    run_id: str | None = None,
) -> list[AnsweredRun]:
    """The runs that still wait though nobody is asked any more: every review is
    answered, the last one at least *answered_for* and at most *answered_within* ago,
    and an answer there hasn't been used. Not one somebody was stopping: that uses
    them all up (`cancel_pending_reviews_for_execution`).

    In random order: with more than *limit*, those refused each time would otherwise
    keep the others from their turn. With *run_id*, that run alone, if it still is one.

    ⚠️ **No `user_id` check**: for the regular check of all runs only."""
    rows = await query_raw_with_schema(
        """
        SELECT run."id",
               run."userId" AS user_id,
               run."agentGraphId" AS graph_id,
               run."agentGraphVersion" AS graph_version,
               run."organizationId" AS organization_id,
               run."teamId" AS team_id,
               EXISTS (
                   SELECT 1 FROM {schema_prefix}"AgentNodeExecution" AS step
                   WHERE step."agentGraphExecutionId" = run."id"
                     AND step."executionStatus" IN ('QUEUED', 'RUNNING', 'REVIEW')
               ) AS has_step_left
        FROM {schema_prefix}"AgentGraphExecution" AS run
        JOIN (
            SELECT "graphExecId", MAX("reviewedAt") AS answered_at
            FROM {schema_prefix}"PendingHumanReview"
            WHERE "graphExecId" IS NOT NULL
            GROUP BY "graphExecId"
            HAVING BOOL_AND("status" <> 'WAITING')
               AND BOOL_OR(NOT "processed")
        ) AS review ON review."graphExecId" = run."id"
        WHERE run."executionStatus" = 'REVIEW'
          AND NOT run."isDeleted"
          AND review.answered_at BETWEEN
              (now() AT TIME ZONE 'UTC') - make_interval(secs => $1)
              AND (now() AT TIME ZONE 'UTC') - make_interval(secs => $2)
          AND ($4::text IS NULL OR run."id" = $4)
        ORDER BY random()
        LIMIT $3
        """,
        answered_within.total_seconds(),
        answered_for.total_seconds(),
        limit,
        run_id,
    )
    return [AnsweredRun.model_validate(row) for row in rows]


async def get_reviews(
    user_id: str,
    graph_exec_id: Optional[str] = None,
    status: Optional[ReviewStatus] = None,
    page: int = 1,
    page_size: Optional[int] = 25,
    organization_id: Optional[str] = None,
    graph_runs_only: bool = False,
    oldest_first: bool = False,
    steps_waiting_in_chat: bool = True,
    team_ids: Optional[list[str]] = None,
    team_id_restriction: Optional[str] = None,
    personal_only: bool = False,
) -> tuple[list[PendingHumanReviewModel], Pagination]:
    """
    Get reviews for a user with pagination, optionally filtered by execution and status.

    Args:
        user_id: User ID to get reviews for
        graph_exec_id: Optional graph execution ID to scope to
        status: Optional review status filter
        page: Page number (1-indexed)
        page_size: Number of reviews per page, or None for every match
        organization_id: Optional org to scope to, an exact match (see
            :func:`_tenancy_where`, with ``team_ids``, ``team_id_restriction``
            and ``personal_only``)
        graph_runs_only: Leave out the reviews an AutoPilot chat is waiting on
        oldest_first: Order by creation ascending instead of newest first
        steps_waiting_in_chat: False leaves out a workflow step whose card waits
            in a chat, where the card already stands for it

    Returns:
        List of reviews and pagination info
    """
    where: PendingHumanReviewWhereInput = {
        "userId": user_id,
        **_tenancy_where(
            organization_id,
            team_ids,
            team_id_restriction,
            await personal_org_ids(user_id) if personal_only else None,
        ),
    }
    if graph_exec_id:
        where["graphExecId"] = graph_exec_id
    if status:
        where["status"] = status
    if graph_runs_only:
        # Chat rows still carry `copilot-session-<id>` in graphExecId.
        where["chatSessionId"] = None
        where["NOT"] = [{"graphExecId": {"startswith": COPILOT_SESSION_PREFIX}}]
    # Left out before paging, so a page is never short of its size.
    if not steps_waiting_in_chat and (in_chat := await _steps_waiting_in_chat(user_id)):
        where["nodeExecId"] = {"not_in": in_chat}

    total_count, _reviews = await asyncio.gather(
        PendingHumanReview.prisma().count(where=where),
        PendingHumanReview.prisma().find_many(
            where=where,
            order={"createdAt": "asc" if oldest_first else "desc"},
            skip=(page - 1) * page_size if page_size else None,
            take=page_size,
        ),
    )

    # node_id is filled in by the batched enrichment step.
    reviews = await _enrich_pending_reviews(
        user_id,
        [PendingHumanReviewModel.from_db(r, node_id="") for r in _reviews],
        personal_only=personal_only,
    )

    if page_size is None:
        page, page_size = 1, max(1, total_count)
    total_pages = max(1, (total_count + page_size - 1) // page_size)

    return reviews, Pagination(
        total_items=total_count,
        total_pages=total_pages,
        current_page=page,
        page_size=page_size,
    )


async def get_pending_reviews_for_user(
    user_id: str,
    page: int = 1,
    page_size: int = 25,
    organization_id: str | None = None,
    team_ids: list[str] | None = None,
    team_id_restriction: str | None = None,
    personal_only: bool = False,
) -> list[PendingHumanReviewModel]:
    """Get all pending reviews for a user with pagination.

    In an org (``organization_id`` from a membership-verified context), only
    that org's reviews: ``team_id_restriction``'s, or else the org-home ones
    and ``team_ids``'. ``personal_only`` lists the user's personal org's only.
    """
    reviews, _ = await get_reviews(
        user_id=user_id,
        status=ReviewStatus.WAITING,
        page=page,
        page_size=page_size,
        organization_id=organization_id,
        team_ids=team_ids or [],
        team_id_restriction=team_id_restriction,
        personal_only=personal_only,
        steps_waiting_in_chat=False,
    )
    return reviews


async def get_pending_reviews_for_execution(
    graph_exec_id: str,
    user_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
    enforce_scope: bool = False,
) -> list[PendingHumanReviewModel]:
    """Every pending review of one graph execution, oldest first.

    With ``enforce_scope``, only the reviews stored in exactly this org and team.
    """
    if chat_session_id := legacy_chat_session_id(graph_exec_id):
        return await get_pending_reviews_for_chat_session(
            chat_session_id,
            user_id,
            organization_id=organization_id,
            team_id=team_id,
            enforce_scope=enforce_scope,
        )
    where: PendingHumanReviewWhereInput = {
        "userId": user_id,
        "graphExecId": graph_exec_id,
        "status": ReviewStatus.WAITING,
    }
    if enforce_scope:
        where["organizationId"] = organization_id
        where["teamId"] = team_id
    reviews = await PendingHumanReview.prisma().find_many(
        where=where,
        order={"createdAt": "asc"},
    )
    return await _enrich_pending_reviews(
        user_id, [PendingHumanReviewModel.from_db(r, node_id="") for r in reviews]
    )


async def get_pending_reviews_for_chat_session(
    chat_session_id: str,
    user_id: str,
    *,
    organization_id: str | None = None,
    team_id: str | None = None,
    enforce_scope: bool = False,
) -> list[PendingHumanReviewModel]:
    """The reviews a chat is waiting on, oldest first.

    With ``enforce_scope``, only the reviews stored in exactly this org and team.
    """
    reviews = await PendingHumanReview.prisma().find_many(
        where={
            "userId": user_id,
            **(
                {"organizationId": organization_id, "teamId": team_id}
                if enforce_scope
                else {}
            ),
            "OR": [
                {"chatSessionId": chat_session_id},
                # Rows an older deploy wrote in the synthetic-graph shape.
                {"graphExecId": f"{COPILOT_SESSION_PREFIX}{chat_session_id}"},
            ],
            "status": ReviewStatus.WAITING,
        },
        order={"createdAt": "asc"},
    )
    return await _enrich_pending_reviews(
        user_id, [PendingHumanReviewModel.from_db(r, node_id="") for r in reviews]
    )


def _tenancy_where(
    organization_id: str | None,
    team_ids: list[str] | None,
    team_id_restriction: str | None,
    personal_orgs: list[str] | None,
) -> PendingHumanReviewWhereInput:
    """The reviews a listing in this org/team context may return.

    ``organization_id`` must come from a membership-verified context. It is an
    exact match: another org's reviews and untagged ones stay out. Within it,
    ``team_id_restriction`` keeps one team's reviews, or else ``team_ids``
    keeps the org-home ones and those teams'; None leaves teams unfiltered.
    """
    if personal_orgs is not None:
        if organization_id is not None or team_id_restriction is not None:
            raise ValueError("personal_only cannot be combined with org/team filters")
        return {"organizationId": {"in": personal_orgs}}
    if organization_id is None:
        return {}
    if team_id_restriction is not None:
        return {"organizationId": organization_id, "teamId": team_id_restriction}
    if team_ids is None:
        return {"organizationId": organization_id}
    team_scopes: list[PendingHumanReviewWhereInput] = [{"teamId": None}]
    if team_ids:
        team_scopes.append({"teamId": {"in": team_ids}})
    return {"organizationId": organization_id, "AND": [{"OR": team_scopes}]}


async def _steps_waiting_in_chat(user_id: str) -> list[str]:
    """A workflow step whose card waits in the chat is one decision: Home shows
    the card, not the step's row as well."""
    cards = await PendingHumanReview.prisma().find_many(
        where={
            "userId": user_id,
            "status": ReviewStatus.WAITING,
            "nodeExecId": {"startswith": COPILOT_STEP_CARD_PREFIX},
        }
    )
    return [step for card in cards if (step := _step_of(user_id, card))]


def _step_of(user_id: str, card: PendingHumanReview) -> str | None:
    try:
        step = _StepCard.model_validate(card.payload).workflow.node_exec_id
    except ValidationError:
        return None
    # The id is derived from the step, so a payload naming another step is ignored.
    return step if step_card_id(user_id, step) == card.nodeExecId else None


class _Step(BaseModel):
    node_exec_id: str


class _StepCard(BaseModel):
    """The part of a step card's payload that names its step."""

    workflow: _Step


async def _enrich_pending_reviews(
    user_id: str,
    reviews: list[PendingHumanReviewModel],
    *,
    personal_only: bool = False,
) -> list[PendingHumanReviewModel]:
    """Batch-resolve node_id and attach expert/agent attribution.

    Resolves, in a fixed number of batched, ``userId``-scoped queries
    rather than one round-trip per row:
      - ``node_id``, from the node executions
      - expert attribution (from the graph execution, or from the chat
        session for CoPilot run_capability reviews)
      - the requesting agent's display name and library agent id

    Mutates and returns the given models in place.
    """
    real_exec_ids = [r.graph_exec_id for r in reviews if r.graph_exec_id]
    session_ids = [r.session_id for r in reviews if r.session_id]
    real_node_exec_ids = [
        r.node_exec_id for r in reviews if not _names_its_node(r.node_exec_id)
    ]

    # These three reads don't depend on each other; the library lookup below
    # does (it needs the graph ids the executions resolve to). Running them
    # concurrently costs this endpoint two round-trips instead of four —
    # it backs the home needs-attention list, refetched on every focus.
    node_execs, executions, sessions = await asyncio.gather(
        _node_executions_for(user_id, real_node_exec_ids, personal_only),
        _graph_executions_for(user_id, real_exec_ids, personal_only),
        _chat_sessions_for(user_id, session_ids, personal_only),
    )
    node_id_by_exec = {ne.id: ne.agentNodeId for ne in node_execs}
    exec_by_id = {e.id: e for e in executions}
    session_by_id = {s.id: s for s in sessions}

    graph_ids = list({e.agentGraphId for e in executions})
    lib_agents = (
        await LibraryAgent.prisma().find_many(
            # Soft-deleted rows are excluded like every other library
            # lookup: linking to one produces a 404 instead of falling
            # through to the /library fallback the deep link has for
            # exactly this case.
            where={
                "userId": user_id,
                "agentGraphId": {"in": graph_ids},
                "isDeleted": False,
                **(
                    {"organizationId": {"in": await personal_org_ids(user_id)}}
                    if personal_only
                    else {}
                ),
            },
            # @@unique([userId, agentGraphId, agentGraphVersion]) allows
            # several rows per graph; ordering makes "newest version wins"
            # deterministic rather than whichever row came back last.
            order=[{"agentGraphVersion": "asc"}],
        )
        if graph_ids
        else []
    )
    lib_by_graph = {a.agentGraphId: a for a in lib_agents}

    for r in reviews:
        if _names_its_node(r.node_exec_id):
            r.node_id = parse_node_id_from_exec_id(r.node_exec_id)
        else:
            r.node_id = node_id_by_exec.get(r.node_exec_id, r.node_exec_id)

        execution = exec_by_id.get(r.graph_exec_id) if r.graph_exec_id else None
        if execution:
            r.expert_id = execution.expertId
            expert_matches_scope = execution.Expert and (
                not personal_only
                or (
                    execution.Expert.organizationId is None
                    and execution.Expert.teamId is None
                )
            )
            if expert_matches_scope:
                r.expert_name = execution.Expert.name
                r.expert_avatar_url = execution.Expert.avatarUrl

            lib_agent = lib_by_graph.get(execution.agentGraphId)
            if lib_agent:
                r.library_agent_id = lib_agent.id
            graph_matches_scope = execution.AgentGraph and (
                not personal_only
                or (
                    execution.AgentGraph.organizationId is None
                    and execution.AgentGraph.teamId is None
                )
            )
            r.agent_name = (lib_agent.name if lib_agent else None) or (
                execution.AgentGraph.name if graph_matches_scope else None
            )
        elif r.session_id:
            session = session_by_id.get(r.session_id)
            if session:
                r.expert_id = session.expertId
                expert_matches_scope = session.Expert and (
                    not personal_only
                    or (
                        session.Expert.organizationId is None
                        and session.Expert.teamId is None
                    )
                )
                if expert_matches_scope:
                    r.expert_name = session.Expert.name
                    r.expert_avatar_url = session.Expert.avatarUrl

    return reviews


async def _node_executions_for(
    user_id: str, node_exec_ids: list[str], personal_only: bool = False
) -> list[AgentNodeExecution]:
    if not node_exec_ids:
        return []
    return await AgentNodeExecution.prisma().find_many(
        where={
            "id": {"in": node_exec_ids},
            # Callers pass ids from user-filtered PendingHumanReview rows,
            # but scope here too so this helper can never leak another
            # user's node executions if a future caller slips.
            "GraphExecution": {
                "is": {
                    "userId": user_id,
                    **(
                        {"organizationId": {"in": await personal_org_ids(user_id)}}
                        if personal_only
                        else {}
                    ),
                }
            },
        }
    )


async def _graph_executions_for(
    user_id: str, graph_exec_ids: list[str], personal_only: bool = False
) -> list[AgentGraphExecution]:
    if not graph_exec_ids:
        return []
    return await AgentGraphExecution.prisma().find_many(
        where={
            "id": {"in": graph_exec_ids},
            "userId": user_id,
            **(
                {"organizationId": {"in": await personal_org_ids(user_id)}}
                if personal_only
                else {}
            ),
        },
        include={"Expert": True, "AgentGraph": True},
    )


async def _chat_sessions_for(
    user_id: str, session_ids: list[str], personal_only: bool = False
) -> list[ChatSession]:
    if not session_ids:
        return []
    return await ChatSession.prisma().find_many(
        where={
            "id": {"in": session_ids},
            "userId": user_id,
            **(
                {"organizationId": {"in": await personal_org_ids(user_id)}}
                if personal_only
                else {}
            ),
        },
        include={"Expert": True},
    )


def _names_its_node(node_exec_id: str) -> bool:
    """A chat review's id carries its node; so does a spend approval's, whose
    node is its expert, so that expert's waiting runs group as one."""
    return is_copilot_synthetic_id(node_exec_id) or SPEND_REVIEW_MARKER in node_exec_id


async def process_all_reviews_for_execution(
    user_id: str,
    review_decisions: dict[str, tuple[ReviewStatus, SafeJsonData | None, str | None]],
    *,
    answered_elsewhere: set[str] | None = None,
) -> ProcessedReviews:
    """Process all pending reviews for an execution with approve/reject decisions.

    Handles race conditions gracefully: if a review was already processed with the
    same decision by a concurrent request, it's treated as success rather than error.

    Args:
        user_id: User ID for ownership validation
        review_decisions: Map of node_exec_id -> (status, reviewed_data, message)
        answered_elsewhere: When given, gets the node_exec_ids another request
            had already answered the same way, before this call or racing it:
            returned, but not written by this call

    Returns:
        Dict of node_exec_id -> updated review model (includes already-processed reviews)
    """
    if not review_decisions:
        return ProcessedReviews({}, should_resume=False)

    node_exec_ids = list(review_decisions.keys())

    candidates = await PendingHumanReview.prisma().find_many(
        where={
            "nodeExecId": {"in": node_exec_ids},
            "userId": user_id,
        },
    )
    candidate_ids = {review.nodeExecId for review in candidates}
    missing_ids = set(node_exec_ids) - candidate_ids
    if missing_ids:
        raise ValueError(
            f"Reviews not found or access denied: {', '.join(sorted(missing_ids))}"
        )
    scopes = {_decision_scope(review) for review in candidates}
    if len(scopes) != 1:
        raise ValueError("All reviews must belong to the same execution")
    scope = next(iter(scopes))
    scope_where = _decision_scope_where(scope)

    async with transaction() as tx:
        # execute_raw, not query_raw: pg_advisory_xact_lock returns void, which
        # Prisma cannot deserialize as a result column.
        await tx.execute_raw(
            "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
            f"human-review:{scope}",
        )
        all_reviews = await PendingHumanReview.prisma(tx).find_many(
            where={
                "nodeExecId": {"in": node_exec_ids},
                "userId": user_id,
                "AND": [scope_where],
            },
        )

        reviews_to_process: list[PendingHumanReview] = []
        already_processed: list[PendingHumanReview] = []
        for review in all_reviews:
            if review.status == ReviewStatus.WAITING:
                reviews_to_process.append(review)
            else:
                already_processed.append(review)

        found_ids = {review.nodeExecId for review in all_reviews}
        missing_ids = set(node_exec_ids) - found_ids
        if missing_ids:
            raise ValueError(
                f"Reviews not found or access denied: {', '.join(sorted(missing_ids))}"
            )

        for review in already_processed:
            requested_status = review_decisions[review.nodeExecId][0]
            if review.status != requested_status:
                raise ValueError(
                    f"Review {review.nodeExecId} was already processed with status "
                    f"{review.status}, cannot change to {requested_status}"
                )
        if answered_elsewhere is not None:
            answered_elsewhere.update(r.nodeExecId for r in already_processed)

        if already_processed:
            already_processed_ids = [r.nodeExecId for r in already_processed]
            logger.info(
                f"Race condition handled: {len(already_processed)} review(s) already "
                f"processed by concurrent request: {already_processed_ids}"
            )

        answers: list[_Answer] = []
        for review in reviews_to_process:
            new_status, reviewed_data, message = review_decisions[review.nodeExecId]
            has_data_changes = (
                reviewed_data is not None and reviewed_data != review.payload
            )

            if has_data_changes and not review.editable:
                raise ValueError(f"Review {review.nodeExecId} is not editable")

            update_data: PendingHumanReviewUpdateManyMutationInput = {
                "status": new_status,
                "reviewMessage": message,
                "wasEdited": has_data_changes,
                "reviewedAt": datetime.now(timezone.utc),
            }

            if has_data_changes:
                update_data["payload"] = SafeJson(reviewed_data)

            answers.append((review.nodeExecId, update_data, new_status))

        updated_reviews = (
            await _answer_all(tx, user_id, answers, lost=answered_elsewhere)
            if answers
            else []
        )

        waiting_count = await PendingHumanReview.prisma(tx).count(
            where={
                "userId": user_id,
                "status": ReviewStatus.WAITING,
                "AND": [scope_where],
            }
        )
        should_resume = bool(reviews_to_process) and waiting_count == 0

    # Re-derive the "waiting on your review" alert from the live queue, so
    # clearing the last item resolves it rather than leaving a stale alert.
    for scope in {_alert_scope(r) for r in reviews_to_process}:
        await _sync_awaiting_review_safely(*scope)

    # Note: Execution resumption is now handled at the API layer after ALL reviews
    # for an execution are processed (both approved and rejected)

    # Combine updated reviews with already-processed ones (for idempotent response)
    all_result_reviews = list(updated_reviews) + already_processed

    # One read for the node ids the reviews' own ids don't carry.
    node_execs = await _node_executions_for(
        user_id,
        [
            review.nodeExecId
            for review in all_result_reviews
            if review is not None and not _names_its_node(review.nodeExecId)
        ],
    )
    node_id_by_exec = {ne.id: ne.agentNodeId for ne in node_execs}

    result: dict[str, PendingHumanReviewModel] = {}
    for review in all_result_reviews:
        if review is None:
            continue

        if _names_its_node(review.nodeExecId):
            # These node_exec_ids encode node_id as "{node_id}:{suffix}"
            node_id = parse_node_id_from_exec_id(review.nodeExecId)
        else:
            node_id = node_id_by_exec.get(review.nodeExecId, review.nodeExecId)
        result[review.nodeExecId] = PendingHumanReviewModel.from_db(
            review, node_id=node_id
        )

    return ProcessedReviews(result, should_resume=should_resume)


# One card's answer: its node_exec_id, the columns to write, the decision.
_Answer = tuple[str, PendingHumanReviewUpdateManyMutationInput, ReviewStatus]


async def _answer_all(
    tx: Prisma,
    user_id: str,
    answers: list[_Answer],
    *,
    lost: set[str] | None = None,
) -> list[PendingHumanReview]:
    """Write a request's answers in its transaction *tx*, all or none, as the
    read before them refuses it whole: a card another answer took first rolls
    the rest back, so a grouped answer never half lands. In one order, so two
    grouped answers sharing cards never deadlock. *lost* gets each card another
    answer wrote the same way first, also one written by a writer that does not
    take the scope's lock."""
    return [
        await _answer_if_waiting(tx, user_id, node_exec_id, data, status, lost=lost)
        for node_exec_id, data, status in sorted(answers, key=lambda a: a[0])
    ]


async def _answer_if_waiting(
    client: Prisma,
    user_id: str,
    node_exec_id: str,
    data: PendingHumanReviewUpdateManyMutationInput,
    status: ReviewStatus,
    *,
    lost: set[str] | None = None,
) -> PendingHumanReview:
    """Write an answer only while the card still waits. When a concurrent
    answer landed between the read and this write, that one stands: the same
    decision reads as this one's (and the card goes in *lost*), and a
    different one is refused, so two answers racing never both land."""
    written = await PendingHumanReview.prisma(client).update_many(
        where={
            "nodeExecId": node_exec_id,
            "userId": user_id,
            "status": ReviewStatus.WAITING,
        },
        data=data,
    )
    row = await PendingHumanReview.prisma(client).find_first(
        where={"nodeExecId": node_exec_id, "userId": user_id}
    )
    if row is None or (written == 0 and row.status != status):
        raise ValueError(
            f"Review {node_exec_id} was already processed with status "
            f"{row.status if row else 'and is gone'}, cannot change to {status}"
        )
    if written == 0 and lost is not None:
        lost.add(node_exec_id)
    return row


async def update_review_processed_status(node_exec_id: str, processed: bool) -> None:
    """Update the processed status of a review."""
    await PendingHumanReview.prisma().update(
        where={"nodeExecId": node_exec_id}, data={"processed": processed}
    )


async def cancel_pending_reviews_for_execution(graph_exec_id: str, user_id: str) -> int:
    """
    Cancel all pending reviews for a graph execution (e.g., when execution is stopped).

    Marks all WAITING reviews as REJECTED with a message indicating the execution was stopped.
    An answer the run hasn't used yet counts as used, so that nothing starts the run
    again (`get_answered_runs_not_resumed`), even if ending it fails after this.

    Args:
        graph_exec_id: The graph execution ID
        user_id: User ID who owns the execution (for security validation)

    Returns:
        Number of reviews cancelled

    Raises:
        ValueError: If the graph execution doesn't belong to the user
    """
    # Validate user ownership before cancelling reviews
    graph_exec = await get_graph_execution_meta(
        user_id=user_id, execution_id=graph_exec_id
    )
    if not graph_exec:
        raise ValueError(
            f"Graph execution {graph_exec_id} not found or doesn't belong to user {user_id}"
        )

    waiting = await get_waiting_review_ids_for_execution(graph_exec_id, user_id)
    # First: if the next write fails, a review still waits, and nothing starts either.
    await PendingHumanReview.prisma().update_many(
        where={
            "graphExecId": graph_exec_id,
            "userId": user_id,
            "status": {"not": ReviewStatus.WAITING},
            "processed": False,
        },
        data={"processed": True},
    )
    result = await PendingHumanReview.prisma().update_many(
        where={
            "graphExecId": graph_exec_id,
            "userId": user_id,
            "status": ReviewStatus.WAITING,
        },
        data={
            "status": ReviewStatus.REJECTED,
            "reviewMessage": "Execution was stopped by user",
            "processed": True,
            "reviewedAt": datetime.now(timezone.utc),
        },
    )
    # The gate's cards for those steps would otherwise wait in the chat for nothing.
    if waiting:
        await PendingHumanReview.prisma().delete_many(
            where={
                "nodeExecId": {"in": [step_card_id(user_id, s) for s in waiting]},
                "userId": user_id,
            }
        )
    await sync_awaiting_review(user_id, graph_exec.graph_id, graph_exec_id)
    return result


async def get_waiting_review_ids_for_execution(
    graph_exec_id: str, user_id: str
) -> list[str]:
    """The node execution ids of one graph execution's waiting reviews."""
    rows = await _WaitingReviewID.prisma().find_many(
        where={
            "graphExecId": graph_exec_id,
            "userId": user_id,
            "status": ReviewStatus.WAITING,
        }
    )
    return [row.nodeExecId for row in rows]


async def get_waiting_card_chat(node_exec_ids: list[str], user_id: str) -> str | None:
    """The chat one of these reviews waits in, if any of them waits in a chat."""
    if not node_exec_ids:
        return None
    cards = await _CardChat.prisma().find_many(
        where={
            "nodeExecId": {"in": node_exec_ids},
            "userId": user_id,
            "status": ReviewStatus.WAITING,
        }
    )
    return next(
        (
            chat
            for card in cards
            if (chat := card.chatSessionId or legacy_chat_session_id(card.graphExecId))
        ),
        None,
    )


class _WaitingReviewID(BasePendingHumanReview):
    """Prisma selects only the declared fields, so `payload` is never read."""

    nodeExecId: str


class _CardChat(BasePendingHumanReview):
    """Prisma selects only the declared fields, so `payload` is never read."""

    chatSessionId: Optional[str]
    graphExecId: Optional[str]


async def reopen_review(node_exec_id: str, user_id: str) -> int:
    """Put an answered review back to waiting, for an answer that never took effect."""
    return await PendingHumanReview.prisma().update_many(
        where={"nodeExecId": node_exec_id, "userId": user_id},
        data={
            "status": ReviewStatus.WAITING,
            "reviewMessage": None,
            "reviewedAt": None,
            "processed": False,
        },
    )


async def claim_approved_review(node_exec_id: str, user_id: str) -> bool:
    """Take an approved review for one run of its action, before it runs.

    The conditional update is the mutex: of several calls resuming the same
    approval at once, only the one whose update flips the row may run it.
    """
    claimed = await PendingHumanReview.prisma().update_many(
        where={
            "nodeExecId": node_exec_id,
            "userId": user_id,
            "status": ReviewStatus.APPROVED,
            "processed": False,
        },
        data={"processed": True},
    )
    return claimed == 1


async def release_review_claim(node_exec_id: str, user_id: str) -> int:
    """Give a claimed approval back when its action did not run, for a retry."""
    return await PendingHumanReview.prisma().update_many(
        where={
            "nodeExecId": node_exec_id,
            "userId": user_id,
            "status": ReviewStatus.APPROVED,
            "processed": True,
        },
        data={"processed": False},
    )


async def delete_review_by_node_exec_id(node_exec_id: str, user_id: str) -> int:
    """Delete a review record by node execution ID after it has been consumed.

    Used by CoPilot's resume_capability to clean up one-time-use review records
    after successful execution, and to use up an approval whose block has since
    been disabled.

    Args:
        node_exec_id: The node execution ID of the review to delete
        user_id: User ID for authorization

    Returns:
        Number of records deleted
    """
    return await PendingHumanReview.prisma().delete_many(
        where={"nodeExecId": node_exec_id, "userId": user_id}
    )


async def delete_review_as_read(
    node_exec_id: str, user_id: str, status: ReviewStatus, created_at: datetime
) -> int:
    """Delete a review only as it was read: the same row, still in ``status``.

    CoPilot's gate reuses a card's id once its row is deleted (the same call
    proposed again opens a fresh card under it), so a caller acting on a row
    it read must not delete a later one in its place. ``createdAt`` tells the
    rows apart, and the single DELETE is the mutex: of the callers that read
    one row, one deletes it. The column keeps milliseconds, which is enough:
    a later card under the same id is opened only after the user answered
    and someone spent the one before it.

    Returns:
        1 for the caller that took the row, else 0
    """
    return await PendingHumanReview.prisma().delete_many(
        where={
            "nodeExecId": node_exec_id,
            "userId": user_id,
            "status": status,
            "createdAt": created_at,
        }
    )
