import logging
from typing import List

import autogpt_libs.auth as autogpt_auth_lib
from fastapi import APIRouter, Depends, HTTPException, Query, Security, status

from backend.copilot.constants import legacy_chat_session_id
from backend.copilot.gate.held import answered_cards as held_answered_cards
from backend.copilot.gate.held import wake as wake_for_held_calls
from backend.copilot.rate_limit import enforce_payment_paywall
from backend.data.execution import get_graph_execution_meta
from backend.data.human_review import (
    get_pending_reviews_for_chat_session,
    get_pending_reviews_for_execution,
    get_pending_reviews_for_user,
)
from backend.util.models import MAX_PAGE

from .model import PendingHumanReviewModel, ReviewRequest, ReviewResponse
from .service import process_reviews

logger = logging.getLogger(__name__)


router = APIRouter(
    tags=["v2", "executions", "review"],
    dependencies=[Security(autogpt_auth_lib.requires_user)],
)


@router.get(
    "/pending",
    summary="Get Pending Reviews",
    response_model=List[PendingHumanReviewModel],
    responses={
        200: {"description": "List of pending reviews"},
        500: {"description": "Server error", "content": {"application/json": {}}},
    },
)
async def list_pending_reviews(
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    page: int = Query(1, ge=1, le=MAX_PAGE, description="Page number (1-indexed)"),
    page_size: int = Query(25, ge=1, le=100, description="Number of reviews per page"),
) -> List[PendingHumanReviewModel]:
    """Get all pending reviews for the current user.

    Retrieves all reviews with status "WAITING" that belong to the authenticated user.
    Results are ordered by creation time (newest first).

    Args:
        user_id: Authenticated user ID from security dependency

    Returns:
        List of pending review objects with status converted to typed literals

    Raises:
        HTTPException: If authentication fails or database error occurs

    Note:
        Reviews with invalid status values are logged as warnings but excluded
        from results rather than failing the entire request.
    """

    return await get_pending_reviews_for_user(user_id, page, page_size)


@router.get(
    "/execution/{graph_exec_id}",
    summary="Get Pending Reviews for Execution",
    response_model=List[PendingHumanReviewModel],
    responses={
        200: {"description": "List of pending reviews for the execution"},
        404: {"description": "Graph execution not found"},
        500: {"description": "Server error", "content": {"application/json": {}}},
    },
)
async def list_pending_reviews_for_execution(
    graph_exec_id: str,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
) -> List[PendingHumanReviewModel]:
    """Get all pending reviews for a specific graph execution.

    Retrieves all reviews with status "WAITING" for the specified graph execution
    that belong to the authenticated user. Results are ordered by creation time
    (oldest first) to preserve review order within the execution.

    Args:
        graph_exec_id: ID of the graph execution to get reviews for
        user_id: Authenticated user ID from security dependency

    Returns:
        List of pending review objects for the specified execution

    Raises:
        HTTPException:
            - 404: If the graph execution doesn't exist or isn't owned by this user
            - 500: If authentication fails or database error occurs

    Note:
        Only returns reviews owned by the authenticated user for security.
        Reviews with invalid status are excluded with warning logs.
    """

    # Clients built before chat reviews had their own route ask for a chat
    # under its old synthetic id.
    if session_id := legacy_chat_session_id(graph_exec_id):
        return await get_pending_reviews_for_chat_session(session_id, user_id)

    graph_exec = await get_graph_execution_meta(
        user_id=user_id, execution_id=graph_exec_id
    )
    if not graph_exec:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Graph execution #{graph_exec_id} not found",
        )

    return await get_pending_reviews_for_execution(graph_exec_id, user_id)


@router.get(
    "/session/{chat_session_id}",
    summary="Get Pending Reviews for Chat Session",
    response_model=List[PendingHumanReviewModel],
    responses={
        200: {"description": "List of pending reviews for the chat session"},
        500: {"description": "Server error", "content": {"application/json": {}}},
    },
)
async def list_pending_reviews_for_chat_session(
    chat_session_id: str,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
) -> List[PendingHumanReviewModel]:
    """Get the reviews an AutoPilot chat is waiting on, oldest first.

    Only the caller's own reviews are returned, so another user's chat session
    id yields an empty list.
    """
    return await get_pending_reviews_for_chat_session(chat_session_id, user_id)


@router.get(
    "/session/{chat_session_id}/answered",
    summary="Get Answered Reviews Waiting to Run for Chat Session",
    response_model=List[PendingHumanReviewModel],
)
async def list_answered_reviews_for_chat_session(
    chat_session_id: str,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
) -> List[PendingHumanReviewModel]:
    """The chat's answered cards whose calls have not run yet, oldest first, so
    its box still shows them as answered, with Close and continue, after a reload."""
    return await held_answered_cards(user_id, chat_session_id)


@router.post(
    "/action",
    response_model=ReviewResponse,
    dependencies=[Depends(enforce_payment_paywall)],
)
async def process_review_action(
    request: ReviewRequest,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
) -> ReviewResponse:
    """Process reviews with approve or reject actions."""
    outcome = await process_reviews(
        user_id,
        request.reviews,
        wait_for_other_cards=request.wait_for_other_cards,
        surface=request.surface,
    )

    error_message = None
    if outcome.auto_approval_failed_count:
        error_message = (
            f"{outcome.auto_approval_failed_count} auto-approval setting(s) could "
            f"not be saved. You may need to manually approve these reviews in "
            f"future executions."
        )

    return ReviewResponse(
        approved_count=outcome.approved_count,
        rejected_count=outcome.rejected_count,
        failed_count=outcome.auto_approval_failed_count,
        error=error_message,
        awaiting_other_cards=outcome.awaiting_other_cards,
    )


@router.post(
    "/session/{chat_session_id}/continue",
    summary="Continue Chat With Answered Reviews",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(enforce_payment_paywall)],
)
async def continue_with_answered_reviews(
    chat_session_id: str,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
) -> None:
    """Start the chat's turn with the cards answered so far; the rest stay open
    and the turn is told how many still wait."""
    await wake_for_held_calls(user_id, chat_session_id)
