"""Human-in-the-loop review processing, shared by the internal and v2 APIs.

One implementation so the two surfaces cannot disagree about which reviews a
request may touch, what a run's status has to be, or when execution resumes.
"""

import asyncio
import logging
from datetime import timedelta
from typing import Any, Optional, Sequence

from fastapi import HTTPException, status
from prisma.enums import ReviewStatus
from pydantic import BaseModel, Field

from backend.api.features.chat.removed_chat import chat_removed_error
from backend.api.features.experts.scheduling import refuse_while_team_expert_is_stopped
from backend.copilot.constants import parse_node_id_from_exec_id
from backend.copilot.db import get_chat_session_metadata
from backend.copilot.gate.chat_rules import ChatRule
from backend.copilot.gate.chat_rules import set_answer_rules as set_chat_rules
from backend.copilot.gate.decision_events import record_answer
from backend.copilot.gate.held import subject_keys as held_subject_keys
from backend.copilot.gate.held import wake as wake_for_held_calls
from backend.copilot.gate.workflow import (
    close_step_cards,
    finish_step_cards,
    is_step_card,
    step_of,
    step_rule_keys,
)
from backend.copilot.tasks.answer_analytics import track_review_answers
from backend.data.execution import (
    ExecutionContext,
    ExecutionStatus,
    GraphExecution,
    GraphExecutionMeta,
    end_waiting_run,
    get_graph_execution,
    get_graph_execution_meta,
    get_node_ids_by_node_exec_id,
)
from backend.data.expert_task_models import AnswerSurface
from backend.data.graph import get_graph_settings
from backend.data.human_review import (
    AnsweredRun,
    ProcessedReviews,
    create_auto_approval_record,
    get_answered_runs_not_resumed,
    get_reviews_by_node_exec_ids,
    has_pending_reviews_for_graph_exec,
    process_all_reviews_for_execution,
)
from backend.data.team_expert_connections import is_team_expert
from backend.data.user import get_user_by_id
from backend.data.workspace import get_or_create_workspace
from backend.executor.utils import add_graph_execution
from backend.util.clients import get_async_execution_event_bus
from backend.util.exceptions import (
    ExpertNotFoundError,
    ExpertRunPausedError,
    UserBannedError,
    UserPaywalledError,
)

from .model import ReviewItem

logger = logging.getLogger(__name__)

# An answer queues its run at once, which takes seconds. After a week, the check no
# longer acts on it.
PICK_UP_AFTER = timedelta(minutes=2)
PICK_UP_WITHIN = timedelta(days=7)
PICK_UPS_AT_ONCE = 50


class ReviewOutcome(BaseModel):
    """What processing a batch of review decisions did."""

    graph_exec_id: Optional[str] = Field(
        description="The run the reviews belonged to; None for an AutoPilot chat's"
    )
    approved_count: int
    rejected_count: int
    auto_approval_failed_count: int = Field(
        description="Approved reviews whose auto-approve-future record failed to save"
    )
    awaiting_other_cards: bool = Field(
        default=False,
        description="The answers started no chat turn: other cards in the chat wait",
    )


async def process_reviews(
    user_id: str,
    reviews: Sequence[ReviewItem],
    *,
    graph_exec_id: Optional[str] = None,
    organization_id: Optional[str] = None,
    team_id: Optional[str] = None,
    wait_for_other_cards: bool = False,
    surface: Optional[AnswerSurface] = None,
) -> ReviewOutcome:
    """Approve or reject reviews, then resume the run once none are pending.

    `graph_exec_id` pins the run the decisions must belong to, for a caller
    that already knows it from the URL; without it the run is taken from the
    reviews themselves, which must then all belong to one. `wait_for_other_cards`
    is a chat queue's answer, which starts no turn while another card waits.
    `surface` is where the answers were given, for the task events alone.
    """
    if not reviews:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="At least one review must be provided",
        )

    reviews_map = await get_reviews_by_node_exec_ids(
        [review.node_exec_id for review in reviews], user_id
    )
    missing_ids = {r.node_exec_id for r in reviews} - set(reviews_map)
    if missing_ids:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Review(s) not found: {', '.join(sorted(missing_ids))}",
        )

    graph_exec_id, chat_session_id = _one_scope(reviews_map.values(), graph_exec_id)
    if chat_session_id is not None:
        await _refuse_removed_chat(user_id, chat_session_id)
    # A run still running would finish its pass with nothing waiting, the step
    # unrun; a queued or ended run is safe to answer.
    steps = [step for review in reviews_map.values() if (step := step_of(review))]
    for run_id in dict.fromkeys(step.graph_exec_id for step in steps):
        run = await get_graph_execution_meta(user_id=user_id, execution_id=run_id)
        if run is None:
            continue
        if run.status == ExecutionStatus.RUNNING:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This workflow is still running other steps. Answer once it pauses.",
            )
        await _refuse_while_stopped(user_id, run)
    if graph_exec_id is not None:
        await _assert_awaiting_review(user_id, graph_exec_id)

    # Read before the answer lands: a turn it wakes claims the held calls.
    ruled = [r.node_exec_id for r in reviews if r.chat_rule]
    chat_rule_keys = (
        await held_subject_keys(chat_session_id, ruled)
        | step_rule_keys(reviews_map[node_exec_id] for node_exec_id in ruled)
        if chat_session_id is not None
        else {}
    )

    # An auto-approved review takes the original data: approving future runs of
    # a block is not the place to also edit this one's payload.
    answered_elsewhere: set[str] = set()
    updated_reviews = await process_all_reviews_for_execution(
        user_id=user_id,
        review_decisions={
            review.node_exec_id: (
                ReviewStatus.APPROVED if review.approved else ReviewStatus.REJECTED,
                None if review.auto_approve_future else review.reviewed_data,
                review.message,
            )
            for review in reviews
        },
        answered_elsewhere=answered_elsewhere,
    )
    # Only the cards this request answered: one another surface answered
    # first (a stale tab, a retry, a race) was counted where it was answered.
    await track_review_answers(
        user_id,
        surface=surface,
        payloads={key: review.payload for key, review in reviews_map.items()},
        approved={
            review.node_exec_id: review.approved
            for review in reviews
            if reviews_map[review.node_exec_id].status == ReviewStatus.WAITING
            and review.node_exec_id not in answered_elsewhere
        },
        parked_at={key: review.created_at for key, review in reviews_map.items()},
    )

    rules: dict[str, ChatRule | None] = {
        review.node_exec_id: review.chat_rule for review in reviews
    }
    for node_exec_id, card in updated_reviews.items():
        # An answer sent twice counts once.
        if reviews_map[node_exec_id].status == ReviewStatus.WAITING:
            record_answer(user_id, card, rules[node_exec_id])

    failed = await _record_auto_approvals(
        user_id,
        {r.node_exec_id: r.auto_approve_future for r in reviews},
        updated_reviews,
        graph_exec_id,
    )

    if chat_session_id is not None and chat_rule_keys:
        await set_chat_rules(
            chat_session_id,
            user_id,
            updated_reviews,
            rules,
            chat_rule_keys,
            {review.node_exec_id: review.chat_rule_scope for review in reviews},
        )

    # A held call finishes on its own: an answer starts the chat's next turn, or
    # from the chat's own queue, its last answer does.
    awaiting_other_cards = False
    if chat_session_id is not None and updated_reviews:
        # A workflow step's card answers the step's own row; its run resumes
        # below, so the card never wakes the chat.
        finished = await finish_step_cards(user_id, updated_reviews.values())
        for run in {step.graph_exec_id: step for step in finished.answered}.values():
            meta = await get_graph_execution_meta(
                user_id=user_id, execution_id=run.graph_exec_id
            )
            if (
                meta is not None
                and meta.status in (ExecutionStatus.REVIEW, ExecutionStatus.INCOMPLETE)
                and not await has_pending_reviews_for_graph_exec(run.graph_exec_id)
            ):
                await _resume(
                    user_id,
                    run.graph_exec_id,
                    run.graph_id,
                    run.graph_version,
                    run_scope=(meta.organization_id, meta.team_id),
                    organization_id=organization_id,
                    team_id=team_id,
                )
        awaiting_other_cards = not await wake_for_held_calls(
            user_id,
            chat_session_id,
            [r for r in updated_reviews.values() if not is_step_card(r)],
            until_last=wait_for_other_cards,
        )
        if finished.failed:
            # Each card is kept, so answering it again finishes the job.
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="The answer could not reach its workflow step. Try again.",
            )

    if graph_exec_id is not None and updated_reviews:
        await close_step_cards(user_id, updated_reviews)
        await _resume_if_nothing_pending(
            user_id,
            graph_exec_id,
            updated_reviews,
            organization_id=organization_id,
            team_id=team_id,
        )

    return ReviewOutcome(
        graph_exec_id=graph_exec_id,
        approved_count=sum(
            1 for r in updated_reviews.values() if r.status == ReviewStatus.APPROVED
        ),
        rejected_count=sum(
            1 for r in updated_reviews.values() if r.status == ReviewStatus.REJECTED
        ),
        auto_approval_failed_count=failed,
        awaiting_other_cards=awaiting_other_cards,
    )


def _one_scope(
    reviews, graph_exec_id: Optional[str]
) -> tuple[Optional[str], Optional[str]]:
    """The one run, or the one chat, every decision belongs to."""
    scopes = {(review.graph_exec_id, review.session_id) for review in reviews}
    if graph_exec_id is not None:
        if {g for g, _ in scopes} != {graph_exec_id}:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Review(s) not found for run {graph_exec_id}",
            )
        return graph_exec_id, None

    if len(scopes) > 1:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="All reviews in a single request must belong to the same execution.",
        )
    return next(iter(scopes))


async def _refuse_removed_chat(user_id: str, chat_session_id: str) -> None:
    """A card left in a chat its expert's reset removed: an answer would run
    the held call in a chat that never opens again, so say why instead."""
    session = await get_chat_session_metadata(chat_session_id)
    if session is None or session.user_id != user_id:
        return
    if session.archived_at is not None:
        raise await chat_removed_error(session)


async def _assert_awaiting_review(user_id: str, graph_exec_id: str) -> None:
    graph_exec_meta = await get_graph_execution_meta(
        user_id=user_id, execution_id=graph_exec_id
    )
    if not graph_exec_meta:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Graph execution #{graph_exec_id} not found",
        )
    if graph_exec_meta.status not in (
        ExecutionStatus.REVIEW,
        ExecutionStatus.INCOMPLETE,
    ):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "Cannot process reviews while execution status is "
                f"{graph_exec_meta.status}"
            ),
        )
    await _refuse_while_stopped(user_id, graph_exec_meta)


async def _refuse_while_stopped(user_id: str, run: GraphExecutionMeta) -> None:
    """Keep the answer from being used up while the team's expert the run is for is
    paused or switched off: the run would be refused, and the person not told."""
    if run.expert_id is None:
        return
    try:
        await refuse_while_team_expert_is_stopped(user_id, run.expert_id)
    except ExpertRunPausedError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"{error} Your answer wasn't saved, so you can give it again later.",
        ) from error


async def _record_auto_approvals(
    user_id: str,
    requested: dict[str, bool],
    updated_reviews: dict[str, Any],
    graph_exec_id: Optional[str],
) -> int:
    """Save one auto-approval per node, returning how many could not be saved."""
    node_exec_ids = [
        node_exec_id
        for node_exec_id, review in updated_reviews.items()
        if review.status == ReviewStatus.APPROVED and requested.get(node_exec_id, False)
    ]
    node_id_map = await _resolve_node_ids(node_exec_ids, graph_exec_id)

    # Deduplicate by node_id — concurrent reviews of one node would otherwise race.
    by_node: dict[str, Any] = {}
    for node_exec_id in node_exec_ids:
        node_id = node_id_map.get(node_exec_id)
        if node_id and node_id not in by_node:
            by_node[node_id] = updated_reviews[node_exec_id]

    results = await asyncio.gather(
        *[
            _create_auto_approval(user_id, node_id, review)
            for node_id, review in by_node.items()
        ],
        return_exceptions=True,
    )
    return sum(1 for saved in results if isinstance(saved, BaseException) or not saved)


async def _create_auto_approval(user_id: str, node_id: str, review) -> bool:
    try:
        await create_auto_approval_record(
            user_id=user_id,
            graph_exec_id=review.graph_exec_id,
            graph_id=review.graph_id,
            graph_version=review.graph_version,
            node_id=node_id,
            payload=review.payload,
            chat_session_id=review.session_id,
        )
        return True
    except Exception as e:
        logger.error(
            f"Failed to create auto-approval record for node {node_id}", exc_info=e
        )
        return False


async def _resolve_node_ids(
    node_exec_ids: list[str], graph_exec_id: Optional[str]
) -> dict[str, str]:
    """Resolve node_exec_id -> node_id for auto-approval records.

    A chat review's id encodes its node id as "{node_id}:{random}".
    """
    if not node_exec_ids:
        return {}
    if graph_exec_id is None:
        return {neid: parse_node_id_from_exec_id(neid) for neid in node_exec_ids}

    by_exec_id = await get_node_ids_by_node_exec_id(graph_exec_id, node_exec_ids)
    for missing in [neid for neid in node_exec_ids if neid not in by_exec_id]:
        logger.error(f"Failed to resolve node_id for {missing}: execution not found.")
    return {neid: by_exec_id[neid] for neid in node_exec_ids if neid in by_exec_id}


async def _resume_if_nothing_pending(
    user_id: str,
    graph_exec_id: str,
    updated_reviews: ProcessedReviews,
    *,
    organization_id: Optional[str],
    team_id: Optional[str],
) -> None:
    # Decided in the transaction that answered the reviews: of two requests
    # answering a run's last reviews only one resumes it, and a replayed
    # answer resumes nothing.
    if not updated_reviews.should_resume:
        return

    first_review = next(iter(updated_reviews.values()))
    await _resume(
        user_id,
        graph_exec_id,
        first_review.graph_id,
        first_review.graph_version,
        run_scope=(first_review.organization_id, first_review.team_id),
        organization_id=organization_id,
        team_id=team_id,
    )


async def _resume(
    user_id: str,
    graph_exec_id: str,
    graph_id: Optional[str],
    graph_version: Optional[int],
    *,
    run_scope: tuple[Optional[str], Optional[str]],
    organization_id: Optional[str],
    team_id: Optional[str],
) -> None:
    """Re-queue a run whose reviews are all answered; its paused steps re-run
    and find their answers.

    `run_scope` is the organization and team the run is stored in, whose
    library entry holds its settings; `organization_id`/`team_id` are the
    caller's, which the resume checks against the run's.
    """
    run_organization_id, run_team_id = run_scope
    try:
        assert graph_id and graph_version is not None
        # The workspace may be created, so it waits until both reads succeed.
        user, settings = await asyncio.gather(
            get_user_by_id(user_id),
            get_graph_settings(
                user_id=user_id,
                graph_id=graph_id,
                graph_version=graph_version,
                organization_id=run_organization_id,
                team_id=run_team_id,
            ),
        )
        workspace = await get_or_create_workspace(user_id)
        await add_graph_execution(
            graph_id=graph_id,
            user_id=user_id,
            graph_exec_id=graph_exec_id,
            execution_context=ExecutionContext(
                human_in_the_loop_safe_mode=settings.human_in_the_loop_safe_mode,
                user_timezone=user.timezone,
                workspace_id=workspace.id,
                organization_id=run_organization_id,
                team_id=run_team_id,
            ),
            organization_id=organization_id,
            team_id=team_id,
        )
        logger.info(f"Resumed execution {graph_exec_id}")
    except (ExpertRunPausedError, UserBannedError, UserPaywalledError) as e:
        # Whatever it is may pass, and the regular check asks again.
        logger.info(f"Execution {graph_exec_id} can't be resumed now: {e}")
    except ExpertNotFoundError as e:
        logger.info(f"Execution {graph_exec_id} can't be resumed: {e}")
        try:
            await _end_run_of_gone_expert(user_id, graph_exec_id)
        except Exception as error:
            # The answer is saved, and the regular check tries again.
            logger.error(f"Failed to end execution {graph_exec_id}: {error}")
    except Exception as e:
        logger.error(f"Failed to resume execution {graph_exec_id}: {e}")


async def _end_run_of_gone_expert(user_id: str, graph_exec_id: str) -> None:
    """End a run whose team's expert was archived, or whose person left the team, since
    they were asked, and say why."""
    run = await get_graph_execution(
        user_id=user_id, execution_id=graph_exec_id, include_node_executions=False
    )
    if run is None or run.expert_id is None or not await is_team_expert(run.expert_id):
        return
    await _end_and_tell(
        run,
        "This run couldn't go on. The expert it was for isn't available to you any "
        "more.",
    )


async def resume_answered_runs() -> None:
    """Pick up the runs whose last answer was saved but which weren't queued again,
    whatever failed in between. The scheduler starts this every few minutes.

    Each is queued as its answer would have, which happens once however many try: the
    status leaves REVIEW in one write. A run that can't go on now, while its expert
    is paused for instance, is tried again the next time."""
    picked = await get_answered_runs_not_resumed(
        answered_for=PICK_UP_AFTER,
        answered_within=PICK_UP_WITHIN,
        limit=PICK_UPS_AT_ONCE,
    )
    for run_id in [run.id for run in picked]:
        try:
            await _pick_up(run_id)
        except Exception as e:
            logger.error(f"Failed to pick up execution {run_id}: {e}")


async def _pick_up(run_id: str) -> None:
    # Asked again: while the ones before it had their turn, somebody may have stopped
    # it, or it went on and asks something new.
    for run in await get_answered_runs_not_resumed(
        answered_for=PICK_UP_AFTER,
        answered_within=PICK_UP_WITHIN,
        limit=1,
        run_id=run_id,
    ):
        logger.info(f"Execution {run.id} was answered but not resumed")
        if not run.has_step_left:
            await _end_unfinished(run)
            continue
        await _resume(
            run.user_id,
            run.id,
            run.graph_id,
            run.graph_version,
            run_scope=(run.organization_id, run.team_id),
            organization_id=run.organization_id,
            team_id=run.team_id,
        )


async def _end_unfinished(run: AnsweredRun) -> None:
    """End a run whose steps were ended, but not the run itself. Queued again, it
    would finish without its answered step."""
    stored = await get_graph_execution(
        user_id=run.user_id, execution_id=run.id, include_node_executions=False
    )
    if stored is None:
        return
    error = stored.stats and stored.stats.error
    await _end_and_tell(
        stored,
        error
        or "This run couldn't go on after its last answer. Start the workflow again.",
    )


async def _end_and_tell(run: GraphExecution, error: str) -> None:
    ended = await end_waiting_run(run, error)
    if ended is None:
        return
    try:
        await get_async_execution_event_bus().publish(ended)
    except Exception:
        # The run has ended either way: an open list only learns of it later.
        logger.warning(f"Could not tell that run {run.id} ended", exc_info=True)
