"""A workflow step resumed from a review pause is held to that review's answer;
a step dispatched any other way never reads a review, or asks for one.

Workflow steps no longer pause for a review (the Human In The Loop block asks
in its own run). A step that paused before that keeps its review: when its
run resumes, a review still waiting holds it, a rejection stops it and an
approval runs it with the input the reviewer approved.

These drive the real ``execute_node`` -> ``Block._execute`` path through
``ExecutionProcessor._on_node_execution``; only the stored review is stood in
for.
"""

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from prisma.enums import ReviewStatus
from pydantic import BaseModel

from backend.blocks._base import Block
from backend.blocks.basic import StoreValueBlock
from backend.blocks.email_block import SendEmailBlock
from backend.blocks.helpers.review import HITLReviewHelper, ReviewDecision
from backend.blocks.human_in_the_loop import HumanInTheLoopBlock
from backend.data.execution import (
    ExecutionContext,
    ExecutionStatus,
    NodeExecutionEntry,
)
from backend.data.graph import Node
from backend.data.human_review import ReviewResult
from backend.data.model import NodeExecutionStats
from backend.executor.manager import ExecutionProcessor
from backend.executor.utils import NodeExecutionProgress

GRAPH_EXEC_ID = "exec-1"
NODE_EXEC_ID = "node-exec-1"
REJECTION = "Not this one"
STORE_INPUT = {"input": "post this"}


class _StepRun(BaseModel):
    """What one dispatch of the step did: its status and every output."""

    status: ExecutionStatus
    outputs: list[tuple[str, Any]]


@pytest.mark.parametrize(
    "redispatched_from, resumed",
    [
        pytest.param(None, False, id="first dispatch"),
        pytest.param(ExecutionStatus.QUEUED, False, id="from QUEUED"),
        pytest.param(ExecutionStatus.RUNNING, True, id="from RUNNING"),
        pytest.param(ExecutionStatus.REVIEW, True, id="from REVIEW"),
    ],
)
async def test_a_step_dispatched_again_from_review_or_running_reads_its_review(
    redispatched_from: ExecutionStatus | None, resumed: bool
):
    block = StoreValueBlock()
    seen: dict[str, Any] = {}

    async def execute(_input_data, **kwargs):
        seen.update(kwargs)
        yield "output", "ran"

    with patch.object(block, "execute", new=execute):
        await _dispatch(block, STORE_INPUT, redispatched_from, _no_review())

    assert seen["resumed_from_review"] is resumed


async def test_a_resumed_step_whose_review_still_waits_holds_without_running():
    review = AsyncMock(return_value=None)

    run = await _dispatch(
        StoreValueBlock(), STORE_INPUT, ExecutionStatus.REVIEW, review
    )

    review.assert_awaited_once()
    assert review.await_args.kwargs["ask"] is False
    assert review.await_args.kwargs["node_exec_id"] == NODE_EXEC_ID
    # The step's REVIEW status is written inside the review read mocked here;
    # review_decision_test.py checks it on a real stack
    # (test_a_step_paused_before_the_change_waits_while_its_review_waits).
    assert run.outputs == []


# RUNNING: the worker died after marking the resumed step RUNNING and before
# the block read its review, so recovery dispatches it again from RUNNING.
_RESUMED = pytest.mark.parametrize(
    "redispatched_from",
    [ExecutionStatus.REVIEW, ExecutionStatus.RUNNING],
    ids=["from REVIEW", "from RUNNING after a crash"],
)


@_RESUMED
async def test_a_resumed_step_whose_review_was_rejected_fails_without_running(
    redispatched_from: ExecutionStatus,
):
    review = AsyncMock(return_value=_decided(ReviewStatus.REJECTED, STORE_INPUT))

    run = await _dispatch(StoreValueBlock(), STORE_INPUT, redispatched_from, review)

    assert run.status == ExecutionStatus.FAILED
    ((name, error),) = run.outputs
    assert name == "error"
    assert "rejected by reviewer" in error and REJECTION in error


@_RESUMED
async def test_a_resumed_step_whose_review_was_approved_runs_the_reviewed_input(
    redispatched_from: ExecutionStatus,
):
    # The approval was already processed when the step first resumed; its
    # edited input still applies.
    review = AsyncMock(
        return_value=_decided(ReviewStatus.APPROVED, {"input": "edited"})
    )

    run = await _dispatch(StoreValueBlock(), STORE_INPUT, redispatched_from, review)

    assert run.status == ExecutionStatus.COMPLETED
    assert run.outputs == [("output", "edited")]


@pytest.mark.parametrize(
    "redispatched_from",
    [None, ExecutionStatus.QUEUED],
    ids=["first dispatch", "from QUEUED"],
)
async def test_a_step_not_resumed_from_a_review_never_reads_or_asks_for_one(
    redispatched_from: ExecutionStatus | None,
):
    review = AsyncMock(return_value=None)
    ask = AsyncMock(return_value=None)

    with patch.object(HITLReviewHelper, "get_or_create_human_review", ask):
        run = await _dispatch(StoreValueBlock(), STORE_INPUT, redispatched_from, review)

    review.assert_not_awaited()
    ask.assert_not_awaited()
    assert run.status == ExecutionStatus.COMPLETED
    assert run.outputs == [("output", STORE_INPUT["input"])]


async def test_a_resumed_human_in_the_loop_step_answers_only_through_its_own_run():
    """The block's own run reads its review, under its safe mode; the resume
    check leaves it alone, so the review is read once."""
    data = {"data": "post this", "name": "Send it?"}
    review = AsyncMock(return_value=_decided(ReviewStatus.APPROVED, "post this"))

    run = await _dispatch(HumanInTheLoopBlock(), data, ExecutionStatus.REVIEW, review)

    review.assert_awaited_once()
    assert review.await_args.kwargs["ask"] is True
    assert run.status == ExecutionStatus.COMPLETED
    assert ("approved_data", "post this") in run.outputs


@pytest.mark.parametrize("resumed", [False, True], ids=["fresh", "resumed"])
async def test_a_send_block_never_asks_for_a_review(resumed: bool):
    """A block that sends, once marked to pause before it ran, asks nobody:
    fresh, it reads nothing; resumed with no review of its own, it runs as
    it is."""
    inputs = {"to_email": "someone@example.com", "subject": "Hi", "body": "Hello"}
    stored = AsyncMock(return_value=None)
    ask = AsyncMock(return_value=None)

    with (
        patch.object(HITLReviewHelper, "get_stored_review", stored),
        patch.object(HITLReviewHelper, "get_or_create_human_review", ask),
    ):
        should_pause, data = await SendEmailBlock().is_block_exec_need_review(
            inputs,
            user_id="user-1",
            node_id="node-1",
            node_exec_id=NODE_EXEC_ID,
            graph_exec_id=GRAPH_EXEC_ID,
            graph_id="graph-1",
            graph_version=1,
            execution_context=ExecutionContext(graph_exec_id=GRAPH_EXEC_ID),
            resumed_from_review=resumed,
        )

    assert (should_pause, data) == (False, inputs)
    assert stored.await_count == int(resumed)
    ask.assert_not_awaited()


async def _dispatch(
    block: Block,
    inputs: dict[str, Any],
    redispatched_from: ExecutionStatus | None,
    review: AsyncMock,
) -> _StepRun:
    """Run one node of ``block`` through the real node run, its stored review
    answered by ``review``."""
    entry = NodeExecutionEntry(
        user_id="user-1",
        graph_exec_id=GRAPH_EXEC_ID,
        graph_id="graph-1",
        graph_version=1,
        node_exec_id=NODE_EXEC_ID,
        node_id="node-1",
        block_id=block.id,
        inputs=inputs,
    ).model_copy(
        update={
            "execution_context": ExecutionContext(graph_exec_id=GRAPH_EXEC_ID),
            "redispatched_from": redispatched_from,
        }
    )
    processor = ExecutionProcessor()
    processor.creds_manager = MagicMock()
    db_client = MagicMock(
        upsert_execution_output=AsyncMock(),
        get_node_execution=AsyncMock(return_value=None),
    )
    with (
        patch("backend.data.graph.get_block", return_value=block),
        patch("backend.data.graph.get_block_definition", return_value=block),
        patch("backend.executor.manager.async_update_node_execution_status"),
        patch.object(HITLReviewHelper, "handle_review_decision", review),
    ):
        _, status = await processor._on_node_execution(
            node=Node(id=entry.node_id, block_id=block.id),
            node_exec=entry,
            node_exec_progress=NodeExecutionProgress(),
            stats=NodeExecutionStats(),
            db_client=db_client,
            log_metadata=MagicMock(),
        )
    outputs = [
        (call.kwargs["output_name"], call.kwargs["output_data"])
        for call in db_client.upsert_execution_output.await_args_list
    ]
    return _StepRun(status=status, outputs=outputs)


def _decided(status: ReviewStatus, data: Any) -> ReviewDecision:
    return ReviewDecision.from_result(
        ReviewResult(
            data=data,
            status=status,
            message="" if status == ReviewStatus.APPROVED else REJECTION,
            processed=True,
            node_exec_id=NODE_EXEC_ID,
        )
    )


def _no_review() -> AsyncMock:
    return AsyncMock(return_value=None)
