"""Unit tests for the HITL review helper chain, and for the answer a workflow
step resumed from a review pause keeps."""

from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from typing import TypedDict
from unittest.mock import AsyncMock, patch

import pytest

from backend.blocks.basic import StoreValueBlock
from backend.blocks.discord.bot_blocks import SendDiscordMessageBlock
from backend.blocks.google.docs import GoogleDocsShareBlock
from backend.blocks.helpers.review import SAFE_MODE_OFF_MESSAGE, HITLReviewHelper
from backend.blocks.human_in_the_loop import HumanInTheLoopBlock
from backend.blocks.medium import PublishToMediumBlock
from backend.data.execution import ExecutionContext, ExecutionStatus
from backend.data.human_review import ReviewResult, ReviewStatus
from backend.util.exceptions import (
    BlockExecutionError,
    BlockInputError,
    BlockUnknownError,
)

_REVIEW = "backend.blocks.helpers.review"
_INPUT = {"channel_name": "general", "message_content": "hi"}
_EDITED = {"channel_name": "general", "message_content": "edited"}


class _StepIds(TypedDict):
    user_id: str
    node_id: str
    node_exec_id: str
    graph_exec_id: str
    graph_id: str
    graph_version: int


_STEP: _StepIds = {
    "user_id": "u1",
    "node_id": "n-1",
    "node_exec_id": "ne-1",
    "graph_exec_id": "ge-1",
    "graph_id": "g-1",
    "graph_version": 1,
}
_CTX = ExecutionContext(user_id="u1", graph_exec_id="ge-1")


def _row(
    status: ReviewStatus,
    payload: dict | None = None,
    message: str = "",
    processed: bool = False,
) -> SimpleNamespace:
    """A review stored on the step, as the Prisma-or-RPC read returns it."""
    return SimpleNamespace(
        payload=_INPUT if payload is None else payload,
        status=status,
        review_message=message,
        processed=processed,
    )


def _pause(
    rows: dict[str, SimpleNamespace] | None = None,
    read_error: Exception | None = None,
    **helpers,
):
    """The review helper's DB calls stubbed, ``rows`` the reviews already
    stored (``read_error`` from reading them). Returns the stubs, the read
    and the patches to start."""
    stubs = {
        "check_approval": AsyncMock(return_value=None),
        "get_or_create_human_review": AsyncMock(return_value=None),
        "update_node_execution_status": AsyncMock(),
        "update_review_processed_status": AsyncMock(),
        **helpers,
    }
    reads = SimpleNamespace(
        get_reviews_by_node_exec_ids=AsyncMock(
            return_value=rows or {}, side_effect=read_error
        )
    )
    patches = [patch.object(HITLReviewHelper, k, v) for k, v in stubs.items()]
    patches.append(patch(f"{_REVIEW}.review_db", return_value=reads))
    return stubs, reads, patches


@contextmanager
def _started(patches) -> Iterator[None]:
    with ExitStack() as stack:
        for p in patches:
            stack.enter_context(p)
        yield


@pytest.mark.asyncio
async def test_handle_review_decision_threads_org_to_review_row():
    """The execution's org/team must reach the PendingHumanReview row —
    the review helper chain previously dropped them between the block's
    ExecutionContext and ``get_or_create_human_review``."""
    approved = ReviewResult(
        data={"x": 1},
        status=ReviewStatus.APPROVED,
        message="ok",
        processed=True,
        node_exec_id="ne-1",
    )
    stubs, _, patches = _pause(
        get_or_create_human_review=AsyncMock(return_value=approved)
    )

    with _started(patches):
        decision = await HITLReviewHelper.handle_review_decision(
            input_data={"x": 1},
            user_id="u1",
            node_id="n-1",
            node_exec_id="ne-1",
            graph_exec_id="ge-1",
            graph_id="g-1",
            graph_version=1,
            block_name="TestBlock",
            organization_id="org-exec",
            team_id="team-exec",
        )

    assert decision is not None
    assert decision.should_proceed is True
    kwargs = stubs["get_or_create_human_review"].await_args.kwargs
    assert kwargs["organization_id"] == "org-exec"
    assert kwargs["team_id"] == "team-exec"


# ---- a step keeps only an answer it was already given ----------------------


@pytest.mark.parametrize(
    "block",
    [SendDiscordMessageBlock(), StoreValueBlock()],
    ids=["send_block", "store_block"],
)
async def test_a_step_that_did_not_resume_from_a_review_reads_none(block):
    """No step pauses for a review any more, so only one resumed from a pause
    reads a stored answer: a send block runs on its own input like any other,
    even with a rejection stored under its id."""
    stubs, reads, patches = _pause({"ne-1": _row(ReviewStatus.REJECTED, message="no")})

    with _started(patches):
        paused, data = await block.is_block_exec_need_review(
            _INPUT, **_STEP, execution_context=_CTX
        )

    assert (paused, data) == (False, _INPUT)
    reads.get_reviews_by_node_exec_ids.assert_not_awaited()
    stubs["get_or_create_human_review"].assert_not_awaited()
    stubs["update_node_execution_status"].assert_not_awaited()


@pytest.mark.parametrize(
    "stored, outcome",
    [
        (None, "runs_own"),
        (_row(ReviewStatus.WAITING), "waits"),
        (_row(ReviewStatus.APPROVED, payload=_EDITED), "runs_approved"),
        (_row(ReviewStatus.REJECTED, message="Not this one"), "stops"),
    ],
    ids=["no_review", "waiting", "approved_with_edits", "rejected"],
)
async def test_a_resumed_step_keeps_the_answer_its_review_got(
    stored: SimpleNamespace | None, outcome: str
):
    """A step paused for a review before steps stopped asking keeps that
    review's answer when its run resumes: still waiting holds it, a rejection
    stops it, an approval runs the reviewer's input, and with no review it runs
    as it is. It never asks anew."""
    stubs, _, patches = _pause({} if stored is None else {"ne-1": stored})

    with _started(patches):
        if outcome == "stops":
            with pytest.raises(BlockExecutionError, match="Not this one"):
                await SendDiscordMessageBlock().is_block_exec_need_review(
                    _INPUT, **_STEP, execution_context=_CTX, resumed_from_review=True
                )
            result = None
        else:
            result = await SendDiscordMessageBlock().is_block_exec_need_review(
                _INPUT, **_STEP, execution_context=_CTX, resumed_from_review=True
            )

    expected = {
        "runs_own": (False, _INPUT),
        "waits": (True, _INPUT),
        "runs_approved": (False, _EDITED),
        "stops": None,
    }[outcome]
    assert result == expected
    held = stubs["update_node_execution_status"]
    if outcome == "waits":
        held.assert_awaited_once_with(exec_id="ne-1", status=ExecutionStatus.REVIEW)
    else:
        held.assert_not_awaited()
    stubs["check_approval"].assert_not_awaited()
    stubs["get_or_create_human_review"].assert_not_awaited()


async def test_a_human_in_the_loop_step_is_never_held_by_the_resume_check():
    """A Human In The Loop step reads its review in its own run, which outputs
    the approved or rejected data; the resume check must leave it to that."""
    stubs, reads, patches = _pause({"ne-1": _row(ReviewStatus.WAITING)})

    with _started(patches):
        paused, data = await HumanInTheLoopBlock().is_block_exec_need_review(
            _INPUT, **_STEP, execution_context=_CTX, resumed_from_review=True
        )

    assert (paused, data) == (False, _INPUT)
    reads.get_reviews_by_node_exec_ids.assert_not_awaited()
    stubs["update_node_execution_status"].assert_not_awaited()


@pytest.mark.parametrize("resumed", [False, True], ids=["fresh", "resumed"])
async def test_the_resume_marker_never_reaches_a_blocks_run(resumed: bool):
    """The executor passes ``resumed_from_review`` beside the block's kwargs;
    ``_execute`` takes it out, so a block's run never sees an argument it
    does not declare."""
    block = StoreValueBlock()
    received: dict = {}

    async def run(input_data, **kwargs):
        received.update(kwargs)
        yield "output", input_data.input

    setattr(block, "run", run)
    _, reads, patches = _pause()

    with _started(patches):
        outputs = [
            output
            async for output in block.execute(
                {"input": "kept"},
                **_STEP,
                execution_context=_CTX,
                resumed_from_review=resumed,
            )
        ]

    assert outputs == [("output", "kept")]
    assert "resumed_from_review" not in received
    assert reads.get_reviews_by_node_exec_ids.await_count == int(resumed)


# ---- the order of a step's decision ---------------------------------------

_APPROVE_FUTURE = ReviewResult(
    data=_INPUT,
    status=ReviewStatus.APPROVED,
    message="Auto-approved (user approved all future actions for this node)",
    processed=True,
    node_exec_id="auto_approve_ge-1_n-1",
)


@pytest.mark.parametrize("ask", [True, False], ids=["safe_mode_on", "safe_mode_off"])
@pytest.mark.parametrize(
    "stored, processed, outcome",
    [
        (None, False, "runs"),
        (ReviewStatus.WAITING, False, "waits"),
        (ReviewStatus.APPROVED, False, "runs_approved"),
        (ReviewStatus.APPROVED, True, "runs_approved"),
        (ReviewStatus.REJECTED, False, "stops"),
        (ReviewStatus.REJECTED, True, "stops"),
    ],
    ids=[
        "no_review",
        "waiting",
        "approved",
        "approved_processed",
        "rejected",
        "rejected_processed",
    ],
)
async def test_a_steps_own_review_decides_it_whatever_the_safe_mode(
    stored: ReviewStatus | None, processed: bool, outcome: str, ask: bool
):
    """The step's own review comes first, whatever the safe mode: a rejection
    stops it, an approval runs the reviewer's data, and a review still waiting
    holds it for the answer. An "approve future" for the node never outranks
    it; with no review, the step runs as it is."""
    rows = (
        {}
        if stored is None
        else {"ne-1": _row(stored, payload=_EDITED, processed=processed)}
    )
    stubs, _, patches = _pause(
        rows, check_approval=AsyncMock(return_value=_APPROVE_FUTURE)
    )
    with _started(patches):
        decision = await HITLReviewHelper.handle_review_decision(
            input_data=_INPUT,
            user_id="u1",
            node_id="n-1",
            node_exec_id="ne-1",
            graph_exec_id="ge-1",
            graph_id="g-1",
            graph_version=1,
            ask=ask,
        )

    if outcome == "waits":
        assert decision is None
        stubs["update_node_execution_status"].assert_awaited_once_with(
            exec_id="ne-1", status=ExecutionStatus.REVIEW
        )
        stubs["check_approval"].assert_not_awaited()
    else:
        assert decision is not None
        assert decision.should_proceed is (outcome != "stops")
        if outcome != "stops":
            assert decision.review_result.data == (
                _EDITED if outcome == "runs_approved" else _INPUT
            )
        if stored is None:
            assert decision.message == (
                _APPROVE_FUTURE.message if ask else SAFE_MODE_OFF_MESSAGE
            )
    assert stubs["check_approval"].await_count == int(ask and stored is None)
    stubs["get_or_create_human_review"].assert_not_awaited()
    marked = stubs["update_review_processed_status"]
    if outcome in ("runs_approved", "stops") and not processed:
        marked.assert_awaited_once_with(node_exec_id="ne-1", processed=True)
    else:
        marked.assert_not_awaited()


@pytest.mark.parametrize("ask", [True, False], ids=["safe_mode_on", "safe_mode_off"])
async def test_an_answer_that_cannot_be_read_fails_the_step(ask: bool):
    """A failed read is never taken for no answer, which would run a step its
    reviewer may have rejected."""
    stubs, _, patches = _pause(read_error=ConnectionError("down"))
    with _started(patches):
        with pytest.raises(RuntimeError, match="review saved for step ne-1"):
            await HITLReviewHelper.handle_review_decision(
                input_data=_INPUT,
                user_id="u1",
                node_id="n-1",
                node_exec_id="ne-1",
                graph_exec_id="ge-1",
                graph_id="g-1",
                graph_version=1,
                ask=ask,
            )
    stubs["check_approval"].assert_not_awaited()


def test_an_approval_never_replaces_the_runs_credentials():
    """The reviewer's edits apply over this run's input, which keeps the
    credentials this run resolved; a stored credential field never wins."""
    own = {
        **_INPUT,
        "credentials": {
            "id": "this-runs-login",
            "provider": "discord",
            "type": "api_key",
            "title": "Bot",
        },
    }
    reviewed = {
        **_INPUT,
        "message_content": "edited",
        "credentials": {
            "id": "another-login",
            "provider": "discord",
            "type": "api_key",
            "title": "Other",
        },
    }

    approved = SendDiscordMessageBlock()._approved_input(own, reviewed)

    assert approved == {**own, "message_content": "edited"}


def _login(login_id: str, provider: str = "discord") -> dict:
    return {"id": login_id, "provider": provider, "type": "api_key", "title": "x"}


_POST = {"title": "Launch", "content": "Body", "publish_status": "bogus"}


async def test_a_step_nobody_reviewed_runs_on_its_own_input_untouched():
    """A resumed step with no review hands the run's own input back as it is,
    never coerced again: a value coercion can't convert stays for the block's
    own input check, not an error from the resume check."""
    own = {**_POST, "credentials": _login("this-runs-login", "medium")}
    _, _, patches = _pause()
    with _started(patches):
        paused, data = await PublishToMediumBlock().is_block_exec_need_review(
            own, **_STEP, execution_context=_CTX, resumed_from_review=True
        )

    assert not paused
    assert data == own


def test_an_approved_value_that_cannot_be_converted_is_an_input_error():
    own = {**_POST, "publish_status": "draft"}
    own["credentials"] = _login("this-runs-login", "medium")

    with pytest.raises(BlockInputError, match="publish_status"):
        PublishToMediumBlock()._approved_input(own, dict(_POST))


async def test_a_step_whose_saved_review_cannot_be_read_does_not_run():
    """Run as the executor runs a resumed step, the step fails with an error
    that says its saved review could not be read, and its own run never
    starts."""
    block = SendDiscordMessageBlock()
    run = AsyncMock()
    setattr(block, "run", run)
    _, _, patches = _pause(read_error=ConnectionError("down"))
    with _started(patches):
        with pytest.raises(BlockUnknownError, match="review saved for step ne-1"):
            async for _ in block.execute(
                dict(_INPUT),
                **_STEP,
                execution_context=_CTX,
                resumed_from_review=True,
            ):
                pass
    run.assert_not_called()


def test_a_field_the_reviewer_removed_stays_removed():
    """Clearing a field on the review card drops it from the payload: the
    approved step runs without it, not with the run's original value."""
    own = {**_INPUT, "server_name": "Ops", "credentials": _login("this-runs-login")}

    approved = SendDiscordMessageBlock()._approved_input(own, dict(_INPUT))

    assert approved == {**_INPUT, "credentials": own["credentials"]}


def test_a_reviewer_never_sets_a_secret_or_a_login():
    """A secret and a login are the run's own: an edited one, or one the
    reviewer added, never reaches the approved step."""
    content = {"title": "Launch", "content": "Body", "publish_status": "draft"}
    own = {**content, "author_id": "this-runs-author"}
    own["credentials"] = _login("this-runs-login", "medium")
    reviewed = {**content, "title": "Edited", "author_id": "another-author"}
    reviewed["credentials"] = _login("another-login", "medium")
    no_secret = {k: v for k, v in own.items() if k != "author_id"}

    edited = PublishToMediumBlock()._approved_input(own, reviewed)
    added = PublishToMediumBlock()._approved_input(no_secret, reviewed)

    assert edited == {**own, "title": "Edited"}
    assert added == {**no_secret, "title": "Edited"}


@pytest.mark.parametrize("reviewer_key", ["_credentials_id", "credentials_id"])
@pytest.mark.parametrize("own_key", ["_credentials_id", "credentials_id", None])
def test_a_reviewer_picks_another_file_but_never_another_account(
    reviewer_key: str, own_key: str | None
):
    """The reviewer may pick another document; the account behind the picker
    is the run's own, under either spelling the picker model accepts. One the
    reviewer sends is dropped, and with no account of the run's, none."""
    own = {"id": "doc-1", "name": "Plan"}
    if own_key:
        own[own_key] = "this-runs-google"
    reviewed = {"id": "doc-2", "name": "Other", reviewer_key: "another-google"}

    approved = GoogleDocsShareBlock()._approved_input(
        {"document": own}, {"document": reviewed}
    )

    account = {own_key: "this-runs-google"} if own_key else {}
    assert approved == {"document": {"id": "doc-2", "name": "Other", **account}}


async def test_a_step_without_its_own_picker_account_never_runs_on_the_reviewers():
    """The run's picker carries no account and the approved payload names one:
    the resumed step fails for missing credentials instead of running on that
    one."""
    block = GoogleDocsShareBlock()
    run = AsyncMock()
    setattr(block, "run", run)
    own = {"document": {"id": "doc-1", "name": "Plan"}, "email": "a@example.com"}
    reviewed = {
        "document": {"id": "doc-1", "name": "Plan", "credentials_id": "another"},
        "email": "a@example.com",
    }
    _, _, patches = _pause(
        {"ne-1": _row(ReviewStatus.APPROVED, payload=reviewed, processed=True)}
    )
    with _started(patches):
        with pytest.raises(BlockExecutionError, match="Missing credentials"):
            async for _ in block.execute(
                own,
                **_STEP,
                execution_context=_CTX,
                resumed_from_review=True,
            ):
                pass
    run.assert_not_called()
