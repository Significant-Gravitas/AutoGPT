"""The gate's cards for a workflow step's review pause.

Steps no longer pause for a review, so the gate opens no new card. These pin
that a card still waiting from before keeps working: answering it answers its
step's row, and the run says where it waits.
"""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from prisma.enums import ReviewStatus

from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.blocks.discord.bot_blocks import SendDiscordMessageBlock
from backend.copilot.constants import COPILOT_STEP_CARD_PREFIX, step_card_id
from backend.copilot.gate import chat_rules
from backend.copilot.gate import review as review_store
from backend.copilot.gate import workflow
from backend.copilot.gate.chat_rules_test import _Redis
from backend.copilot.gate.subject import block_subject

_WORKFLOW = "backend.copilot.gate.workflow"
_MODEL = "backend.copilot.model"
# The tool name the gate's step cards were opened under.
_STEP_TOOL = "workflow_step"
_BLOCK = SendDiscordMessageBlock()
_INPUTS = {"channel_name": "general", "message_content": "Digest is out"}
_STEP = review_store.WorkflowStep(
    graph_exec_id="run-1",
    node_exec_id="node-exec-1",
    graph_id="graph-1",
    graph_version=1,
    name="Morning digest",
)


@pytest.fixture
def redis():
    store = _Redis()
    with patch.object(chat_rules, "get_redis_async", AsyncMock(return_value=store)):
        yield store


def test_a_step_card_is_a_gate_card_the_run_page_can_find():
    card_id = step_card_id("user-1", "node-exec-1")
    assert card_id.startswith(review_store.node_id_for(_STEP_TOOL))
    assert COPILOT_STEP_CARD_PREFIX == review_store.node_id_for(_STEP_TOOL)
    assert card_id == step_card_id("user-1", "node-exec-1")
    assert card_id != step_card_id("user-2", "node-exec-1")


def _card(status: ReviewStatus) -> PendingHumanReviewModel:
    """A step card as the gate wrote it while steps still paused."""
    payload = review_store.review_payload(
        _STEP_TOOL,
        {"input": _INPUTS},
        block_subject(_BLOCK, _INPUTS, priced=False),
        reason="r",
        reason_kind="subject",
        mode="auto",
        turn=1,
        workflow=_STEP,
    )
    return PendingHumanReviewModel(
        node_exec_id=step_card_id("user-1", _STEP.node_exec_id),
        node_id=COPILOT_STEP_CARD_PREFIX,
        user_id="user-1",
        session_id="chat-1",
        payload=payload,
        instructions="Run Send Discord Message",
        editable=False,
        status=status,
        created_at=datetime.now(UTC),
    )


def test_a_step_card_keeps_the_supervisor_doubt():
    payload = workflow.step_card_payload(
        _BLOCK,
        _INPUTS,
        _STEP,
        workflow.Ruling(
            run=False,
            reason="This sends something outside the platform.",
            reason_kind="supervisor",
            by="supervisor",
            decided_by="jev+llm",
            doubt="risk",
        ),
        mode="auto",
        turn=1,
    )
    assert payload["doubt"] == "risk"


@pytest.fixture
def rows():
    db = SimpleNamespace(
        process_all_reviews_for_execution=AsyncMock(return_value={}),
        delete_review_by_node_exec_id=AsyncMock(return_value=1),
        reopen_review=AsyncMock(return_value=1),
    )
    with (
        patch(f"{_WORKFLOW}.review_db", return_value=db),
        patch.object(review_store, "review_db", return_value=db),
    ):
        yield db


@pytest.mark.parametrize(
    "status, message",
    [
        (ReviewStatus.APPROVED, "Approved in chat"),
        (ReviewStatus.REJECTED, "Declined in chat"),
    ],
)
async def test_an_answered_card_answers_its_steps_row_and_is_consumed(
    rows, redis, status, message
):
    card = _card(status)
    with patch(
        f"{_WORKFLOW}.get_chat_session_metadata",
        AsyncMock(
            return_value=SimpleNamespace(
                expert_id=None, metadata=SimpleNamespace(team_expert=False)
            )
        ),
    ):
        finished = await workflow.finish_step_cards("user-1", [card])
    assert finished.answered == [_STEP] and finished.failed == []
    rows.process_all_reviews_for_execution.assert_awaited_once_with(
        user_id="user-1",
        review_decisions={_STEP.node_exec_id: (status, None, message)},
    )
    rows.delete_review_by_node_exec_id.assert_awaited_once_with(
        card.node_exec_id, "user-1"
    )
    asked = await chat_rules.rule_for("chat-1", f"block:{_BLOCK.id}", "user-1", None)
    assert (asked is not None) is (status == ReviewStatus.REJECTED)


async def test_a_participants_decline_takes_back_their_expert_rule(rows, redis):
    """The chat is found for anyone in it, so the rule is its expert's."""
    key = f"block:{_BLOCK.id}"
    for person in ("user-1", "creator"):
        await chat_rules.set_scoped_rule("expert", person, "frankie", key, "allow")
    chat = SimpleNamespace(
        session_id="chat-1",
        user_id="creator",
        expert_id="frankie",
        is_multiplayer=True,
        metadata=SimpleNamespace(team_expert=False),
    )
    with (
        patch(f"{_MODEL}.chat_db") as chats,
        patch(f"{_MODEL}.chat_participants_db") as participants,
    ):
        chats.return_value.get_chat_session_metadata = AsyncMock(return_value=chat)
        participants.return_value.is_chat_participant = AsyncMock(return_value=True)
        await workflow.finish_step_cards("user-1", [_card(ReviewStatus.REJECTED)])

    async def in_another_chat(person: str) -> str | None:
        hit = await chat_rules.rule_for("chat-2", key, person, "frankie")
        return hit.rule if hit else None

    assert await in_another_chat("user-1") == "ask"
    assert await in_another_chat("creator") == "allow"


@pytest.mark.parametrize(
    "lookup",
    [AsyncMock(side_effect=OSError), AsyncMock(return_value=None)],
    ids=["fails", "finds nothing"],
)
async def test_a_decline_whose_chat_is_unknown_leaves_only_the_experts_rule(
    rows, redis, lookup
):
    """Which Expert the chat is with would be a guess; the team's rule isn't."""
    key = f"block:{_BLOCK.id}"
    for person in ("user-1", "somebody-else"):
        await chat_rules.set_scoped_rule("expert", person, None, key, "allow")
        await chat_rules.set_scoped_rule("team", person, None, key, "allow")
    with patch(f"{_WORKFLOW}.get_chat_session_metadata", lookup):
        finished = await workflow.finish_step_cards(
            "user-1", [_card(ReviewStatus.REJECTED)]
        )
    assert finished.answered == [_STEP]

    async def rule(chat_id: str, person: str, expert: str | None) -> str | None:
        hit = await chat_rules.rule_for(chat_id, key, person, expert)
        return hit.rule if hit else None

    assert await rule("chat-1", "user-1", None) == "ask"
    assert await rule("chat-2", "user-1", None) == "allow"
    assert await rule("chat-2", "user-1", "frankie") == "ask"
    assert await rule("chat-2", "somebody-else", "frankie") == "allow"


async def test_a_step_answered_on_the_run_page_first_keeps_that_answer(rows, redis):
    rows.process_all_reviews_for_execution.side_effect = ValueError("already done")
    card = _card(ReviewStatus.APPROVED)
    finished = await workflow.finish_step_cards("user-1", [card])
    assert finished.answered == [] and finished.failed == []
    rows.delete_review_by_node_exec_id.assert_awaited_once()


async def test_a_step_update_that_fails_keeps_the_card_and_says_so(rows, redis):
    rows.process_all_reviews_for_execution.side_effect = OSError("unavailable")
    card = _card(ReviewStatus.REJECTED)

    finished = await workflow.finish_step_cards("user-1", [card])

    rows.delete_review_by_node_exec_id.assert_not_awaited()
    rows.reopen_review.assert_awaited_once_with(card.node_exec_id, "user-1")
    assert finished.answered == [] and finished.failed == [card.node_exec_id]
    # Nothing was declined yet, so the block keeps no new rule.
    assert (
        await chat_rules.rule_for("chat-1", f"block:{_BLOCK.id}", "user-1", None)
        is None
    )


async def test_a_decline_whose_rule_cannot_be_set_still_answers_its_step(rows, redis):
    card = _card(ReviewStatus.REJECTED)
    with patch(
        f"{_WORKFLOW}.get_chat_session_metadata", AsyncMock(side_effect=OSError)
    ):
        finished = await workflow.finish_step_cards("user-1", [card])
    assert finished.answered == [_STEP]


async def test_a_held_call_card_is_no_step(rows):
    card = _card(ReviewStatus.APPROVED).model_copy(
        update={"node_exec_id": "copilot-node-gate-run_capability:abc"}
    )
    assert (await workflow.finish_step_cards("user-1", [card])).answered == []
    rows.process_all_reviews_for_execution.assert_not_awaited()
    assert workflow.step_rule_keys([card]) == {}
    assert workflow.step_rule_keys([_card(ReviewStatus.APPROVED)]) == {
        step_card_id("user-1", _STEP.node_exec_id): f"block:{_BLOCK.id}"
    }


async def test_a_parked_runs_card_chat_is_read_from_ids_alone():
    # The database client offers only the narrow reads, never the review rows.
    db = Mock(
        spec_set=["get_waiting_review_ids_for_execution", "get_waiting_card_chat"]
    )
    db.get_waiting_review_ids_for_execution = AsyncMock(
        return_value=[_STEP.node_exec_id]
    )
    db.get_waiting_card_chat = AsyncMock(return_value="chat-1")
    with patch(f"{_WORKFLOW}.review_db", return_value=db):
        assert await workflow.card_chat_for_run("user-1", "run-1") == "chat-1"
    db.get_waiting_review_ids_for_execution.assert_awaited_once_with("run-1", "user-1")
    db.get_waiting_card_chat.assert_awaited_once_with(
        [step_card_id("user-1", _STEP.node_exec_id)], "user-1"
    )


@pytest.mark.parametrize(
    "card_chat, says",
    [
        (None, "is awaiting human review"),
        ("chat-1", "is waiting for the user's approval in this chat"),
        ("chat-2", "is waiting for the user's approval in the chat that started it"),
    ],
)
def test_a_parked_run_says_where_it_waits(card_chat, says):
    assert workflow.awaiting_whom(card_chat, "chat-1") == says
