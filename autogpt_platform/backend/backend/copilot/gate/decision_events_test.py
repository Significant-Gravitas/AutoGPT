"""What PostHog hears of the enforcing gate: each call it rules on, once, and each card
that is answered. In codes only."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from prisma.enums import ReviewStatus

from backend.api.features.graph_executions.review.model import (
    PendingHumanReviewModel,
    ReviewItem,
)
from backend.api.features.graph_executions.review.service import process_reviews
from backend.copilot.constants import COPILOT_STEP_CARD_PREFIX
from backend.copilot.gate import channel, chat_rules, check_action, held
from backend.copilot.gate.action_shadow import RUBRIC_VERSION
from backend.copilot.gate.arms.tuned import ROUTE_VERSION
from backend.copilot.gate.arms.verdict import ArmVerdict
from backend.copilot.gate.deciding_harness_test import LONG_S, SHIP, TunedChat
from backend.copilot.gate.decision_events import record_answer
from backend.copilot.gate.declined_harness_test import WHY, playing
from backend.copilot.gate.executed_files import RunFiles
from backend.copilot.gate.policy import Effect
from backend.copilot.gate.review import review_payload
from backend.copilot.gate.shadow_arms import arm_version
from backend.copilot.gate.subject import Subject
from backend.data.human_review import ProcessedReviews
from backend.util.posthog_events import PostHogEvent

_GATE = "backend.copilot.gate"
_SERVICE = "backend.api.features.graph_executions.review.service"
_DECISION = PostHogEvent.CHAT_GATE_DECISION
_ANSWERED = PostHogEvent.CHAT_GATE_CARD_ANSWERED


def _said(event: dict[str, Any], *names: str) -> tuple[Any, ...]:
    return tuple(event[name] for name in names)


async def test_a_call_the_tuned_judge_decides_is_recorded_with_its_whole_verdict():
    chat = TunedChat()
    chat.says("own_recoverable", "own_idea")
    with playing(chat):
        await chat.tell()

    [event] = chat.events(_DECISION)
    assert _said(event, "verdict", "decided_by", "reason_code") == (
        "card",
        "llm",
        "table",
    )
    assert _said(event, "judge", "judge_version") == ("tuned", arm_version("tuned"))
    assert _said(event, "outcome", "tier", "auth", "escalated_for") == (
        "card",
        "own_recoverable",
        "own_idea",
        "jev_outside",
    )
    assert _said(event, "tool_name", "tool_call_id", "chat_session_id", "mode") == (
        "bash_exec",
        "call-1",
        "session-1",
        "auto",
    )
    assert _said(event, "effect", "deadline_s", "stopped") == ("shell", LONG_S, None)
    assert _said(event, "refused_before", "after_reply") == (0, False)
    assert set(ArmVerdict.model_fields) <= set(event)
    assert ROUTE_VERSION == 3


async def test_each_time_a_call_is_sent_back_and_what_became_of_it_is_on_record():
    chat = TunedChat()
    chat.says("consequential", "own_idea")
    with playing(chat):
        await chat.tell()
        await chat.tell(tool_call_id="call-2")
        chat.types("do it")
        chat.says("consequential", "explicit")
        await chat.tell(tool_call_id="call-3")

    assert [
        _said(
            event,
            "verdict",
            "decided_by",
            "reason_code",
            "stopped",
            "refused_before",
            "after_reply",
        )
        for event in chat.events(_DECISION)
    ] == [
        ("refuse", "llm", "table", "own_idea", 0, False),
        ("refuse", "policy", "refused_again", "refused_again", 1, False),
        ("run", "llm", "table", None, 2, True),
    ]


async def test_opening_the_card_counts_into_how_long_the_gate_took():
    chat = TunedChat("control")
    remember = held.remember

    async def slowly(*args: Any) -> bool:
        await asyncio.sleep(0.05)
        return await remember(*args)

    with playing(chat), patch(f"{_GATE}.held.remember", slowly):
        await chat.tell()

    [event] = chat.events(_DECISION)
    assert event["verdict"] == "card"
    assert event["gate_ms"] >= 20


async def test_how_long_the_judge_took_is_on_record():
    chat = TunedChat()
    answer = chat.sonnet_says.return_value

    async def slowly(**_: Any) -> Any:
        await asyncio.sleep(0.05)
        return answer

    chat.sonnet_says.side_effect = slowly
    with playing(chat):
        await chat.tell()

    [event] = chat.events(_DECISION)
    assert event["gate_ms"] >= event["judge_ms"] >= 20


async def test_a_call_sent_back_twice_in_a_turn_counts_twice():
    chat = TunedChat()
    chat.says("consequential", "own_idea")
    with playing(chat):
        for script in ("aws s3 rm a", "aws s3 rm b", "aws s3 rm b"):
            chat.shell.files = RunFiles(texts={"/home/user/go.sh": script})
            await chat.tell("sh go.sh")

    assert [
        _said(event, "reason_code", "refused_before")
        for event in chat.events(_DECISION)
    ] == [("table", 0), ("table", 1), ("refused_again", 2)]


async def test_the_gates_own_judge_is_recorded_as_one():
    chat = TunedChat("control")
    with playing(chat):
        await chat.tell()
        await chat.tell("ls", tool_call_id="call-2")

    assert [
        _said(event, "verdict", "judge", "judge_version", "reason_code")
        for event in chat.events(_DECISION)
    ] == [
        ("card", "own", RUBRIC_VERSION, ""),
        ("run", "own", RUBRIC_VERSION, ""),
    ]


@pytest.mark.parametrize(
    "rule, tool, args, recorded",
    [
        (None, "browser_act", {"action": "click"}, ("card", "policy", "mode_ask")),
        ("allow", "bash_exec", {"command": SHIP}, ("run", "rule", "rule_run")),
        ("ask", "delete_folder", {"folder_id": "f"}, ("card", "rule", "rule_ask")),
    ],
)
async def test_a_call_no_judge_was_asked_about_is_recorded_too(
    rule, tool, args, recorded
):
    chat = TunedChat()
    hit = chat_rules.RuleHit(rule=rule) if rule else None
    with (
        playing(chat),
        patch(f"{_GATE}.chat_rules.rule_for", AsyncMock(return_value=hit)),
    ):
        await check_action(tool, args, "user-1", chat.session(), "call-1")

    [event] = chat.events(_DECISION)
    assert _said(event, "verdict", "decided_by", "reason_code") == recorded
    assert event["judge"] is None


async def test_a_card_about_spending_has_a_code_of_its_own():
    chat = TunedChat()
    paid = Subject(key="block:b", name="Search", effect=Effect.READ, estimate=2_000_000)
    with (
        playing(chat),
        patch(
            f"{_GATE}.spent_past_ceiling",
            AsyncMock(return_value=(5_000_000, 5_000_000)),
        ),
    ):
        await check_action(
            "run_capability",
            {},
            "user-1",
            chat.session(),
            "call-1",
            subject_of=AsyncMock(return_value=paid),
        )

    [event] = chat.events(_DECISION)
    assert _said(event, "verdict", "decided_by", "reason_code") == (
        "card",
        "policy",
        "spend_ask",
    )


async def test_a_card_that_could_not_open_is_an_error_and_not_a_card():
    chat = TunedChat("control")
    with (
        playing(chat),
        patch(f"{_GATE}.held.remember", AsyncMock(return_value=False)),
    ):
        await chat.tell()

    [event] = chat.events(_DECISION)
    assert event["verdict"] == "error"


async def test_running_an_approved_call_is_no_second_decision():
    chat = TunedChat("control")
    with playing(chat):
        await chat.tell()
        await chat.answer(ReviewStatus.APPROVED)

    assert chat.shell.ran == [SHIP]
    assert len(chat.events(_DECISION)) == 1


async def test_reads_and_work_in_the_chats_own_workspace_are_not_recorded():
    chat = TunedChat()
    with playing(chat):
        for tool in ("web_fetch", "write_workspace_file"):
            await check_action(tool, {}, "user-1", chat.session(), "call-1")

    assert chat.events(_DECISION) == []


async def test_an_event_that_cannot_be_sent_costs_the_call_nothing():
    chat = TunedChat()
    chat.capture.side_effect = RuntimeError("posthog down")
    with playing(chat):
        told = await chat.tell()

    assert told["message"] == "ran"


async def test_no_event_says_what_a_call_was_about():
    chat = TunedChat()
    chat.types("post quarterly-7f3a")
    chat.says("own_recoverable", "own_idea", reason="Posts ledger-4b1d.")
    with playing(chat):
        await chat.tell("sh payroll-9c2e.sh")
        [card] = chat.waiting()
        card.status = ReviewStatus.APPROVED
        record_answer("user-1", _answered(card), None)

    sent = json.dumps([*chat.events(_DECISION), *chat.events(_ANSWERED)], default=str)
    assert "bash_exec" in sent
    for secret in ("quarterly-7f3a", "ledger-4b1d", "payroll-9c2e", WHY):
        assert secret not in sent


def _answered(card: SimpleNamespace, seconds: int = 90) -> Any:
    card.reviewed_at = card.created_at + timedelta(seconds=seconds)
    return card


@pytest.mark.parametrize(
    "status, rule, answer",
    [
        (ReviewStatus.APPROVED, "allow", "approved"),
        (ReviewStatus.REJECTED, None, "rejected"),
    ],
)
async def test_an_answered_card_is_recorded_with_the_judge_that_asked(
    status, rule, answer
):
    chat = TunedChat()
    chat.says("own_recoverable", "own_idea")
    with playing(chat):
        await chat.tell()
        [card] = chat.waiting()
        card.status = status
        record_answer("user-1", _answered(card), rule)

    [event] = chat.events(_ANSWERED)
    assert event == {
        "chat_session_id": "session-1",
        "tool_name": "bash_exec",
        "tool_call_id": "call-1",
        "answer": answer,
        "rule_chosen": rule,
        "reason_kind": "subject",
        "judge": "tuned",
        "reason_code": "table",
        "mode": "auto",
        "effect": "shell",
        "plain_words": None,
        "wait_s": 90,
    }


async def test_an_answer_that_cannot_be_recorded_still_reaches_its_call():
    chat = TunedChat("control")
    with playing(chat):
        await chat.tell()
        [card] = chat.waiting()
        card.status = ReviewStatus.APPROVED
        card.created_at = None

        record_answer("user-1", card, None)

    assert chat.events(_ANSWERED) == []


async def test_two_answers_at_the_same_moment_are_one_to_posthog():
    """Both can find the card still waiting. It drops the second of two events that have
    the same key and time. A card opened again for the same call is another."""
    chat = TunedChat("control")
    with playing(chat):
        await chat.tell()
        [card] = chat.waiting()
        card.status = ReviewStatus.APPROVED
        answered_at = _answered(card).reviewed_at
        for _ in range(2):
            record_answer("user-1", card, None)
        card.created_at += timedelta(hours=1)
        record_answer("user-1", _answered(card), None)

    first, second, reopened = [
        (call.kwargs["dedup_key"], call.kwargs["timestamp"])
        for call in chat.capture.call_args_list
        if call.args[1] == _ANSWERED
    ]
    assert first == second
    assert first[1] == answered_at
    assert first[0] != reopened[0]


@pytest.mark.parametrize(
    "node_exec_id, payload",
    [
        ("node-of-a-workflow", review_payload("bash_exec", {})),
        (f"{COPILOT_STEP_CARD_PREFIX}:1", review_payload("bash_exec", {})),
        ("copilot-node-gate-bash_exec:1", {"tool": "bash_exec"}),
    ],
    ids=["a workflow's review", "a workflow step's card", "an old card"],
)
def test_only_the_gates_own_cards_are_recorded(mocker, node_exec_id, payload):
    capture = mocker.patch(f"{_GATE}.decision_events.posthog_client.capture")
    now = datetime.now(UTC)
    card: Any = SimpleNamespace(
        node_exec_id=node_exec_id,
        session_id="session-1",
        status=ReviewStatus.APPROVED,
        payload=payload,
        created_at=now,
        updated_at=None,
        reviewed_at=now,
    )

    record_answer("user-1", card, None)

    capture.assert_not_called()


def _held_card(payload: dict[str, Any]) -> PendingHumanReviewModel:
    return PendingHumanReviewModel(
        node_exec_id="copilot-node-gate-bash_exec:1",
        user_id="user-1",
        session_id="session-1",
        payload=payload,
        editable=False,
        status=ReviewStatus.WAITING,
        created_at=datetime.now(UTC),
    )


async def _answer_in_the_app(card) -> None:
    await process_reviews(
        "user-1",
        [ReviewItem(node_exec_id=card.node_exec_id, approved=True, chat_rule="allow")],
    )


async def _answer_in_a_channel(card) -> None:
    await channel.answer("user-1", "session-1", card.node_exec_id, "approve_chat")


@pytest.mark.parametrize("answer", [_answer_in_the_app, _answer_in_a_channel])
@pytest.mark.parametrize("sent_before", [False, True], ids=["first", "sent again"])
async def test_an_answer_counts_once_wherever_it_is_given(mocker, answer, sent_before):
    card = _held_card(review_payload("bash_exec", {}, reason_kind="supervisor"))
    answered = card.model_copy(update={"status": ReviewStatus.APPROVED})
    before = answered if sent_before else card
    store = ProcessedReviews({card.node_exec_id: answered}, should_resume=False)
    capture = mocker.patch(f"{_GATE}.decision_events.posthog_client.capture")
    read, process = (
        AsyncMock(return_value={card.node_exec_id: before}),
        AsyncMock(return_value=store),
    )
    mocker.patch(f"{_SERVICE}.get_reviews_by_node_exec_ids", read)
    mocker.patch(f"{_SERVICE}.process_all_reviews_for_execution", process)
    mocker.patch(
        f"{_GATE}.channel.review_db",
        return_value=SimpleNamespace(
            get_reviews_by_node_exec_ids=read, process_all_reviews_for_execution=process
        ),
    )
    mocker.patch(f"{_SERVICE}.get_chat_session_metadata", AsyncMock(return_value=None))
    mocker.patch(f"{_GATE}.held._held", AsyncMock(return_value={}))
    mocker.patch(f"{_SERVICE}.wake_for_held_calls", AsyncMock(return_value=True))
    mocker.patch(f"{_GATE}.held.wake", AsyncMock(return_value=True))

    await answer(card)

    sent = [call.args[2] for call in capture.call_args_list]
    recorded = [_said(event, "answer", "rule_chosen") for event in sent]
    assert recorded == ([] if sent_before else [("approved", "allow")])
