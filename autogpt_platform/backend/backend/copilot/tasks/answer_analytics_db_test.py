"""An approval answer's task event, with where it was given, against the
real Postgres: one per task per request, the same key on a retry, nothing for
a card no task holds, and nothing read with tasks off."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio

from backend.copilot.gate.headline import Headline
from backend.copilot.gate.review import GateReviewPayload, Subject
from backend.copilot.tasks import answer_analytics
from backend.copilot.tasks.answer_analytics import track_review_answers
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, task_draft, task_user
from backend.data.expert_task_models import ExpertTask, ExpertTaskLinkDraft
from backend.util import task_analytics
from backend.util.task_analytics_fixtures import (
    capture_events,
    sent,
    switch_tasks,
    task_events,
)

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture
def capture(monkeypatch: pytest.MonkeyPatch) -> Mock:
    switch_tasks(monkeypatch, on=True)
    return capture_events(monkeypatch)


def _payload(call_id: str) -> dict[str, Any]:
    return GateReviewPayload(
        tool="send_email",
        arguments={},
        tool_call_id=call_id,
        subject=Subject(key="gmail:send", name="Gmail", effect="send"),
        headline=Headline(ask="Send an email", object="Invoice"),
    ).model_dump()


async def _task_holding(user_id: str, *names: str) -> ExpertTask:
    chat = await new_chat(user_id)
    task = await expert_tasks.create_expert_task(
        task_draft(user_id, chat, origin_ref=f"call-{names[0]}")
    )
    for name in names:
        await expert_tasks.link_task(
            task.id,
            user_id,
            ExpertTaskLinkDraft(
                kind="approval", ref_id=f"review-{name}", tool_call_id=f"call-{name}"
            ),
        )
    return task


def _cards(*names: str) -> dict[str, Any]:
    return {f"review-{name}": _payload(f"call-{name}") for name in names}


async def _link_mcp_card(
    user_id: str, review_id: str, chat_call: str, state: str = "waiting"
) -> ExpertTask:
    """A task holding an MCP tool's card: the card names no call, and the
    keeper links it under the chat's call id."""
    chat = await new_chat(user_id)
    task = await expert_tasks.create_expert_task(
        task_draft(user_id, chat, origin_ref=chat_call)
    )
    await expert_tasks.link_task(
        task.id,
        user_id,
        ExpertTaskLinkDraft(
            kind="approval", ref_id=review_id, tool_call_id=chat_call, state=state
        ),
    )
    return task


async def test_an_mcp_cards_answer_counts_for_the_task_holding_it(user_id, capture):
    parked_at = datetime.now(UTC)
    task = await _link_mcp_card(user_id, "review-mcp", "toolu_chat_1")
    capture.reset_mock()

    await track_review_answers(
        user_id,
        surface="home",
        payloads={"review-mcp": _payload("")},
        approved={"review-mcp": True},
        parked_at={"review-mcp": parked_at},
    )

    [answered] = sent(capture, "expert_task_answered")
    assert (answered["task_id"], answered["surface"]) == (task.id, "home")


async def test_an_mcp_card_parked_again_counts_only_the_task_holding_it_now(
    user_id, capture
):
    """Its review id was parked before: one task answered that park, and
    another's link, still waiting, was made before this park (the keeper's
    write was lost). The card is the one Home shows, on the task that linked
    it since it was parked."""
    await _link_mcp_card(user_id, "review-again", "toolu_old_1", state="approved")
    await _link_mcp_card(user_id, "review-again", "toolu_old_2")
    parked_at = datetime.now(UTC)
    holder = await _link_mcp_card(user_id, "review-again", "toolu_new")
    capture.reset_mock()

    await track_review_answers(
        user_id,
        surface="chat",
        payloads={"review-again": _payload("")},
        approved={"review-again": False},
        parked_at={"review-again": parked_at},
    )

    [answered] = sent(capture, "expert_task_answered")
    assert (answered["task_id"], answered["decision"]) == (holder.id, "declined")


async def test_a_grouped_answer_from_home_is_one_answer(user_id, capture):
    task = await _task_holding(user_id, "a", "b", "c")
    capture.reset_mock()
    approved = {"review-a": True, "review-b": True, "review-c": False}

    await track_review_answers(
        user_id, surface="home", payloads=_cards("a", "b", "c"), approved=approved
    )
    await track_review_answers(
        user_id, surface="home", payloads=_cards("a", "b", "c"), approved=approved
    )

    first, retried = sent(capture, "expert_task_answered")
    assert first["task_id"] == task.id
    assert (first["answer_kind"], first["surface"]) == ("approval", "home")
    assert (first["decision"], first["approved"], first["declined"]) == ("mixed", 2, 1)
    assert first["$insert_id"] == retried["$insert_id"]


async def test_each_task_answered_in_one_request_is_its_own_answer(user_id, capture):
    one = await _task_holding(user_id, "d")
    two = await _task_holding(user_id, "e")
    capture.reset_mock()

    await track_review_answers(
        user_id,
        surface="chat",
        payloads=_cards("d", "e"),
        approved={"review-d": True, "review-e": False},
    )

    answers = {
        p["task_id"]: p["decision"] for p in sent(capture, "expert_task_answered")
    }
    assert answers == {one.id: "approved", two.id: "declined"}


async def test_a_card_no_task_holds_sends_nothing(user_id, capture):
    await track_review_answers(
        user_id,
        surface="chat",
        payloads=_cards("loose"),
        approved={"review-loose": True},
    )

    assert task_events(capture) == []


async def test_a_card_that_is_not_the_gates_sends_nothing(user_id, capture):
    await _task_holding(user_id, "f")
    capture.reset_mock()

    await track_review_answers(
        user_id,
        surface="chat",
        payloads={"review-f": {"data": "a workflow step's own review"}},
        approved={"review-f": True},
    )

    assert task_events(capture) == []


@pytest.mark.parametrize("surface", [None, "slack"])
async def test_an_answer_from_anywhere_else_reads_other(user_id, capture, surface):
    await _task_holding(user_id, f"g{surface}")
    capture.reset_mock()

    await track_review_answers(
        user_id,
        surface=surface,
        payloads=_cards(f"g{surface}"),
        approved={f"review-g{surface}": True},
    )

    [answered] = sent(capture, "expert_task_answered")
    assert answered["surface"] == "other"


async def test_an_answer_with_no_gate_card_reads_nothing(user_id, monkeypatch):
    """A graph's own review is no task's card: not even the group is read."""
    group = AsyncMock(return_value="flag")
    monkeypatch.setattr(task_analytics, "tasks_group", group)
    capture = capture_events(monkeypatch)

    await track_review_answers(
        user_id,
        surface="home",
        payloads={"review-graph": {"data": "a graph's own review"}},
        approved={"review-graph": True},
    )

    group.assert_not_awaited()
    assert task_events(capture) == []


async def test_with_tasks_off_no_task_is_read(user_id, monkeypatch):
    switch_tasks(monkeypatch, on=False)
    capture = capture_events(monkeypatch)
    reads = AsyncMock()
    monkeypatch.setattr(
        answer_analytics, "expert_tasks_db", lambda: Mock(find_tasks_by_approvals=reads)
    )

    await track_review_answers(
        user_id, surface="home", payloads=_cards("h"), approved={"review-h": True}
    )

    reads.assert_not_awaited()
    assert task_events(capture) == []


async def test_a_failing_read_never_raises(user_id, capture, monkeypatch):
    broken = AsyncMock(side_effect=ConnectionError("database down"))
    monkeypatch.setattr(
        answer_analytics,
        "expert_tasks_db",
        lambda: Mock(find_tasks_by_approvals=broken),
    )

    await track_review_answers(
        user_id, surface="home", payloads=_cards("i"), approved={"review-i": True}
    )

    assert task_events(capture) == []
