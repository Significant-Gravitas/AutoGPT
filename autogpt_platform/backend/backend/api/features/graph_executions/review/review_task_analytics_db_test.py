"""An approval answer's task event through the real review service and
Postgres: only the cards a request answered count, so a stale tab answering
again what another surface already answered sends nothing for those cards."""

from collections.abc import AsyncIterator
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio
from prisma.enums import ReviewStatus
from prisma.models import PendingHumanReview

from backend.api.features.graph_executions.review import service
from backend.api.features.graph_executions.review.model import ReviewItem
from backend.copilot.gate.headline import Headline
from backend.copilot.gate.review import GateReviewPayload, Subject
from backend.data import expert_tasks, human_review
from backend.data.expert_task_fixtures import new_chat, task_draft, task_user
from backend.data.expert_task_models import ExpertTaskLinkDraft
from backend.data.human_review import get_reviews_by_node_exec_ids
from backend.data.tenancy import tenancy_for_new_row
from backend.util.json import SafeJson
from backend.util.task_analytics_fixtures import capture_events, sent, switch_tasks

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture
def capture(monkeypatch: pytest.MonkeyPatch) -> Mock:
    switch_tasks(monkeypatch, on=True)
    monkeypatch.setattr(
        service,
        "finish_step_cards",
        AsyncMock(return_value=SimpleNamespace(answered=[], failed=False)),
    )
    monkeypatch.setattr(service, "wake_for_held_calls", AsyncMock(return_value=True))
    return capture_events(monkeypatch)


async def _cards(user_id: str, origin: str, *names: str) -> list[str]:
    """Approval cards waiting in one chat, all held by one task."""
    chat = await new_chat(user_id)
    task = await expert_tasks.create_expert_task(
        task_draft(user_id, chat, origin_ref=origin)
    )
    organization_id, team_id = await tenancy_for_new_row(user_id, None)
    review_ids = []
    for name in names:
        review_id = f"review-{name}-{task.id[:8]}"
        payload = GateReviewPayload(
            tool="send_email",
            arguments={},
            tool_call_id=f"call-{review_id}",
            subject=Subject(key="gmail:send", name="Gmail", effect="send"),
            headline=Headline(ask="Send an email", object="Invoice"),
        )
        await PendingHumanReview.prisma().create(
            data={
                "organizationId": organization_id,
                "teamId": team_id,
                "nodeExecId": review_id,
                "userId": user_id,
                "chatSessionId": chat,
                "payload": SafeJson(payload.model_dump()),
            }
        )
        await expert_tasks.link_task(
            task.id,
            user_id,
            ExpertTaskLinkDraft(
                kind="approval", ref_id=review_id, tool_call_id=f"call-{review_id}"
            ),
        )
        review_ids.append(review_id)
    return review_ids


async def _answer(user_id: str, surface: str, **answers: bool) -> None:
    await service.process_reviews(
        user_id,
        [ReviewItem(node_exec_id=r, approved=yes) for r, yes in answers.items()],
        surface=surface,
    )


def _answered(capture: Mock) -> list[tuple[str, str, int, int]]:
    return [
        (p["surface"], p["decision"], p["approved"], p["declined"])
        for p in sent(capture, "expert_task_answered")
    ]


async def test_a_stale_tab_counts_only_the_card_it_answered(user_id, capture):
    a, b = await _cards(user_id, "overlap", "a", "b")
    capture.reset_mock()

    await _answer(user_id, "chat", **{a: True})
    await _answer(user_id, "home", **{a: True, b: False})

    assert _answered(capture) == [
        ("chat", "approved", 1, 0),
        ("home", "declined", 0, 1),
    ]


async def test_answering_again_what_another_surface_answered_sends_nothing(
    user_id, capture
):
    a, b = await _cards(user_id, "again", "a", "b")
    capture.reset_mock()

    await _answer(user_id, "home", **{a: True, b: True})
    await _answer(user_id, "chat", **{a: True})
    await _answer(user_id, "home", **{a: True, b: True})

    assert _answered(capture) == [("home", "approved", 2, 0)]


async def test_a_card_answered_after_this_request_read_it_is_not_counted(
    user_id, capture, monkeypatch
):
    """Two answers at once: both read the card waiting, the other writes it
    first, so this one stores nothing for it and counts only its own."""
    a, b = await _cards(user_id, "race", "a", "b")
    both_waiting = await get_reviews_by_node_exec_ids([a, b], user_id)
    await _answer(user_id, "chat", **{a: True})
    capture.reset_mock()
    monkeypatch.setattr(
        service, "get_reviews_by_node_exec_ids", AsyncMock(return_value=both_waiting)
    )

    await _answer(user_id, "home", **{a: True, b: True})

    assert _answered(capture) == [("home", "approved", 1, 0)]


async def test_a_card_written_first_by_an_answer_racing_this_one_is_not_counted(
    user_id, capture, monkeypatch
):
    """The other answer lands between this one's last read and its write:
    this write changes nothing for that card, so it counts only its own."""
    a, b = await _cards(user_id, "photo-finish", "a", "b")
    capture.reset_mock()
    write = human_review._answer_all

    async def other_answer_lands_first(*args, **kwargs):
        await PendingHumanReview.prisma().update(
            where={"nodeExecId": a}, data={"status": ReviewStatus.APPROVED}
        )
        return await write(*args, **kwargs)

    monkeypatch.setattr(human_review, "_answer_all", other_answer_lands_first)

    await _answer(user_id, "home", **{a: True, b: True})

    assert _answered(capture) == [("home", "approved", 1, 0)]
