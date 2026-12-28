"""What needs the customer on the new Home besides task cards, against the
real database: an approval no task card shows is still there, once."""

import pytest
from prisma.enums import ExpertTaskStatus
from prisma.models import ChatSession, PendingHumanReview

from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, new_task, task_draft
from backend.data.expert_task_models import ExpertTaskLinkDraft
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")
_ASKED = "2026-12-04T08:00:00+00:00"


async def _waiting_card(user_id: str, chat: str, review_id: str) -> None:
    tenancy = await ChatSession.prisma().find_unique(where={"id": chat})
    assert tenancy is not None
    await PendingHumanReview.prisma().create(
        data={
            "nodeExecId": review_id,
            "userId": user_id,
            "organizationId": tenancy.organizationId,
            "teamId": tenancy.teamId,
            "chatSessionId": chat,
            "payload": SafeJson(
                {
                    "tool": "send_email",
                    "tool_call_id": f"call-{review_id}",
                    "headline": {"ask": "Send an email", "object": review_id},
                }
            ),
        }
    )


async def _linked(user_id: str, chat: str, status: ExpertTaskStatus, review_id: str):
    task_id = await new_task(
        task_draft(user_id, chat, origin_ref=f"ref-{review_id}"), status
    )
    await expert_tasks.link_task(
        task_id,
        user_id,
        ExpertTaskLinkDraft(
            kind="approval",
            ref_id=review_id,
            tool_call_id=f"call-{review_id}",
            state="waiting",
            data={"subject_key": "email", "turn": review_id},
        ),
    )
    return task_id


async def test_an_approval_no_task_card_shows_still_needs_you(
    user_id, client_for, tasks_on
):
    free_chat = await new_chat(user_id)
    await _waiting_card(user_id, free_chat, "review-free")
    card_chat = await new_chat(user_id)
    await _waiting_card(user_id, card_chat, "review-on-card")
    on_card = await _linked(
        user_id, card_chat, ExpertTaskStatus.NEEDS_YOU, "review-on-card"
    )
    untracked_chat = await new_chat(user_id)
    await _waiting_card(user_id, untracked_chat, "review-untracked")
    await _linked(
        user_id, untracked_chat, ExpertTaskStatus.CANCELLED, "review-untracked"
    )

    async with client_for(user_id) as client:
        feed = (await client.get("/api/tasks/home")).json()

    assert [card["task"]["id"] for card in feed["cards"]] == [on_card]
    shown = sorted(item["id"] for item in feed["attention"])
    assert shown == ["approval-review-free", "approval-review-untracked"]
    assert feed["idea"] is None


async def test_a_question_on_a_task_card_is_not_asked_twice(
    user_id, client_for, tasks_on
):
    asked = await new_chat(user_id)
    await new_task(task_draft(user_id, asked), ExpertTaskStatus.NEEDS_YOU)
    plain = await new_chat(user_id)
    for chat in (asked, plain):
        await ChatSession.prisma().update(
            where={"id": chat},
            data={
                "metadata": SafeJson(
                    {"pending_question": {"text": "Which list?", "asked_at": _ASKED}}
                )
            },
        )

    async with client_for(user_id) as client:
        feed = (await client.get("/api/tasks/home")).json()

    assert [card["kind"] for card in feed["cards"]] == ["question"]
    assert [item["id"] for item in feed["attention"]] == [f"question-{plain}"]
