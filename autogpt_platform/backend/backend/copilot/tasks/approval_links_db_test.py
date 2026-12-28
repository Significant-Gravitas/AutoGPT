"""The keeper ties each approval card a turn parked to the chat's task, with
what Home groups it by (against the real Postgres)."""

from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from prisma.enums import ReviewStatus
from prisma.models import PendingHumanReview

from backend.copilot.gate.headline import Headline
from backend.copilot.gate.review import HELD_GENERATION, GateReviewPayload, Subject
from backend.copilot.tasks import keeper
from backend.copilot.tasks.approvals import approval_group_key
from backend.copilot.tasks.chat_rows_fixtures import (
    at,
    call_row,
    save_rows,
    tool_row,
    user_row,
)
from backend.copilot.tasks.keeper import keep_tasks_after_turn
from backend.copilot.tasks.keeper_db_test import _ended, _turn
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, task_user
from backend.data.tenancy import tenancy_for_new_row
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker):
    mocker.patch.object(keeper, "tasks_enabled", return_value=True)


async def _park(user_id: str, chat_id: str, sequence: int, name: str) -> list:
    """A card the gate parked for ``send_email``, and the rows that asked."""
    review_id, call_id = f"review-{name}", f"call-{name}"
    payload = GateReviewPayload(
        tool="send_email",
        arguments={"subject": name},
        tool_call_id=call_id,
        subject=Subject(key="gmail:send", name="Gmail", effect="send"),
        headline=Headline(ask="Send an email", object=name),
    ).model_dump() | {HELD_GENERATION: f"gen-{name}"}
    organization_id, team_id = await tenancy_for_new_row(user_id, None)
    await PendingHumanReview.prisma().create(
        data={
            "organizationId": organization_id,
            "teamId": team_id,
            "nodeExecId": review_id,
            "userId": user_id,
            "chatSessionId": chat_id,
            "payload": SafeJson(payload),
            "status": ReviewStatus.WAITING,
        }
    )
    return [
        call_row(sequence, call_id, "send_email", {"subject": name}),
        tool_row(
            sequence + 1,
            call_id,
            {
                "type": "approval_required",
                "tool_name": "send_email",
                "review_id": review_id,
                "ask": "Send an email",
                "object": name,
            },
        ),
    ]


async def test_a_new_approval_in_a_later_turn_never_joins_an_older_group(user_id):
    chat_id = await new_chat(user_id)
    await save_rows(
        chat_id,
        [
            user_row(0, "Send the invoices"),
            *await _park(user_id, chat_id, 1, "Invoice 1"),
            *await _park(user_id, chat_id, 3, "Invoice 2"),
        ],
    )
    await keep_tasks_after_turn(_turn(user_id, chat_id, ended_at=_ended(4)))
    await save_rows(
        chat_id,
        [
            user_row(5, "And the late one"),
            *await _park(user_id, chat_id, 6, "Invoice 3"),
        ],
    )
    await keep_tasks_after_turn(
        _turn(user_id, chat_id, turn_id="turn-2", started_at=at(5))
    )

    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    links = {
        link.ref_id: link
        for link in await expert_tasks.list_task_links(task.id, user_id)
    }
    groups = {ref: approval_group_key(task.id, link) for ref, link in links.items()}
    assert groups["review-Invoice 1"] == groups["review-Invoice 2"]
    assert groups["review-Invoice 3"] != groups["review-Invoice 1"]
    assert links["review-Invoice 1"].data == {
        "tool": "send_email",
        "headline": "Send an email “Invoice 1”",
        "subject_key": "gmail:send",
        "generation": "gen-Invoice 1",
        "turn": "turn-1",
        "sequence": 1,
    }
    assert links["review-Invoice 3"].data["turn"] == "turn-2"
    assert task.waiting_on == "Your OK on 3 actions"
