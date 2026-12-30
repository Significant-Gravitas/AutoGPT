"""An approval card that names no call, saved the way the gate saves an MCP
tool's (``gate_non_registry_tool`` parks it without a call id), for tests of
the keeper, Otto's task email, Home and the chat's alert against the real
database. While it waits, the same call proposed again returns the same card
under the same review id; answered, the card is spent, and the same call
proposed later parks a new card under that id. A task with no steps
finishes once the turn that took its answers ends with nothing open, so a
test of the same task parking the card again starts it with a plan that
keeps a step open (``plan_left_open``)."""

from typing import Any

from prisma.models import PendingHumanReview

from backend.copilot.gate.headline import Headline
from backend.copilot.gate.review import GateReviewPayload, Subject, review_id_for
from backend.copilot.model import ChatMessage
from backend.copilot.tasks.chat_rows_fixtures import (
    call_row,
    held_result,
    todo_call,
    tool_row,
)
from backend.copilot.tasks.signals import APPROVAL_TYPE
from backend.data.tenancy import tenancy_for_new_row
from backend.util.json import SafeJson

TOOL = "post_update"
MONDAY = {"text": "We launch on Monday"}
TUESDAY = {"text": "We launch on Tuesday"}


async def propose(
    user_id: str,
    chat_id: str,
    sequence: int,
    call_id: str,
    args: dict[str, Any] = MONDAY,
) -> list[ChatMessage]:
    """The Expert proposes the MCP call: the gate parks a card naming no call
    the first time, and returns the same waiting card while it waits."""
    review_id = review_id_for(chat_id, user_id, TOOL, args)
    if not await PendingHumanReview.prisma().find_unique(
        where={"nodeExecId": review_id}
    ):
        organization_id, team_id = await tenancy_for_new_row(user_id, None)
        await PendingHumanReview.prisma().create(
            data={
                "organizationId": organization_id,
                "teamId": team_id,
                "nodeExecId": review_id,
                "userId": user_id,
                "chatSessionId": chat_id,
                "payload": SafeJson(_payload(args).model_dump()),
            }
        )
    return [
        call_row(sequence, call_id, TOOL, args),
        tool_row(
            sequence + 1,
            call_id,
            {
                "type": APPROVAL_TYPE,
                "tool_name": TOOL,
                "reason": "This posts in your name.",
                "message": "Waiting for your approval.",
                "session_id": chat_id,
                "review_id": review_id,
            },
        ),
    ]


def plan_left_open(sequence: int) -> list[ChatMessage]:
    """The Expert's to-do list for the launch post, with a step still to do
    after it, so its task stays open past the card's answer."""
    return todo_call(
        sequence,
        "plan-1",
        ("Post the launch", "in_progress"),
        ("Check how it landed", "pending"),
    )


async def approve_and_run(
    user_id: str, chat_id: str, sequence: int, args: dict[str, Any] = MONDAY
) -> ChatMessage:
    """The person approves the card; the call runs and spends it. The answer
    names no call, as the card did."""
    review_id = review_id_for(chat_id, user_id, TOOL, args)
    await PendingHumanReview.prisma().delete(where={"nodeExecId": review_id})
    return held_result(
        sequence,
        review_id=review_id,
        tool_call_id="",
        outcome="approved",
        succeeded=True,
        tool_name=TOOL,
    )


def _payload(args: dict[str, Any]) -> GateReviewPayload:
    return GateReviewPayload(
        tool=TOOL,
        arguments=args,
        tool_call_id="",
        subject=Subject(
            key=f"mcp:example.invalid/mcp::{TOOL}", name=TOOL, effect="send"
        ),
        headline=Headline(ask="Post an update", object=args["text"]),
    )
