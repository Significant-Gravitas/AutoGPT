"""What a chat asks of the person, saved the way the gate and the tools save
it, for tests of the keeper and Otto's task email against the real database:
an approval card waiting in the review table, a question or a credential
request left open on the chat, a turn ending, and what the email then tells.
"""

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from prisma.enums import ReviewStatus
from prisma.models import ChatSession, PendingHumanReview

from backend.copilot.model import ChatMessage
from backend.copilot.tasks.chat_rows_fixtures import (
    BASE_TIME,
    TURN_ENDED,
    at,
    call_row,
    held_result,
    save_rows,
    tool_row,
    user_row,
)
from backend.copilot.tasks.keeper import TurnEnd, keep_tasks_after_turn
from backend.copilot.tasks.signals import APPROVAL_TYPE, QUESTION_TYPE
from backend.copilot.tools.models import ResponseType
from backend.data import expert_task_emails
from backend.data.expert_task_email_fixtures import QUIET, window
from backend.util.json import SafeJson


def review_id(chat_id: str, call_id: str) -> str:
    return f"{chat_id}:{call_id}"


async def card(
    user_id: str, chat_id: str, sequence: int, call_id: str
) -> list[ChatMessage]:
    """An approval card the gate parked for a call, waiting for an answer."""
    review = review_id(chat_id, call_id)
    await PendingHumanReview.prisma().create(
        data={
            "nodeExecId": review,
            "userId": user_id,
            "chatSessionId": chat_id,
            "payload": SafeJson({"tool": "send_email", "tool_call_id": call_id}),
        }
    )
    return [
        call_row(sequence, call_id, "send_email", {}),
        tool_row(
            sequence + 1,
            call_id,
            {"type": APPROVAL_TYPE, "tool_name": "send_email", "review_id": review},
        ),
    ]


async def approve(chat_id: str, sequence: int, call_id: str) -> ChatMessage:
    """The person approves the card; its result reaches the chat."""
    await approve_in_table(chat_id, call_id)
    return held_result(
        sequence,
        review_id=review_id(chat_id, call_id),
        tool_call_id=call_id,
        outcome="approved",
        succeeded=True,
    )


async def approve_in_table(chat_id: str, call_id: str) -> None:
    """The person approves the card in the review table; its result is held
    back from the chat for now (as while a question is open)."""
    await PendingHumanReview.prisma().update(
        where={"nodeExecId": review_id(chat_id, call_id)},
        data={"status": ReviewStatus.APPROVED},
    )


async def question(chat_id: str, sequence: int, call_id: str) -> list[ChatMessage]:
    """A question the Expert asked, left open on the chat."""
    await _leave_open(chat_id, sequence, f"Question {call_id}?")
    return [
        call_row(sequence, call_id, "ask_question", {}),
        tool_row(sequence + 1, call_id, {"type": QUESTION_TYPE, "message": "?"}),
    ]


async def grant_request(chat_id: str, sequence: int, call_id: str) -> list[ChatMessage]:
    """The Expert asked the owner for a credential, left open on the chat as
    its question."""
    await _leave_open(chat_id, sequence, "Grant me the calendar credential.")
    return [
        call_row(sequence, call_id, "request_credential_grant", {}),
        tool_row(
            sequence + 1,
            call_id,
            {"type": ResponseType.CREDENTIAL_GRANT_REQUESTED.value, "message": "?"},
        ),
    ]


async def reply(chat_id: str, sequence: int, text: str) -> ChatMessage:
    """The person writes in the chat, which clears the open question."""
    await ChatSession.prisma().update(
        where={"id": chat_id}, data={"metadata": SafeJson({})}
    )
    return user_row(sequence, text)


async def turn_ends(
    user_id: str,
    chat_id: str,
    turn: int,
    rows: Sequence[ChatMessage],
    *,
    scheduled: bool = False,
) -> None:
    await save_rows(chat_id, rows)
    await keep_tasks_after_turn(
        TurnEnd(
            user_id=user_id,
            session_id=chat_id,
            turn_id=f"turn-{turn}",
            started_at=BASE_TIME,
            ended_at=TURN_ENDED,
            outcome="completed",
            scheduled=scheduled,
        )
    )


async def emailed(user_id: str) -> list[str | None]:
    """What Otto's email tells once the newest ask has been quiet: what each
    task it names waits on."""
    now = datetime.now(UTC) + QUIET + timedelta(minutes=1)
    due = await expert_task_emails.list_due_task_emails(user_id, window(now))
    told = await expert_task_emails.record_task_emails_sent(
        user_id, [d.sent() for d in due], window(now)
    )
    return [task.waiting_on for task in told]


async def _leave_open(chat_id: str, sequence: int, text: str) -> None:
    await ChatSession.prisma().update(
        where={"id": chat_id},
        data={
            "metadata": SafeJson(
                {
                    "pending_question": {
                        "text": text,
                        "asked_at": at(sequence).isoformat(),
                    }
                }
            )
        },
    )
