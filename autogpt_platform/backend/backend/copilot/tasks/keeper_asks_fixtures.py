"""What a chat asks of the person, saved the way the gate and the tools save
it, for tests of the keeper and Otto's task email against the real database:
an approval card waiting in the review table and its answer (approved or
declined), a question or a credential request left open on the chat, a
sign-in asked for, a turn ending, a skip on Home, and what the email then
tells. The rows are dated from ``BASE_TIME`` on, so the email's clock runs
after the last of them (``emailed``); ``due_at`` reads the email's clock at
any moment.
"""

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from prisma.enums import ReviewStatus
from prisma.models import ChatSession, ExpertTask, PendingHumanReview

from backend.api.features.tasks.actions import skip_task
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
from backend.data.expert_task_email_fixtures import MAX_WAIT, QUIET, window
from backend.data.expert_task_emails import TaskEmailWindow
from backend.data.tenancy import tenancy_for_new_row
from backend.notifications.task_updates import build_task_update
from backend.util.json import SafeJson


def review_id(chat_id: str, call_id: str) -> str:
    return f"{chat_id}:{call_id}"


async def card(
    user_id: str,
    chat_id: str,
    sequence: int,
    call_id: str,
    *,
    tool: str = "send_email",
) -> list[ChatMessage]:
    """An approval card the gate parked for a call of *tool*, waiting for an
    answer."""
    review = review_id(chat_id, call_id)
    organization_id, team_id = await tenancy_for_new_row(user_id, None)
    await PendingHumanReview.prisma().create(
        data={
            "organizationId": organization_id,
            "teamId": team_id,
            "nodeExecId": review,
            "userId": user_id,
            "chatSessionId": chat_id,
            "payload": SafeJson({"tool": tool, "tool_call_id": call_id}),
        }
    )
    return [
        call_row(sequence, call_id, tool, {}),
        tool_row(
            sequence + 1,
            call_id,
            {"type": APPROVAL_TYPE, "tool_name": tool, "review_id": review},
        ),
    ]


async def approve(
    chat_id: str, sequence: int, call_id: str, *, tool: str = "send_email"
) -> ChatMessage:
    """The person approves the card; its result reaches the chat."""
    await approve_in_table(chat_id, call_id)
    return held_result(
        sequence,
        review_id=review_id(chat_id, call_id),
        tool_call_id=call_id,
        outcome="approved",
        succeeded=True,
        tool_name=tool,
    )


async def decline(
    chat_id: str, sequence: int, call_id: str, *, tool: str = "send_email"
) -> ChatMessage:
    """The person declines the card; its result reaches the chat."""
    await PendingHumanReview.prisma().update(
        where={"nodeExecId": review_id(chat_id, call_id)},
        data={"status": ReviewStatus.REJECTED},
    )
    return held_result(
        sequence,
        review_id=review_id(chat_id, call_id),
        tool_call_id=call_id,
        outcome="rejected",
        tool_name=tool,
    )


async def may_have_run(chat_id: str, sequence: int, call_id: str) -> ChatMessage:
    """The person approves the card; its result reaches the chat, but whether
    the action ran is unknown."""
    await approve_in_table(chat_id, call_id)
    return held_result(
        sequence,
        review_id=review_id(chat_id, call_id),
        tool_call_id=call_id,
        outcome="unknown",
    )


async def approve_in_table(chat_id: str, call_id: str) -> None:
    """The person approves the card in the review table; its result is held
    back from the chat for now (as while a question is open)."""
    await PendingHumanReview.prisma().update(
        where={"nodeExecId": review_id(chat_id, call_id)},
        data={"status": ReviewStatus.APPROVED},
    )


async def question(
    chat_id: str,
    sequence: int,
    call_id: str,
    text: str | None = None,
    *,
    asked_at: datetime | None = None,
) -> list[ChatMessage]:
    """A question the Expert asked, left open on the chat: *text*, or one of
    its own for the call, asked at *asked_at* (else with its rows)."""
    await _leave_open(chat_id, text or f"Question {call_id}?", asked_at or at(sequence))
    return [
        call_row(sequence, call_id, "ask_question", {}),
        tool_row(sequence + 1, call_id, {"type": QUESTION_TYPE, "message": "?"}),
    ]


async def grant_request(chat_id: str, sequence: int, call_id: str) -> list[ChatMessage]:
    """The Expert asked the owner for a credential, left open on the chat as
    its question."""
    await _leave_open(chat_id, "Grant me the calendar credential.", at(sequence))
    return [
        call_row(sequence, call_id, "request_credential_grant", {}),
        tool_row(
            sequence + 1,
            call_id,
            {"type": ResponseType.CREDENTIAL_GRANT_REQUESTED.value, "message": "?"},
        ),
    ]


def sign_in(sequence: int, call_id: str) -> list[ChatMessage]:
    """A tool the Expert called answers that the person has to connect an
    account first."""
    return [
        call_row(sequence, call_id, "read_calendar", {}),
        tool_row(sequence + 1, call_id, {"type": "need_login", "message": "?"}),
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


async def skip(user_id: str, chat_id: str) -> None:
    """The person skips the chat's task on Home."""
    task = await ExpertTask.prisma().find_first_or_raise(where={"sessionId": chat_id})
    await skip_task(user_id, task.id)


async def due_at(user_id: str, now: datetime) -> list[str]:
    """The tasks Otto's email would tell at *now*, by id, recording nothing."""
    due = await expert_task_emails.list_due_task_emails(user_id, window(now))
    return [d.task_id for d in due]


async def emailed(user_id: str) -> list[str | None]:
    """What Otto's email tells once the newest ask has been quiet: what each
    task it names waits on, in the email's words."""
    window = _quiet_window()
    due = await expert_task_emails.list_due_task_emails(user_id, window)
    told = await expert_task_emails.record_task_emails_sent(
        user_id, [d.sent() for d in due], window
    )
    if not told:
        return []
    email = build_task_update(told, base_url="https://example.invalid", max_tasks=9)
    return [task.waiting_on for task in email.tasks]


def _quiet_window() -> TaskEmailWindow:
    """The email's clock a quiet period after the newest saved row and the
    newest card linked, looking back past the first row."""
    now = max(datetime.now(UTC), TURN_ENDED) + QUIET + timedelta(minutes=1)
    return TaskEmailWindow.at(
        now,
        quiet=QUIET,
        max_wait=MAX_WAIT,
        lookback=now - BASE_TIME + timedelta(hours=1),
    )


async def _leave_open(chat_id: str, text: str, asked_at: datetime) -> None:
    question = {"text": text, "asked_at": asked_at.isoformat()}
    await ChatSession.prisma().update(
        where={"id": chat_id},
        data={"metadata": SafeJson({"pending_question": question})},
    )
