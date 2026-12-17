"""Made-up task records, and Jev's and the small model's answers, for the
keeper's tests (no database, no outside call)."""

import asyncio
from datetime import datetime
from typing import Any

from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus

from backend.blocks.typesafe._client import JevCallResult
from backend.copilot.inference.complete import StructuredCompletion
from backend.copilot.inference.context import InferenceUsage, RouteDecision
from backend.copilot.model import ChatMessage, ChatSessionInfo
from backend.copilot.tasks import levels
from backend.copilot.tasks.chat_rows_fixtures import (
    BASE_TIME,
    assistant_row,
    call_row,
    tool_row,
    user_row,
)
from backend.copilot.tasks.facts import RowFacts, TaskFacts
from backend.copilot.tasks.level1_models import Level1Decision
from backend.copilot.tasks.level3 import KeeperWords
from backend.copilot.tasks.packet import PacketLimits
from backend.copilot.tasks.start import ChatRead
from backend.data.expert_task_models import ExpertTask, ExpertTaskStep

# The chat config's defaults, pinned so a local setting never moves a test.
LIMITS = PacketLimits(
    max_bytes=12_000,
    step_window=6,
    message_count=4,
    message_max_chars=600,
    action_max_chars=160,
)


def steps(*pairs: tuple[str, str]) -> list[ExpertTaskStep]:
    """``(name, state)`` pairs as task steps."""
    return [ExpertTaskStep.model_validate({"name": n, "state": s}) for n, s in pairs]


def many_steps(total: int, *, done: int) -> list[ExpertTaskStep]:
    """*total* numbered steps: the first *done* done, the next one in
    progress, the rest to do."""
    return [
        ExpertTaskStep(
            name=f"Step number {n}",
            state="done" if n <= done else "doing" if n == done + 1 else "todo",
        )
        for n in range(1, total + 1)
    ]


def make_task(**changes: Any) -> ExpertTask:
    """A stored task, open and working, with nothing kept yet."""
    created: datetime = BASE_TIME
    base: dict[str, Any] = {
        "id": "task-1",
        "user_id": "user-1",
        "expert_id": None,
        "session_id": "chat-1",
        "from_session_id": None,
        "start_message_id": None,
        "start_sequence": None,
        "origin_ref": "todo-1",
        "title": "Email the venues",
        "status": ExpertTaskStatus.WORKING,
        "origin": ExpertTaskOrigin.TODO_LIST,
        "steps": [],
        "standing": None,
        "waiting_on": None,
        "result": None,
        "next_step": None,
        "last_sequence": 0,
        "skipped_at": None,
        "seen_at": None,
        "finished_at": None,
        "last_turn_at": None,
        "version": 1,
        "created_at": created,
        "updated_at": created,
    }
    return ExpertTask.model_validate(base | changes)


def make_read(rows: list[ChatMessage]) -> ChatRead:
    """A keeper's read of a chat of *rows*, all of them new."""
    session = ChatSessionInfo.model_validate(
        {
            "session_id": "chat-1",
            "user_id": "user-1",
            "usage": [],
            "started_at": BASE_TIME,
            "updated_at": BASE_TIME,
        }
    )
    last = max((row.sequence or 0 for row in rows), default=0)
    return ChatRead(session=session, rows=rows, fresh_from=0, last_sequence=last)


def make_facts(**changes: Any) -> TaskFacts:
    """Facts for a working task whose turn completed with something new."""
    rows = changes.pop("rows", {})
    base: dict[str, Any] = {
        "outcome": "completed",
        "paused": False,
        "archived": False,
        "question_open": False,
        "waiting_approvals": 0,
        "scheduled": False,
        "status": ExpertTaskStatus.WORKING,
        "steps": steps(("Find the venues", "doing"), ("Email them", "todo")),
        "result": None,
        "waiting_on": None,
        "rows": RowFacts.model_validate({"fresh": True} | rows),
    }
    return TaskFacts.model_validate(base | changes)


def make_decision(**changes: Any) -> Level1Decision:
    """Level 1's answer for a working task with two steps."""
    base: dict[str, Any] = {
        "status": ExpertTaskStatus.WORKING,
        "reason": "working",
        "steps": steps(("Find the venues", "doing"), ("Email them", "todo")),
    }
    return Level1Decision.model_validate(base | changes)


def choice(answer: str, probability: float) -> dict[str, Any]:
    """A Jev Choice answer; its confidence is low, as Jev's often is."""
    return {
        "type": "choice",
        "choice": answer,
        "probabilities": {answer: probability},
        "confidence": 0.2,
    }


def jev_result(answers: dict[str, Any], **changes: Any) -> JevCallResult:
    base: dict[str, Any] = {
        "answers": answers,
        "request": "{}",
        "response": "{}",
        "latency_ms": 300.0,
        "input_tokens": 900,
        "output_tokens": 12,
        "request_id": "req-1",
        "truncated": False,
        "truncation_note": "",
    }
    return JevCallResult.model_validate(base | changes)


AUX_ROUTE = RouteDecision(
    engine="provider_sync",
    auth_provider="platform",
    provider="open_router",
    model="aux-model",
    payer="platform_allowance",
    execution_path="sync_baseline",
    cost_log_provider="open_router",
    reason="test",
)
USAGE = InferenceUsage(
    model="aux-model", input_tokens=900, output_tokens=40, payer="platform_allowance"
)
# Lines that repeat a claim of being done in words a phrase filter lets
# through; none may reach an open task's record.
DONE_CLAIMS = (
    "Following up after booking your flights",
    "Waiting for replies to the three venue emails",
    "Finishing up with all three emails out",
    "Sending: 3 of 3 out",
    "Awaiting your next request",
    "Finalizing: all three emails out",
    "Booking confirmation number ABC123",
)


def words_reply(**words: str) -> StructuredCompletion[KeeperWords]:
    """The small model's answer, as ``structured_complete`` parses it: a
    field the answer has and ``KeeperWords`` does not is dropped."""
    value = KeeperWords.model_validate(words)
    return StructuredCompletion[KeeperWords](value=value, usage=USAGE)


def emails_sent_read() -> ChatRead:
    """A turn that sent the emails the customer asked for."""
    return make_read(
        [
            user_row(1, "Email the three venues about the 12th"),
            call_row(2, "send-1", "send_email", {}),
            tool_row(3, "send-1", {"type": "email_sent", "message": "Sent to 3"}),
            assistant_row(4, "All three are sent."),
        ]
    )


def levels_run(**changes: Any) -> levels.LevelsRun:
    """A keeper run's shared part for the levels: the emails-sent turn, a
    minute left (call it inside a test), and no task in focus."""
    base: dict[str, Any] = {
        "turn_id": "turn-1",
        "read": emails_sent_read(),
        "deadline": asyncio.get_running_loop().time() + 60,
    }
    return levels.LevelsRun.model_validate(base | changes)


async def run_levels_on(
    *,
    task: ExpertTask | None = None,
    decision: Level1Decision | None = None,
    facts: TaskFacts | None = None,
    focus: str | None = None,
    deadline: float | None = None,
    unattended: bool = False,
) -> levels.LevelsResult:
    """Levels 2 and 3 after a turn that moved a two-step task on a step;
    *unattended* when nobody watched the turn (a schedule fired it)."""
    task = task or make_task(
        steps=steps(("Find the venues", "doing"), ("Email them", "todo")),
        last_sequence=1,
        last_turn_at=BASE_TIME,
    )
    moved = steps(("Find the venues", "done"), ("Email them", "doing"))
    run = levels_run(focus=focus, unattended=unattended)
    if deadline is not None:
        run = run.model_copy(update={"deadline": deadline})
    return await levels.run_levels(
        run, task, facts or make_facts(), decision or make_decision(steps=moved)
    )
