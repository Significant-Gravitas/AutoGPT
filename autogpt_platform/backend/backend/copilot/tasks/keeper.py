"""The task keeper: after every turn, keep the chat's task records true.

Runs once per executor turn, after the turn has left the executor
(``executor/processor.py`` registers it through ``after_turn``). It reads the
chat's saved rows, never writes one, and never starts a turn, so the chat
cannot change or compact because of it. Each run:

1. reads the rows after the chat's reading point up to the end of its own
   turn (at most ``_MAX_ROWS``; a later turn's rows are left to that turn's
   run). With no task yet only this turn's rows may start one, so it reads a
   short tail and pages back only to where the turn started;
2. starts a task, or ties a signal to the open one (``start.py``);
3. for each open task: level 1 (saved facts), then the level 2 and 3 seams,
   then one write with a version check. A write that loses re-reads once; if
   a newer run has read further, its state stands.

It never raises and never blocks a turn: tasks off returns before any task
query, anything that fails is logged, and the whole run gives up at
``task_keeper_timeout_s``. A missed run is picked up by the next one.
"""

import asyncio
import logging
from datetime import UTC, datetime

from pydantic import BaseModel

from backend.copilot.config import ChatConfig
from backend.copilot.model import ChatMessage, ChatSessionInfo
from backend.copilot.tasks.approvals import park_context
from backend.copilot.tasks.facts import TaskFacts, TurnOutcome, gather_facts
from backend.copilot.tasks.gating import tasks_enabled
from backend.copilot.tasks.level1 import (
    Level1Decision,
    derive,
    link_states,
    task_changes,
)
from backend.copilot.tasks.start import ChatRead, open_chat_tasks
from backend.data.db_accessors import chat_db, expert_tasks_db, review_db
from backend.data.expert_task_models import ExpertTask

logger = logging.getLogger(__name__)
config = ChatConfig()

# One run reads at most this many rows, newest first past the reading point.
_MAX_ROWS = 300
# With no task, a run reads the chat's end this many rows at a time.
_TAIL_ROWS = 40


class TurnEnd(BaseModel):
    """How a turn ended, as the processor knows it."""

    user_id: str
    session_id: str
    turn_id: str
    started_at: datetime
    ended_at: datetime
    """When the turn ended: rows saved later belong to a newer turn."""
    outcome: TurnOutcome
    error_message: str | None = None
    error_code: str | None = None
    paused: bool = False
    """The turn stopped on purpose at a budget or step limit."""
    scheduled: bool = False
    """A schedule fired the turn."""


async def keep_tasks_after_turn(turn: TurnEnd) -> None:
    """Bring the chat's task records up to date after *turn*. Never raises."""
    try:
        async with asyncio.timeout(config.task_keeper_timeout_s):
            if not await tasks_enabled(turn.user_id):
                return
            await _keep(turn)
    except TimeoutError:
        logger.warning(
            f"Task keeper gave up after {config.task_keeper_timeout_s}s "
            f"(turn {turn.turn_id[:8]}); the next turn picks it up"
        )
    except (Exception, asyncio.CancelledError):
        logger.exception(f"Task keeper failed (turn {turn.turn_id[:8]})")


async def read_chat(
    turn: TurnEnd, *, watermark: int, has_task: bool
) -> ChatRead | None:
    """The rows this run reads, up to *turn*'s end: those after *watermark*
    when the chat has a task, else this turn's. None when the chat is gone or
    not the user's."""
    saved = await (_rows_after(turn, watermark) if has_task else _turn_rows(turn))
    if saved is None:
        return None
    session, all_rows = saved
    rows = [row for row in all_rows if _at_or_before(row, turn.ended_at)]
    last = max((row.sequence or 0 for row in rows), default=watermark)
    fresh_from = watermark + 1
    if not has_task:
        fresh_from = next(
            (row.sequence or 0 for row in rows if _at_or_after(row, turn.started_at)),
            last + 1,
        )
    return ChatRead(
        session=session, rows=rows, fresh_from=fresh_from, last_sequence=last
    )


async def keep_task(
    turn: TurnEnd, read: ChatRead, task: ExpertTask, *, waiting_review_ids: set[str]
) -> None:
    """Decide *task* from the facts and write it once, version-checked; on a
    lost write re-read it and try once more, unless a newer run read further."""
    db = expert_tasks_db()
    for _ in range(2):
        if await _decide_and_write(turn, read, task, waiting_review_ids):
            return
        fresher = await db.get_expert_task(task.id, task.user_id)
        if fresher is None or not fresher.is_open:
            return
        if fresher.last_sequence > read.last_sequence:
            return
        task = fresher
    logger.info(f"Task {task.id[:8]}: lost its write twice; leaving it as it is")


async def _keep(turn: TurnEnd) -> None:
    db = expert_tasks_db()
    open_tasks = await db.list_chat_tasks(turn.session_id, turn.user_id, open_only=True)
    watermark = await db.chat_task_watermark(turn.session_id, turn.user_id)
    read = await read_chat(
        turn, watermark=watermark, has_task=bool(open_tasks) or watermark > 0
    )
    if read is None:
        return
    if read.session.archived_at is None:
        parks = await park_context(
            read.fresh_rows,
            user_id=turn.user_id,
            turn_id=turn.turn_id,
            turn_from=_turn_from(read, turn),
        )
        open_tasks = await open_chat_tasks(
            read, open_tasks, turn_id=turn.turn_id, parks=parks
        )
    if not open_tasks:
        return
    waiting = await review_db().get_pending_reviews_for_chat_session(
        turn.session_id, turn.user_id
    )
    waiting_ids = {review.node_exec_id for review in waiting}
    for task in open_tasks:
        await keep_task(turn, read, task, waiting_review_ids=waiting_ids)


async def _decide_and_write(
    turn: TurnEnd, read: ChatRead, task: ExpertTask, waiting_review_ids: set[str]
) -> bool:
    """One decision and one version-checked write. False only when another
    run wrote the task first."""
    facts = await gather_facts(
        read,
        task,
        outcome=turn.outcome,
        paused=turn.paused,
        waiting_review_ids=waiting_review_ids,
    )
    decision = await _with_words(
        task, facts, await _with_jev(task, facts, derive(facts))
    )
    if decision is None:
        return True
    changes, events = task_changes(
        facts,
        decision,
        turn_id=turn.turn_id,
        last_sequence=max(read.last_sequence, task.last_sequence),
        now=datetime.now(UTC),
    )
    written = await expert_tasks_db().update_expert_task(
        task.id,
        task.user_id,
        expected_version=task.version,
        changes=changes,
        events=events,
    )
    if written is None:
        return False
    await _set_link_states(written, decision)
    return True


async def _rows_after(
    turn: TurnEnd, watermark: int
) -> tuple[ChatSessionInfo, list[ChatMessage]] | None:
    page = await chat_db().get_chat_messages_paginated(
        turn.session_id,
        limit=_MAX_ROWS,
        user_id=turn.user_id,
        after_sequence=watermark + 1,
    )
    return None if page is None else (page.session, page.messages)


async def _turn_rows(turn: TurnEnd) -> tuple[ChatSessionInfo, list[ChatMessage]] | None:
    """The chat's end back to where *turn* started: a short tail, then older
    pages only while the oldest row read is still from this turn on."""
    rows: list[ChatMessage] = []
    before: int | None = None
    while True:
        page = await chat_db().get_chat_messages_paginated(
            turn.session_id,
            limit=min(_TAIL_ROWS, _MAX_ROWS - len(rows)),
            user_id=turn.user_id,
            after_sequence=0,
            before_sequence=before,
        )
        if page is None:
            return None
        rows = page.messages + rows
        oldest = page.messages[0] if page.messages else None
        if (
            oldest is None
            or not page.has_more
            or len(rows) >= _MAX_ROWS
            or not _at_or_after(oldest, turn.started_at)
        ):
            return page.session, rows
        before = oldest.sequence or 0


def _turn_from(read: ChatRead, turn: TurnEnd) -> int:
    """The first sequence *turn* saved; rows before it are an earlier turn's."""
    return next(
        (row.sequence or 0 for row in read.rows if _at_or_after(row, turn.started_at)),
        read.last_sequence + 1,
    )


def _at_or_before(row: ChatMessage, moment: datetime) -> bool:
    return row.created_at is None or row.created_at <= moment


def _at_or_after(row: ChatMessage, moment: datetime) -> bool:
    return row.created_at is None or row.created_at >= moment


async def _with_jev(
    task: ExpertTask, facts: TaskFacts, decision: Level1Decision | None
) -> Level1Decision | None:
    """Level 2 seam (Jev's typed answers: did the turn finish the task, which
    window steps are done). Not built yet, so it changes nothing."""
    return decision


async def _with_words(
    task: ExpertTask, facts: TaskFacts, decision: Level1Decision | None
) -> Level1Decision | None:
    """Level 3 seam (a small model's title, standing line and result
    summary). Not built yet, so it changes nothing."""
    return decision


async def _set_link_states(task: ExpertTask, decision: Level1Decision) -> None:
    db = expert_tasks_db()
    for link in link_states(decision):
        await db.update_task_link_state(
            task.id,
            task.user_id,
            kind="approval",
            ref_id=link.review_id,
            tool_call_id=link.tool_call_id,
            state=link.state,
        )
