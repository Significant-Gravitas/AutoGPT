"""The task keeper: after every turn, keep the chat's task records true.

Runs once per executor turn, after the turn has left the executor
(``executor/processor.py`` registers it through ``after_turn``). It reads the
chat's saved rows, never writes one, and never starts a turn, so the chat
cannot change or compact because of it. Each run:

1. reads the rows after the lowest point an open task has read to, up to
   the end of its own turn (at most ``_MAX_ROWS``; a later turn's rows are
   left to that turn's run), so a task whose keeping failed last run reads
   its rows again; each task counts only the rows past its own point, and
   signals come only from rows past the chat's reading point. With no task
   yet only this turn's rows may start one, so it reads a short tail and
   pages back only to where the turn started;
2. starts a task, or ties a signal to the open one (``start.py``); a
   completed reply that only saved a file, in a chat with no task, starts a
   task of its own; in a chat left with no open task (Otto's, whose work
   went to a teammate), a repeat the reply offered in text becomes the next
   step of the task it is about (``reply_step.py``);
3. for each open task: level 1 (saved facts), then levels 2 and 3
   (``levels.py``), then one write with a version check
   (``keeper_write.py``). A write that loses re-reads once; if a newer run
   has read further, its state stands;
4. when the turn parked approval cards, brings the chat's awaiting-review
   alert in line now that a task holds them (``approvals.py``);
5. when a schedule's run completed, logs it as delivered on the task tied to
   its routine or follow-up, wherever the run landed (``delivered.py``).

It never raises and never blocks a turn: tasks off returns before any task
query, anything that fails is logged, and the whole run gives up at
``task_keeper_timeout_s``. A missed run is picked up by the next one.

Only the chat's creator's own turns keep tasks, and never in a team's chat
(``whose.py``): a run of a team's routine returns before anything is read,
and any other turn in such a chat as soon as its chat is read.

Levels 2 and 3 never cost level 1's write. They stop
``task_keeper_level1_reserve_s`` before the run's limit, so every open task
gets its level 1 write in the time kept; a write their words make fail is
made again with level 1's part alone; one task that fails, or whose facts
take longer than half that time, never skips the next; and the second try
after a lost write asks no level again.
"""

import asyncio
import logging
from collections.abc import Mapping
from datetime import datetime

from pydantic import BaseModel

from backend.copilot.config import ChatConfig
from backend.copilot.model import ChatMessage, ChatSessionInfo
from backend.copilot.onboarding_interview import is_onboarding_interview
from backend.copilot.tasks.approvals import park_context, settle_review_alert
from backend.copilot.tasks.delivered import log_delivered
from backend.copilot.tasks.facts import TaskFacts, TurnOutcome, gather_facts
from backend.copilot.tasks.gating import tasks_enabled
from backend.copilot.tasks.keeper_write import (
    Attempt,
    set_link_states,
    write_attempt,
)
from backend.copilot.tasks.level1 import derive
from backend.copilot.tasks.levels import (
    LevelsResult,
    LevelsRun,
    focus_task,
    run_levels,
)
from backend.copilot.tasks.reply_step import offer_from_reply
from backend.copilot.tasks.start import ChatRead, open_chat_tasks, signal_task
from backend.copilot.tasks.whose import creators_turns, keeps_tasks, opener
from backend.data.db_accessors import chat_db, expert_tasks_db, review_db
from backend.data.expert_task_cards import WaitingCard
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
    own_row_id: str | None = None
    """The saved user row the turn answers, when it was saved before the turn
    began (a turn that waited in the queue, or a held call's wake): the
    creator's, even when it was saved with no author, as rows were before
    those started naming their sender (``whose.creators_turns``)."""
    outcome: TurnOutcome
    error_message: str | None = None
    error_code: str | None = None
    paused: bool = False
    """The turn stopped on purpose at a budget or step limit."""
    scheduled: bool = False
    """A schedule fired the turn."""
    routine_id: str | None = None
    """The routine whose run this is; None for any other turn."""
    schedule_id: str | None = None
    """The schedule whose run this is (a routine's job or a follow-up); None
    for any other turn, a turn put off to a budget reset included."""
    team_expert_id: str | None = None
    """The team's expert whose routine this run is; None for any other turn."""


async def keep_tasks_after_turn(turn: TurnEnd) -> None:
    """Bring the chat's task records up to date after *turn*. Never raises.
    A run of a team's routine keeps nothing, nor does a turn in a chat that
    keeps no tasks (``whose.keeps_tasks``)."""
    if turn.team_expert_id is not None:
        return
    limit = config.task_keeper_timeout_s
    deadline = asyncio.get_running_loop().time() + limit
    try:
        async with asyncio.timeout_at(deadline):
            if not await tasks_enabled(turn.user_id):
                return
            if not await _keep(turn, deadline - config.task_keeper_level1_reserve_s):
                return
            if turn.scheduled and turn.outcome == "completed":
                await log_delivered(
                    turn.user_id,
                    turn.turn_id,
                    routine_id=turn.routine_id,
                    schedule_id=turn.schedule_id,
                )
    except TimeoutError:
        logger.warning(
            f"Task keeper gave up after {limit}s "
            f"(turn {turn.turn_id[:8]}); the next turn picks it up"
        )
    except (Exception, asyncio.CancelledError):
        logger.exception(f"Task keeper failed (turn {turn.turn_id[:8]})")


async def read_chat(
    turn: TurnEnd, *, watermark: int, has_task: bool, read_from: int | None = None
) -> ChatRead | None:
    """The rows this run reads, up to *turn*'s end: those after *read_from*
    (*watermark* when not given) when the chat has a task, else this turn's.
    Only rows after *watermark* are fresh, to start or tie a task. Turns
    another participant sent are left out (``creators_turns``), though the
    read still counts as past them. None when the chat is gone or not the
    user's."""
    start = watermark if read_from is None else min(read_from, watermark)
    saved = await (_rows_after(turn, start) if has_task else _turn_rows(turn))
    if saved is None:
        return None
    session, all_rows = saved
    rows = [row for row in all_rows if _at_or_before(row, turn.ended_at)]
    last = max((row.sequence or 0 for row in rows), default=watermark)
    rows = creators_turns(
        rows,
        session.user_id,
        turn_started=turn.started_at,
        first_owner=await _owner_before(turn, session, rows),
        own_row_id=turn.own_row_id,
    )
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
    turn: TurnEnd,
    task: ExpertTask,
    *,
    waiting_cards: Mapping[str, WaitingCard],
    run: LevelsRun,
    holds_chat_facts: bool,
) -> None:
    """Decide *task* from the facts and write it once, version-checked; on a
    lost write re-read it and try once more, unless a newer run read further.
    The second try asks no level again: it keeps the first answer when the
    task changed in nothing the levels read but a tick's steps and standing
    line (``keeper_write.Attempt.still_holds``), else writes level 1 alone.
    *waiting_cards* and *holds_chat_facts* are as ``gather_facts`` takes them."""
    earlier: Attempt | None = None
    for _ in range(2):
        # One task's stalled read never costs the next task its write.
        async with asyncio.timeout(config.task_keeper_level1_reserve_s / 2):
            facts = await gather_facts(
                run.read,
                task,
                outcome=turn.outcome,
                paused=turn.paused,
                waiting_cards=waiting_cards,
                holds_chat_facts=holds_chat_facts,
                turn_id=turn.turn_id,
            )
        attempt = await _decide(run, task, facts, earlier)
        if attempt is None:
            return
        written = await write_attempt(turn.turn_id, run.read, facts, attempt)
        if written is not None:
            await set_link_states(written, attempt.level1)
            return
        fresher = await expert_tasks_db().get_expert_task(task.id, task.user_id)
        if fresher is None or not fresher.is_open:
            return
        if fresher.last_sequence > run.read.last_sequence:
            return
        earlier, task = attempt, fresher
    logger.info(f"Task {task.id[:8]}: lost its write twice; leaving it as it is")


async def _keep(turn: TurnEnd, levels_deadline: float) -> bool:
    """Keep the chat's tasks after *turn*; False when the chat keeps none for
    it: a team's chat (one with its expert, or a run of its routine) or a
    turn someone other than its creator sent. Such a turn mostly stops sooner:
    the read is made as its sender, finds no chat of theirs, and returns True.

    The rows a creator's turn reads leave out the turns other participants
    sent since the last run (``read_chat``), so none of their to-do lists,
    questions, follow-ups or approval cards starts or ties a task."""
    db = expert_tasks_db()
    open_tasks = await db.list_chat_tasks(turn.session_id, turn.user_id, open_only=True)
    watermark = await db.chat_task_watermark(turn.session_id, turn.user_id)
    read = await read_chat(
        turn,
        watermark=watermark,
        has_task=bool(open_tasks) or watermark > 0,
        # A task whose keeping failed last run lags behind the others.
        read_from=min((task.last_sequence for task in open_tasks), default=None),
    )
    if read is None:
        return True
    if not keeps_tasks(read.session, turn.user_id):
        return False
    # The onboarding interview asks with ask_question, yet is never a task.
    if is_onboarding_interview(read.session):
        return True
    parks = None
    if read.session.archived_at is None:
        parks = await park_context(
            read.fresh_rows,
            user_id=turn.user_id,
            turn_id=turn.turn_id,
            turn_from=_turn_from(read, turn),
        )
        open_tasks = await open_chat_tasks(
            read,
            open_tasks,
            turn_id=turn.turn_id,
            parks=parks,
            completed=turn.outcome == "completed",
        )
    # As ``context.set_turn_unattended`` reads it for the turn itself.
    unattended = turn.scheduled or read.session.metadata.origin == "automation"
    if not open_tasks:
        if turn.outcome == "completed" and not unattended:
            await offer_from_reply(
                read, after_sequence=_turn_from(read, turn) - 1, turn_id=turn.turn_id
            )
        return True
    waiting = await review_db().get_pending_reviews_for_chat_session(
        turn.session_id, turn.user_id
    )
    cards = {
        review.node_exec_id: WaitingCard(
            payload=review.payload, parked_at=review.created_at
        )
        for review in waiting
    }
    tied = signal_task(open_tasks)
    run = LevelsRun(
        turn_id=turn.turn_id,
        read=read,
        deadline=levels_deadline,
        unattended=unattended,
    )
    run = await focus_task(run, open_tasks)
    for task in open_tasks:
        try:
            await keep_task(
                turn,
                task,
                waiting_cards=cards,
                run=run,
                holds_chat_facts=tied is not None and task.id == tied.id,
            )
        except Exception:
            logger.exception(f"Task {task.id[:8]}: keeping it failed; it stays")
    await settle_review_alert(
        turn.user_id, turn.session_id, parks, cards_waiting=bool(cards)
    )
    return True


async def _decide(
    run: LevelsRun, task: ExpertTask, facts: TaskFacts, earlier: Attempt | None
) -> Attempt | None:
    """Level 1's decision on *task* and the levels' part; None when nothing
    new happened. After a lost write (*earlier*), no level is asked again."""
    level1 = derive(facts)
    if level1 is None:
        return None
    if earlier is None:
        levels = await run_levels(run, task, facts, level1)
    elif earlier.still_holds(level1, task):
        levels = earlier.levels
    else:
        levels = LevelsResult(decision=level1)
    return Attempt(task=task, level1=level1, levels=levels)


async def _owner_before(
    turn: TurnEnd, session: ChatSessionInfo, rows: list[ChatMessage]
) -> str | None:
    """Who sent the turn a read starts in the middle of: whoever opened it at
    the newest user row before it that says (``whose.opener``). Only a chat several people talk
    in can have another's turn there; None means the creator's."""
    if not session.is_multiplayer or not rows or rows[0].role == "user":
        return None
    before = rows[0].sequence or 0
    for _ in range(_MAX_ROWS // _TAIL_ROWS):
        page = await chat_db().get_chat_messages_paginated(
            turn.session_id,
            limit=_TAIL_ROWS,
            user_id=turn.user_id,
            after_sequence=0,
            before_sequence=before,
        )
        if page is None or not page.messages:
            return None
        openers = [o for r in page.messages if (o := opener(r, session.user_id))]
        if openers:
            return openers[-1]
        if not page.has_more:
            return None
        before = page.messages[0].sequence or 0
    return None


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
