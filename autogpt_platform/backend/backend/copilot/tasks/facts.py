"""The saved facts level 1 decides a task's status from.

Two kinds: what this run's new rows say (``row_facts``, pure: to-do ticks,
answered approvals, files written, a sign-in asked for, a pause), and what
is stored elsewhere right now
(``gather_facts``: approvals still waiting, the open question, whether the
linked routine or follow-up is still set to run, the chat archived, and the
items of what the chat asks for Otto's task email). Row facts only cover rows
after the task's ``lastSequence``, so a run that fires twice sees nothing new
the second time.

A chat can hold more than one open task, so each counts only what is its
own: the answers to the cards linked to it, and the cards still waiting for
its own parked calls. What no link ties to a task (the open question, a
sign-in, a pause, the latest to-do list, files written, the reply's
conclusion, an answer no task's card holds) belongs to the task this run's
signals tie to, the chat's newest open task (``start.signal_task``).
"""

import asyncio
import logging
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus
from pydantic import BaseModel, Field

from backend.copilot.model import ChatMessage
from backend.copilot.tasks.conclusion import reply_conclusion
from backend.copilot.tasks.delegation import is_teammate_thread
from backend.copilot.tasks.row_reads import (
    card_open,
    filed_after,
    files_written,
    open_sign_in,
    picked_on_home,
)
from backend.copilot.tasks.rows import tool_calls
from backend.copilot.tasks.sign_ins import app_named, reopened_from_question
from backend.copilot.tasks.signals import is_typed_by_customer, latest_todo
from backend.copilot.tasks.start import ChatRead
from backend.copilot.tasks.words import GETTING_STARTED
from backend.copilot.turn_pause import pause_of
from backend.data.db_accessors import expert_tasks_db, experts_db
from backend.data.expert_task_asks import TaskAsks
from backend.data.expert_task_cards import WaitingCard, card_links
from backend.data.expert_task_links import answers_link
from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskFile,
    ExpertTaskLink,
    ExpertTaskResult,
    ExpertTaskStep,
)
from backend.util.clients import get_scheduler_client

logger = logging.getLogger(__name__)

TurnOutcome = Literal["completed", "failed", "cancelled"]

# The user-row metadata key an answered approval's result carries (gate/held.py).
_HELD_KEY = "held_call"
# How long level 1 waits to learn whether a routine or follow-up is still set
# to run. The scheduler leaves reads unanswered while it restarts on each
# deploy; past this the answer is unsure, which never costs the task its write.
SCHEDULE_READ_S = 1.0


class HeldAnswer(BaseModel):
    """One answered approval whose result reached the chat."""

    review_id: str
    tool_call_id: str
    tool_name: str = ""
    outcome: str
    """approved | rejected | expired | closed | unknown"""
    succeeded: bool | None = None
    """Whether an approved call worked; None on rows written before it existed."""
    sequence: int = 0
    """The result row's place in the chat."""


class RowFacts(BaseModel):
    """What the rows new to this run say about a task."""

    fresh: bool = False
    """Any row after the task's reading point; with none, nothing happened."""
    latest_todo: list[ExpertTaskStep] | None = None
    held: list[HeldAnswer] = Field(default_factory=list)
    files: list[ExpertTaskFile] = Field(default_factory=list)
    sign_in_needed: bool = False
    sign_in_app: str | None = None
    """The app the newest open sign-in names (``sign_ins.app_named``)."""
    filed_after_sign_in: bool = False
    """A file was saved after the newest open sign-in was asked for."""
    card_open: bool = False
    """The Expert's opening question card is waiting: it went through and
    the customer has not written since."""
    customer_wrote_at: int | None = None
    """The sequence of the newest row the customer typed, if any."""
    answered_on_home: bool = False
    """The first of them is an answer picked on Home (``HOME_ANSWER_KEY``)."""
    pause: str | None = None
    """The pause marker's words, when the turn paused."""
    conclusion: str | None = None
    """The sentence in this turn's reply that states the result
    (``conclusion.reply_conclusion``), which a finished task with none of
    its own leads with."""


class TaskFacts(BaseModel):
    """Everything level 1 reads for one task."""

    outcome: TurnOutcome
    paused: bool
    archived: bool
    question_open: bool
    waiting_approvals: int
    scheduled: bool | None
    """None when the check failed: unsure, so it neither sets nor ends it."""
    status: ExpertTaskStatus
    steps: list[ExpertTaskStep]
    result: ExpertTaskResult | None
    waiting_on: str | None
    standing: str | None = None
    rows: RowFacts
    asks: TaskAsks | None = None
    """What the chat asks, as items; None when it could not be read."""
    given_work: bool = False
    """Work another chat delegated to this teammate's thread, which reports
    back in its final message (``delegation.is_teammate_thread``)."""
    placeholder_title: bool = False
    """The task is still titled as an opening question's task is, with no
    ask behind it (``words.GETTING_STARTED``)."""
    next_step_offered: bool = False
    """The task offers the person a next step (``offer_next_step``)."""
    file_reply: bool = False
    """A reply that saved a file started the task (``ExpertTaskOrigin.FILE``)."""
    holds_chat_facts: bool = True
    """The task is the one this run's signals tie to, which takes the chat's
    facts no link ties to a task, the reply among them (``gather_facts``)."""
    reopened_from_question: bool = False
    """A sign-in asked during this turn's reply took the task off the
    question it waited on, back to Working (``early_writes.sign_in_write``):
    the person answered it, and that write logged the answer."""


async def gather_facts(
    read: ChatRead,
    task: ExpertTask,
    *,
    outcome: TurnOutcome,
    paused: bool,
    waiting_cards: Mapping[str, WaitingCard],
    holds_chat_facts: bool,
    turn_id: str,
) -> TaskFacts:
    """The facts for *task*, from *read* and what is stored now, after the
    turn *turn_id*. *waiting_cards* are the chat's approval cards still
    waiting, by review id. *holds_chat_facts* says *task* is the one this
    run's signals tie to, which takes the chat's facts no link ties to a
    task."""
    links = await expert_tasks_db().list_task_links(task.id, task.user_id)
    rows = row_facts(
        read.rows, after_sequence=task.last_sequence, conclude=holds_chat_facts
    )
    return TaskFacts(
        outcome=outcome,
        paused=paused and holds_chat_facts,
        archived=read.session.archived_at is not None,
        question_open=read.question_open and holds_chat_facts,
        waiting_approvals=len(card_links(links, waiting_cards)),
        scheduled=await still_scheduled(task.user_id, task.expert_id, links),
        status=task.status,
        steps=task.steps,
        result=task.result,
        waiting_on=task.waiting_on,
        standing=task.standing,
        rows=await _own_rows(rows, task, links, holds_chat_facts),
        asks=await _asks(task, read.last_sequence),
        given_work=task.from_session_id is not None
        and is_teammate_thread(read.session),
        placeholder_title=task.title == GETTING_STARTED
        and task.start_message_id is None,
        next_step_offered=task.next_step is not None
        and task.next_step.state == "offered",
        file_reply=task.origin == ExpertTaskOrigin.FILE,
        holds_chat_facts=holds_chat_facts,
        reopened_from_question=await _reopened(task, turn_id),
    )


def row_facts(
    rows: Sequence[ChatMessage], *, after_sequence: int, conclude: bool = True
) -> RowFacts:
    """What *rows* after *after_sequence* say. The reply's conclusion is read
    only when *conclude*: a task that does not hold the chat's facts never
    gets it (``_own_rows``), so its keeping does not read the reply."""
    new = [row for row in rows if (row.sequence or 0) > after_sequence]
    if not new:
        return RowFacts()
    calls = tool_calls(new)
    pauses = [pause for row in new if (pause := pause_of(row)) is not None]
    typed = sorted(
        (row for row in new if is_typed_by_customer(row)),
        key=lambda row: row.sequence or 0,
    )
    sign_in = open_sign_in(new, calls)
    return RowFacts(
        fresh=True,
        latest_todo=latest_todo(calls),
        held=[answer for row in new if (answer := _held_answer(row)) is not None],
        files=files_written(calls),
        sign_in_needed=sign_in is not None,
        sign_in_app=app_named(sign_in) if sign_in else None,
        filed_after_sign_in=sign_in is not None
        and filed_after(calls, sign_in.sequence),
        card_open=card_open(new, calls),
        customer_wrote_at=(typed[-1].sequence or 0) if typed else None,
        answered_on_home=bool(typed) and picked_on_home(typed[0]),
        pause=pauses[-1].summary if pauses else None,
        conclusion=_conclusion(new, after_sequence) if conclude else None,
    )


def _conclusion(rows: Sequence[ChatMessage], after_sequence: int) -> str | None:
    """The reply's conclusion; None when reading it fails, which costs the
    task its lead and never its keeping."""
    try:
        return reply_conclusion(rows, after_sequence=after_sequence)
    except Exception as e:
        logger.warning(f"Task keeper: could not read the reply ({type(e).__name__})")
        return None


async def still_scheduled(
    user_id: str, expert_id: str | None, links: Sequence[ExpertTaskLink]
) -> bool | None:
    """Whether a linked routine is switched on or a linked follow-up is still
    to run, for the task of *user_id* and *expert_id*. None when the check
    fails or takes longer than ``SCHEDULE_READ_S``: unsure, so the task is
    neither scheduled nor finished on a guess."""
    routines = [link for link in links if link.kind == "routine"]
    followups = {link.ref_id for link in links if link.kind == "followup"}
    try:
        async with asyncio.timeout(SCHEDULE_READ_S):
            if routines and await _routine_on(user_id, expert_id, routines):
                return True
            if not followups:
                return False
            jobs = await get_scheduler_client().get_execution_schedules(
                user_id=user_id, kind="copilot_turn"
            )
        return any(job.id in followups for job in jobs)
    except Exception:
        logger.warning("Could not tell whether a task is still scheduled")
        return None


async def _own_rows(
    rows: RowFacts,
    task: ExpertTask,
    links: Sequence[ExpertTaskLink],
    holds_chat_facts: bool,
) -> RowFacts:
    """*rows* as far as they are *task*'s: the answers to its own cards, and,
    for the task that holds the chat's facts, the rest of them along with
    the answers no task's card holds. An answer that names no call is the
    task's only when it answers one of its links still waiting
    (``answers_link``): an older task's answered link of the same review id
    is an earlier park's."""
    held = [
        answer
        for answer in rows.held
        if any(
            answers_link(link, answer.review_id, answer.tool_call_id, answer.sequence)
            for link in links
        )
        or (holds_chat_facts and not await _held_by_a_task(task.user_id, answer))
    ]
    if holds_chat_facts:
        return rows.model_copy(update={"held": held})
    own = rows.model_dump(include={"fresh", "customer_wrote_at", "answered_on_home"})
    return RowFacts(**own, held=held)


async def _reopened(task: ExpertTask, turn_id: str) -> bool:
    """Whether a sign-in asked during the reply to *turn_id* took *task*
    off its question (``sign_ins.reopened_from_question``). Only a task
    stored Working with words it waits on can be one, so no other is read.
    False when the read fails: the task stays open, never closed on a guess."""
    if task.status != ExpertTaskStatus.WORKING or not task.waiting_on:
        return False
    try:
        events = await expert_tasks_db().list_task_events(task.id, task.user_id)
    except Exception:
        logger.warning(f"Task {task.id[:8]}: could not read its events")
        return False
    return reopened_from_question(events, turn_id)


async def _held_by_a_task(user_id: str, answer: HeldAnswer) -> bool:
    if not answer.review_id:
        return False
    owner = await expert_tasks_db().find_task_by_link(
        user_id, "approval", answer.review_id, answer.tool_call_id
    )
    return owner is not None


async def _asks(task: ExpertTask, up_to_sequence: int) -> TaskAsks | None:
    """The items of what the chat asks; None when the read fails, so level 1
    names no item rather than a wrong one."""
    try:
        return await expert_tasks_db().read_task_asks(
            task.id, task.user_id, up_to_sequence=up_to_sequence
        )
    except Exception:
        logger.warning(f"Task {task.id[:8]}: could not read what its chat asks")
        return None


def _held_answer(row: ChatMessage) -> HeldAnswer | None:
    if row.role != "user" or not row.metadata:
        return None
    held: Any = row.metadata.get(_HELD_KEY)
    if not isinstance(held, dict) or not isinstance(held.get("outcome"), str):
        return None
    succeeded = held.get("succeeded")
    return HeldAnswer(
        review_id=str(held.get("review_id") or ""),
        tool_call_id=str(held.get("tool_call_id") or ""),
        tool_name=str(held.get("tool_name") or ""),
        outcome=held["outcome"],
        succeeded=succeeded if isinstance(succeeded, bool) else None,
        sequence=row.sequence or 0,
    )


async def _routine_on(
    user_id: str, expert_id: str | None, links: Sequence[ExpertTaskLink]
) -> bool:
    """Whether a linked routine is switched on, read through the user's own
    routines: the id came from a chat row, so it is never read by id alone."""
    by_owner: dict[str | None, set[str]] = {}
    for link in links:
        owner = link.data.get("expert_id", expert_id)
        by_owner.setdefault(owner if isinstance(owner, str) else None, set()).add(
            link.ref_id
        )
    for owner, routine_ids in by_owner.items():
        owned = await experts_db().list_routines(user_id, owner)
        if any(r.enabled and r.id in routine_ids for r in owned):
            return True
    return False
