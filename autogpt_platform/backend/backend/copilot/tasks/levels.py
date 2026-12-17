"""The keeper's optional levels, run on each open task after level 1.

``keeper.py`` calls two things here: ``focus_task`` once per run (which open
task level 2 judges), and ``run_levels`` per task, between level 1's
decision and the one write. Level 2 (``level2.py``, Jev) may tick steps or
close the task; level 3 (``level3.py``, a small model) writes the words.
Each has its own switch and needs its own key or model; with either off,
unavailable, slow or unsure, its part changes nothing, and with both off
the keeper is exactly level 1.

The levels share the run's time, never level 1's: ``LevelsRun.deadline`` is
the run's limit less ``task_keeper_level1_reserve_s``. A call whose wait no
longer fits before it is not started, and a level still running at the
deadline is cut off, leaving level 1's decision as it was.

``LevelsResult.amend`` adds what the levels decided to level 1's write: the
title, the next step for a task closed with none (a repeat its closing
reply offered in text, ``reply_step.closing_step``, else level 3's one-time
step), their events, and the level that set the status. A close that takes
a next step here is not marked seen, as level 1 marks a close with nothing
to show. The standing line is level 1's alone. The reply's repeat needs no
model call, so it is read before level 3 and kept when level 3 is cut off
or fails.
"""

import asyncio
import functools
import logging
from collections.abc import Coroutine, Sequence
from typing import Any, TypeVar

from prisma.enums import ExpertTaskStatus
from pydantic import BaseModel

from backend.copilot.config import ChatConfig
from backend.copilot.model import ChatMessage
from backend.copilot.tasks import level2, level3
from backend.copilot.tasks.conclusion import last_reply
from backend.copilot.tasks.facts import TaskFacts
from backend.copilot.tasks.level1_models import Level1Decision
from backend.copilot.tasks.level2_events import TaskPick, pick_event
from backend.copilot.tasks.packet import (
    FIELD_CHARS,
    PacketLimits,
    TaskPacket,
    build_packet,
    build_turn,
)
from backend.copilot.tasks.packet_text import clean_text
from backend.copilot.tasks.reply_step import closing_step, reply_step_event
from backend.copilot.tasks.start import ChatRead
from backend.copilot.tasks.titles import title_owed
from backend.data.expert_task_models import (
    OPEN_STATUSES,
    ExpertTask,
    ExpertTaskChanges,
    ExpertTaskEventDraft,
    ExpertTaskNextStep,
)

logger = logging.getLogger(__name__)
config = ChatConfig()

T = TypeVar("T")
# The level that sets a status for each reason it gives.
_LEVEL_OF_REASON = {"jev_finished": 2, "jev_steps_done": 2, "llm_finished": 3}
# Jev's request on a packet that does not fit is tried again on a packet this
# many times smaller, up to the last.
_JEV_SHRINKS = (1, 2, 4, 8)


class LevelsRun(BaseModel):
    """What levels 2 and 3 share across one keeper run."""

    turn_id: str | None
    read: ChatRead
    deadline: float
    """The event loop's time past which the levels start nothing."""
    focus: str | None = None
    """The open task level 2 judges this run (``focus_task``)."""
    pick: TaskPick | None = None
    """Jev's answer to which task the turn was about, when it was asked."""
    unattended: bool = False
    """Nobody watched the turn: a schedule or an automation started it."""

    def fits(self, wait_s: float) -> bool:
        """Whether a call waited on for up to *wait_s* ends by the deadline."""
        return asyncio.get_running_loop().time() + wait_s <= self.deadline


class LevelsResult(BaseModel):
    """Level 1's decision as levels 2 and 3 left it, and what they add."""

    decision: Level1Decision
    title: str | None = None
    next_step: ExpertTaskNextStep | None = None
    """For a task closed with none offered: the repeat its reply offered in
    text, else level 3's one-time step."""
    events: list[ExpertTaskEventDraft] = []

    def amend(
        self, changes: ExpertTaskChanges, events: list[ExpertTaskEventDraft]
    ) -> tuple[ExpertTaskChanges, list[ExpertTaskEventDraft]]:
        """Level 1's write (``task_changes``) with the levels' part added."""
        if self.title is not None:
            changes = changes.model_copy(update={"title": self.title})
        if self.next_step is not None:
            # Level 1 marks a close with nothing to show seen; a next step is
            # something to show, so the result stays new for Home and email.
            changes = changes.model_copy(
                update={"next_step": self.next_step, "seen_at": None}
            )
        level = _LEVEL_OF_REASON.get(self.decision.reason)
        if level is not None:
            events = [_by_level(event, level) for event in events]
        return changes, [*events, *self.events]


async def focus_task(run: LevelsRun, open_tasks: Sequence[ExpertTask]) -> LevelsRun:
    """*run* with the open task level 2 judges: the only one, or the one Jev
    is sure the turn was about; none for none, unsure, too little time left,
    or with level 2 off. Titles go to Jev cleaned like the packet."""
    _log_settings()
    if not open_tasks or not level2.enabled():
        return run
    if len(open_tasks) == 1:
        return run.model_copy(update={"focus": open_tasks[0].id})
    if not run.fits(config.task_keeper_jev_wait_s):
        return run
    try:
        turn = build_turn(
            run.read.rows,
            after_sequence=min(task.last_sequence for task in open_tasks),
            limits=PacketLimits.from_config(config),
        )
        titles = {task.id: clean_text(task.title, FIELD_CHARS) for task in open_tasks}
        pick = await level2.pick_task(titles, turn)
    except Exception:
        logger.exception("Task keeper: could not tell which task; level 2 skips")
        return run
    focus = pick.task_id if pick and pick.sure else None
    return run.model_copy(update={"focus": focus, "pick": pick})


async def run_levels(
    run: LevelsRun, task: ExpertTask, facts: TaskFacts, decision: Level1Decision
) -> LevelsResult:
    """Levels 2 and 3 on *task*, after level 1 made *decision*. Each level
    that raises or runs past the deadline leaves the decision as it found
    it."""
    if decision.status == ExpertTaskStatus.CANCELLED:
        return LevelsResult(decision=decision)
    unchecked = level2.Level2Outcome(decision=decision, events=[])
    checked = await _within(
        run, _with_jev(run, task, facts, decision), unchecked, task, "level 2"
    )
    # The reply's repeat needs no model call, so it is read before level 3
    # and kept whatever level 3 does, a timeout or an error included.
    repeat = closing_step(
        run.read.rows, task, facts, checked.decision, unattended=run.unattended
    )
    offered = [reply_step_event(run.turn_id)] if repeat is not None else []
    as_checked = LevelsResult(
        decision=checked.decision,
        next_step=repeat,
        events=[*checked.events, *offered],
    )
    result = await _within(
        run,
        _with_words(run, task, facts, checked, as_checked),
        as_checked,
        task,
        "level 3",
    )
    if run.pick is None:
        return result
    picked = pick_event(run.pick, task.id, run.turn_id)
    return result.model_copy(update={"events": [picked, *result.events]})


def as_decided(task: ExpertTask, decision: Level1Decision) -> ExpertTask:
    """*task* as the levels so far left it, for its packet."""
    return task.model_copy(
        update={
            "status": decision.status,
            "steps": decision.steps,
            "waiting_on": decision.waiting_on,
        }
    )


def jev_packet(
    task: ExpertTask, rows: Sequence[ChatMessage], limits: PacketLimits
) -> TaskPacket | None:
    """*task*'s packet at the largest cap whose Jev request goes whole: the
    configured one, else a half, a quarter, an eighth; None when none does."""
    for shrink in _JEV_SHRINKS:
        smaller = limits.model_copy(update={"max_bytes": limits.max_bytes // shrink})
        packet = build_packet(task, rows, smaller)
        if level2.fits(packet):
            return packet
    return None


async def _within(
    run: LevelsRun,
    work: Coroutine[Any, Any, T],
    unchanged: T,
    task: ExpertTask,
    level: str,
) -> T:
    """*work*'s answer, or *unchanged* when it raises or runs past the
    deadline."""
    try:
        async with asyncio.timeout_at(run.deadline):
            return await work
    except TimeoutError:
        logger.warning(f"Task {task.id[:8]}: {level} ran out of time; no change")
    except Exception:
        logger.exception(f"Task {task.id[:8]}: {level} failed; no change")
    return unchanged


async def _with_jev(
    run: LevelsRun, task: ExpertTask, facts: TaskFacts, decision: Level1Decision
) -> level2.Level2Outcome:
    unchanged = level2.Level2Outcome(decision=decision, events=[])
    if run.focus != task.id or decision.status not in OPEN_STATUSES:
        return unchanged
    if not level2.enabled() or not run.fits(config.task_keeper_jev_wait_s):
        return unchanged
    limits = PacketLimits.from_config(config)
    packet = jev_packet(as_decided(task, decision), run.read.rows, limits)
    if packet is None:
        logger.warning(f"Task {task.id[:8]}: no packet fits a Jev call; no change")
        return unchanged
    answers = await level2.check_task(packet)
    if answers is None:
        return unchanged
    return level2.apply(decision, facts, answers, turn_id=run.turn_id)


async def _with_words(
    run: LevelsRun,
    task: ExpertTask,
    facts: TaskFacts,
    checked: level2.Level2Outcome,
    result: LevelsResult,
) -> LevelsResult:
    """Level 3's words on *result* (level 2's decision, with the reply's
    repeat when it offered one)."""
    repeat = result.next_step
    if not level3.enabled():
        return result
    needed = level3.words_needed(
        # With the reply's repeat as its step, level 3 is asked for none.
        task.model_copy(update={"next_step": repeat}) if repeat else task,
        facts,
        checked.decision,
        settle=checked.settle,
        plain_title=await title_owed(
            task, chat_title=run.read.session.title, rows=run.read.rows
        ),
        unattended=run.unattended,
    )
    reply = _last_reply(run, task) if needed.found else ""
    needed = needed.model_copy(update={"found": needed.found and bool(reply)})
    if not needed.any or not run.fits(config.task_keeper_llm_wait_s):
        return result
    packet = build_packet(
        as_decided(task, checked.decision),
        run.read.rows,
        PacketLimits.from_config(config),
    )
    words = await level3.write_words(task, packet, needed, reply)
    if words is None:
        return result
    outcome = level3.apply(
        task, facts, checked.decision, words, needed, turn_id=run.turn_id
    )
    return LevelsResult(
        decision=outcome.decision,
        title=outcome.title,
        next_step=outcome.next_step or repeat,
        events=[*result.events, *outcome.events],
    )


def _last_reply(run: LevelsRun, task: ExpertTask) -> str:
    """The end of the reply that finished *task*; "" when reading it fails,
    which costs the conclusion and never the rest of level 3's words."""
    try:
        return last_reply(run.read.rows, after_sequence=task.last_sequence)
    except Exception as e:
        logger.warning(
            f"Task {task.id[:8]}: could not read the reply ({type(e).__name__})"
        )
        return ""


def _by_level(event: ExpertTaskEventDraft, level: int) -> ExpertTaskEventDraft:
    """Level 1's summary of the decision, credited to the level that made it."""
    if event.kind == "keeper_decision" and event.level == 1:
        return event.model_copy(update={"level": level})
    return event


@functools.cache
def _log_settings() -> None:
    """The keeper's settings, once per process, at its first run."""
    jev = "on" if level2.enabled() else "off"
    words = "on" if level3.enabled() else "off"
    if config.task_keeper_llm_enabled and not level3.enabled():
        words = "off (no platform key)"
    logger.info(
        f"Task keeper settings: Jev {jev} "
        f"(switch {config.task_keeper_jev_enabled}, "
        f"timeout {config.task_keeper_jev_timeout_s}s, "
        f"floor {config.task_keeper_jev_min_probability}), "
        f"small model {words} "
        f"(timeout {config.task_keeper_llm_timeout_s}s), "
        f"packet {config.task_keeper_packet_max_bytes} bytes, "
        f"step window {config.task_keeper_step_window}, "
        f"messages {config.task_keeper_message_count} "
        f"of {config.task_keeper_message_max_chars} chars, "
        f"actions of {config.task_keeper_action_max_chars} chars, "
        f"run timeout {config.task_keeper_timeout_s}s, "
        f"{config.task_keeper_level1_reserve_s}s of it kept for level 1"
    )
