"""The keeper's optional levels, run on each open task after level 1.

``keeper.py`` calls two things here: ``focus_task`` once per run (which open
task level 2 judges), and ``run_levels`` per task, between level 1's
decision and the one write. Level 2 (``level2.py``, Jev) may tick steps or
close the task; level 3 (``level3.py``, a small model) writes the words.
Each has its own switch and needs its own key or model; with either off,
unavailable, slow or unsure, its part changes nothing, and with both off
the keeper is exactly level 1.

``LevelsResult.amend`` adds what the levels decided to level 1's write: the
title and standing line, their events, and the level that set the status.
"""

import functools
import logging
from collections.abc import Sequence

from prisma.enums import ExpertTaskStatus
from pydantic import BaseModel

from backend.copilot.config import ChatConfig
from backend.copilot.tasks import level2, level3
from backend.copilot.tasks.facts import TaskFacts
from backend.copilot.tasks.level1 import Level1Decision
from backend.copilot.tasks.packet import PacketLimits, build_packet, build_turn
from backend.copilot.tasks.start import ChatRead
from backend.data.expert_task_models import (
    OPEN_STATUSES,
    ExpertTask,
    ExpertTaskChanges,
    ExpertTaskEventDraft,
)

logger = logging.getLogger(__name__)
config = ChatConfig()

# The level that sets a status for each reason it gives.
_LEVEL_OF_REASON = {"jev_finished": 2, "jev_steps_done": 2, "llm_finished": 3}


class LevelsResult(BaseModel):
    """Level 1's decision as levels 2 and 3 left it, and what they add."""

    decision: Level1Decision | None
    title: str | None = None
    standing: str | None = None
    events: list[ExpertTaskEventDraft] = []

    def amend(
        self, changes: ExpertTaskChanges, events: list[ExpertTaskEventDraft]
    ) -> tuple[ExpertTaskChanges, list[ExpertTaskEventDraft]]:
        """Level 1's write (``task_changes``) with the levels' part added."""
        words = {"title": self.title, "standing": self.standing}
        changes = changes.model_copy(
            update={key: value for key, value in words.items() if value is not None}
        )
        level = _LEVEL_OF_REASON.get(self.decision.reason) if self.decision else None
        if level is not None:
            events = [_by_level(event, level) for event in events]
        return changes, [*events, *self.events]


async def focus_task(read: ChatRead, open_tasks: Sequence[ExpertTask]) -> str | None:
    """The open task level 2 judges this run: the only one, or the one Jev is
    sure the turn was about. None for none, or with level 2 off."""
    _log_settings()
    if not open_tasks or not level2.enabled():
        return None
    if len(open_tasks) == 1:
        return open_tasks[0].id
    try:
        turn = build_turn(
            read.rows,
            after_sequence=min(task.last_sequence for task in open_tasks),
            limits=PacketLimits.from_config(config),
        )
        titles = {task.id: task.title for task in open_tasks}
        return await level2.pick_task(titles, turn)
    except Exception:
        logger.exception("Task keeper: could not tell which task; level 2 skips")
        return None


async def run_levels(
    turn_id: str | None,
    read: ChatRead,
    task: ExpertTask,
    facts: TaskFacts,
    decision: Level1Decision | None,
    focus: str | None,
) -> LevelsResult:
    """Levels 2 and 3 on *task*, after level 1 made *decision* (None: nothing
    new happened, so nothing runs). *focus* is the task level 2 judges this
    run (``focus_task``)."""
    if decision is None or decision.status == ExpertTaskStatus.CANCELLED:
        return LevelsResult(decision=decision)
    try:
        checked = await _with_jev(turn_id, read, task, facts, decision, focus)
    except Exception:
        logger.exception(f"Task {task.id[:8]}: level 2 failed; level 1 stands")
        checked = level2.Level2Outcome(decision=decision, events=[])
    try:
        return await _with_words(turn_id, read, task, facts, checked)
    except Exception:
        logger.exception(f"Task {task.id[:8]}: level 3 failed; it changes nothing")
        return LevelsResult(decision=checked.decision, events=checked.events)


def as_decided(task: ExpertTask, decision: Level1Decision) -> ExpertTask:
    """*task* as the levels so far left it, for its packet."""
    return task.model_copy(
        update={
            "status": decision.status,
            "steps": decision.steps,
            "waiting_on": decision.waiting_on,
        }
    )


async def _with_jev(
    turn_id: str | None,
    read: ChatRead,
    task: ExpertTask,
    facts: TaskFacts,
    decision: Level1Decision,
    focus: str | None,
) -> level2.Level2Outcome:
    unchanged = level2.Level2Outcome(decision=decision, events=[])
    if focus != task.id or decision.status not in OPEN_STATUSES:
        return unchanged
    if not level2.enabled():
        return unchanged
    packet = build_packet(
        as_decided(task, decision), read.rows, PacketLimits.from_config(config)
    )
    answers = await level2.check_task(packet)
    if answers is None:
        return unchanged
    return level2.apply(decision, facts, answers, turn_id=turn_id)


async def _with_words(
    turn_id: str | None,
    read: ChatRead,
    task: ExpertTask,
    facts: TaskFacts,
    checked: level2.Level2Outcome,
) -> LevelsResult:
    result = LevelsResult(decision=checked.decision, events=checked.events)
    if not level3.enabled():
        return result
    needed = level3.words_needed(task, facts, checked.decision, settle=checked.settle)
    if not needed.any:
        return result
    packet = build_packet(
        as_decided(task, checked.decision), read.rows, PacketLimits.from_config(config)
    )
    words = await level3.write_words(task, packet, needed)
    if words is None:
        return result
    outcome = level3.apply(
        task, facts, checked.decision, words, needed, turn_id=turn_id
    )
    return LevelsResult(
        decision=outcome.decision,
        title=outcome.title,
        standing=outcome.standing,
        events=[*checked.events, *outcome.events],
    )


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
        f"run timeout {config.task_keeper_timeout_s}s"
    )
