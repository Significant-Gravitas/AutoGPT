"""A repeat a reply offered in text, made the next-step row it should be.

A model may still end its reply with the offer as a question ("Want your
expert to run this every Friday at 8:00?") instead of calling
``offer_next_step``, as Otto did for a teammate's weekly summary. The keeper
reads that question (``reply_offer``) and stores the row a tool call would:
the cron, the server's button for it (``cadence.repeat_button``), the
question when a card may show it, else the server's own, the task's title,
and a prompt the server writes (no card shows a routine's prompt). It goes
through ``offered_step.next_step_from`` like every other step, with a
``next_step_offered`` event credited to the keeper (``"from": "reply"``).
Only on a turn someone watched, as ``offer_next_step`` and level 3 are;
a one-time offer stays level 3's to write.

Two places read it, both after the turn and inside the keeper's own time:

- ``levels``: a task this run closes with no step of its own, the one the
  reply belongs to (``TaskFacts.holds_chat_facts``), takes the reply's
  repeat, read before level 3 so level 3's deadline or failure never
  costs it, and level 3 is not asked for a step. Its close is then not
  marked seen: the repeat is something to show.
- ``keeper``, in a chat with no open task of its own (Otto's, whose work
  came back from a teammate): the task ``offered_step.task_for_step``
  picks, which may still be open. It fills a task with no step, or
  replaces a one-time step the keeper wrote (level 3's, from the
  teammate's chat, which often runs first); a step a tool call wrote, a
  repeat, or one the person answered stays. A task that closed seen, with
  nothing to show, is new again. Version-checked, once more on a lost
  write.

A task still titled "Getting started" or "New task" gets no row: a routine
by that name says nothing of the work.

Neither raises: what fails is logged, and the turn and the rest of the
keeping go on.
"""

import logging
from collections.abc import Sequence

from prisma.enums import ExpertTaskStatus

from backend.copilot.model import ChatMessage
from backend.copilot.tasks.facts import TaskFacts
from backend.copilot.tasks.level1_models import Level1Decision
from backend.copilot.tasks.offered_step import (
    NEXT_STEP_LIMITS,
    next_step_from,
    task_for_step,
)
from backend.copilot.tasks.reply_offer import (
    ReplyOffer,
    repeat_offer,
    reply_end,
    server_ask,
)
from backend.copilot.tasks.start import ChatRead
from backend.copilot.tasks.words import GETTING_STARTED, UNTITLED, trim_words
from backend.data.db_accessors import expert_tasks_db
from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskChanges,
    ExpertTaskEventDraft,
    ExpertTaskNextStep,
)

logger = logging.getLogger(__name__)

# How many of a task's newest events are read for who offered its step.
_EVENTS_READ = 20
# Titles that name no work: a routine called this says nothing of what it
# does, and one called "Getting started" reads as an opening question.
_PLACEHOLDER_TITLES = frozenset({GETTING_STARTED, UNTITLED})


def closing_step(
    rows: Sequence[ChatMessage],
    task: ExpertTask,
    facts: TaskFacts,
    decision: Level1Decision,
    *,
    unattended: bool,
) -> ExpertTaskNextStep | None:
    """The repeat the reply that closes *task* offers, for a task this run
    closes (*decision* Done, the saved facts not yet) with no step, on a
    turn someone watched, when the reply is its own (*facts* hold the
    chat's); None otherwise, or when reading it fails."""
    closing = (
        decision.status == ExpertTaskStatus.DONE
        and facts.status != ExpertTaskStatus.DONE
    )
    if not closing or task.next_step is not None or unattended:
        return None
    # Another task closing in the same turn never takes the reply's words.
    if not facts.holds_chat_facts:
        return None
    try:
        offer = repeat_offer(reply_end(rows, after_sequence=task.last_sequence))
        return _step(offer, task) if offer is not None else None
    except Exception:
        logger.exception(f"Task {task.id[:8]}: could not read the reply's repeat")
        return None


def reply_step_event(turn_id: str | None) -> ExpertTaskEventDraft:
    """The step's ``next_step_offered`` event, credited to the keeper."""
    return ExpertTaskEventDraft(
        kind="next_step_offered",
        level=1,
        turn_id=turn_id,
        data={"repeats": True, "by": "keeper", "from": "reply"},
    )


async def offer_from_reply(
    read: ChatRead, *, after_sequence: int, turn_id: str | None
) -> None:
    """In a chat with no open task of its own, the repeat its reply (the
    rows after *after_sequence*) ends by offering, on the task
    ``task_for_step`` picks. Never raises."""
    try:
        offer = repeat_offer(reply_end(read.rows, after_sequence=after_sequence))
        if offer is None:
            return
        # The step goes on a teammate's task, whose card speaks as the
        # teammate: Otto's own sentence ("Want your expert to ...") would not,
        # so the row asks in the server's words for the same cron.
        offer = offer.model_copy(update={"ask": server_ask(offer.cron)})
        session = read.session
        task = await task_for_step(session.user_id, session.session_id)
        await _store(task, offer, turn_id)
    except Exception:
        logger.exception("Task keeper: could not offer the reply's repeat")


async def _store(
    task: ExpertTask | None, offer: ReplyOffer, turn_id: str | None
) -> None:
    """The offer as *task*'s step, version-checked, once more on a lost
    write, while its step is one the reply may replace."""
    db = expert_tasks_db()
    for _ in range(2):
        if task is None or not await _replaceable(task):
            return
        step = _step(offer, task)
        if step is None:
            return
        # Seen as it finished means it closed with nothing to show; the
        # repeat is something to show, so the result is new again.
        quiet = task.seen_at is not None and task.seen_at == task.finished_at
        written = await db.update_expert_task(
            task.id,
            task.user_id,
            expected_version=task.version,
            changes=ExpertTaskChanges(
                next_step=step, clear=frozenset({"seen_at"} if quiet else ())
            ),
            events=[reply_step_event(turn_id)],
        )
        if written is not None:
            return
        task = await db.get_expert_task(task.id, task.user_id)
    logger.info("Task keeper: the reply's repeat lost its write twice")


async def _replaceable(task: ExpertTask) -> bool:
    """Whether the reply's repeat may go on *task*: it has no step, or a
    one-time step still offered that the keeper wrote."""
    step = task.next_step
    if step is None:
        return True
    if step.state != "offered" or step.cron is not None:
        return False
    events = await expert_tasks_db().list_task_events(
        task.id, task.user_id, limit=_EVENTS_READ
    )
    offered = [event for event in events if event.kind == "next_step_offered"]
    return bool(offered) and offered[-1].data.get("by") == "keeper"


def _step(offer: ReplyOffer, task: ExpertTask) -> ExpertTaskNextStep | None:
    """The step for *offer* on *task*, by the checks every step passes. Its
    title is the task's own, in the person's words, so a short form they
    wrote ("Weekly KPI report") still gets the row; None (logged) otherwise,
    and for a task whose title names no work yet."""
    if task.title in _PLACEHOLDER_TITLES:
        logger.info(f"Task {task.id[:8]}: the reply's repeat has no row (no title)")
        return None
    step, problem = next_step_from(
        {
            "ask": offer.ask,
            # The server's words for the cron replace it.
            "button": "Yes",
            "title": trim_words(task.title, NEXT_STEP_LIMITS["title"]),
            "prompt": f"Do “{task.title}” again, the same way as last time.",
            "cron": offer.cron,
        },
        own_title=True,
    )
    if step is None:
        logger.info(f"Task {task.id[:8]}: the reply's repeat has no row ({problem})")
    return step
