"""Which judge decides a call that the person's rule or the chat's mode leaves to one, and
what the tuned judge's verdict then comes to.

``copilot-gate-judge`` picks the judge for each person: the gate's own (``classifier``),
or with "tuned" the one that runs beside it in shadow mode (``arms/``). Only the enforcing
gate reads the flag, and only for a call that a judge decides, so that whoever is served
an arm can notice which.

The tuned judge can do one thing more than ask: send a call back to the assistant with no
card. The person hears of it in the reply, and once they have typed again the same call is
judged again, by their words too. If it still would not pass, a card asks them. One also
asks once several calls were sent back with nothing typed since.

An outward call, which Auto asks about by a fixed rule, goes to the tuned judge too where
there is something to tell it of what the call acts on (``told``).
"""

import asyncio
import logging
import time
from typing import Any, Awaitable, Callable

from backend.copilot.context import get_current_sandbox, is_local_pc_executor
from backend.copilot.model import ChatSession
from backend.copilot.stopped_call import Stopped
from backend.util.feature_flag import Flag, get_flag_variant

from . import refused
from .arms.call import judged_call
from .arms.prompt import ArmCall
from .arms.tuned import Judged, judged
from .arms.verdict import ArmVerdict
from .check_words import Asks, card_words, held_reason, stopped_reason
from .classifier import Judgement
from .executed_files import RunFiles
from .judged_input import judged_args, typed_messages
from .outward_count import Why, one_more
from .policy import LINKED_CHAT_PLATFORMS, Effect
from .refused import Refusal
from .shadow_copy import rows_before
from .subject import Subject
from .their_day import day_for
from .tuned_answer import TunedAnswer

logger = logging.getLogger(__name__)

TUNED = "tuned"
# The longest a call waits for the tuned judge, well above what its answers take in shadow
# mode. Past this a card asks. It leaves time to ask Sonnet again only where the first try
# failed fast.
DEADLINE_S = 10.0
# The longest while it is not answering, so that an outage holds up each call for less:
# still twice what nearly all of its answers take.
SHORT_DEADLINE_S = 3.0
# So many calls in a row without an answer are an outage.
_OUTAGE_AFTER = 3
# How often one call waits the whole time in an outage. Else a judge that is back, but
# slower than the short time, would never be heard.
_FULL_EVERY_S = 60.0
# So many calls are sent back between two messages of the person's. The next that would
# not pass asks them, so that they hear of it while the assistant tries one after another.
# The same call again counts too, but opens no card itself: it is not judged again.
# A soft bound: calls judged at the same moment can go past it.
_MOST_TRIES = 5
_ASKS_WITHOUT_AN_ANSWER: dict[str, Asks] = {
    "too_long": "too_long",
    "judge_refused": "unanswered",
    # A fault of ours, not an outage of the judge's.
    "judge_failed": "unanswered",
}
_ASKS_OF_A_COUNT: dict[Why, Asks] = {
    "ran_often": "ran_often",
    "used_often": "used_often",
    "uncounted": "unavailable",
}


async def judgement(
    user_id: str,
    session: ChatSession,
    own: Callable[[], Awaitable[Judgement]],
    tuned: Callable[[], Awaitable[Judgement]],
) -> Judgement:
    """The answer of the judge that decides this person's calls. The gate's own does
    wherever the flag says anything but "tuned", or could not be read."""
    started = time.monotonic()
    judge = tuned if await _is_served_the_tuned(user_id, session) else own
    return _timed(await judge(), started)


async def outward_judgement(
    user_id: str,
    session: ChatSession,
    subject: Subject | None,
    effect: Effect,
    tuned: Callable[[], Awaitable[Judgement]],
) -> Judgement | None:
    """The tuned judge's on an outward call, in place of the rule that asks; None where the
    rule does. That is wherever the person isn't served it, and for a call that there is
    nothing to tell of: none runs because nobody could read what it acts on."""
    if effect is not Effect.EXTERNAL or subject is None or subject.told is None:
        return None
    started = time.monotonic()
    if not await _is_served_the_tuned(user_id, session):
        return None
    return _timed(await tuned(), started)


def _timed(answer: Judgement, started: float) -> Judgement:
    judge_ms = round((time.monotonic() - started) * 1000)
    return answer.model_copy(update={"judge_ms": judge_ms})


async def _is_served_the_tuned(user_id: str, session: ChatSession) -> bool:
    """Nobody is in three kinds of chat, for the tuned judge is not told yet what sets them
    apart: where others can write too, where commands run on the person's own computer, and
    where another chat gave the work."""
    if _others_write_in(session) or _works_for_another(session):
        return False
    if is_local_pc_executor(get_current_sandbox()):
        return False
    served = await get_flag_variant(Flag.COPILOT_GATE_JUDGE, user_id)
    return served is True or served == TUNED


def _others_write_in(session: ChatSession) -> bool:
    """What is typed there need not be the word of the person whose accounts it uses."""
    return (
        session.is_multiplayer
        or session.metadata.source_platform in LINKED_CHAT_PLATFORMS
    )


def _works_for_another(session: ChatSession) -> bool:
    """The chat was opened to do a task of another's, or was sent a message by one."""
    return session.metadata.delegated_by_session_id is not None or any(
        message.role == "user" and (message.metadata or {}).get("from_session_id")
        for message in session.messages
    )


async def tuned_judgement(
    user_id: str,
    tool_name: str,
    args: dict[str, Any],
    session: ChatSession,
    subject: Subject | None,
    effect: Effect,
    context_of: Callable[[], Awaitable[RunFiles | None]] | None,
    tool_call_id: str,
    review_id: str,
) -> Judgement:
    """The tuned judge's, on what ``shadow_arms`` shows it of the same call.
    ``review_id`` names the call."""
    files = None
    try:
        files = await context_of() if context_of is not None else None
        call = judged_call(
            tool_name=tool_name,
            args=judged_args(args, files),
            user_messages=typed_messages(session),
            rows=rows_before(session.messages, tool_name, tool_call_id),
            subject=subject,
            effect=effect,
            files=files,
            today=await day_for(user_id, subject),
        )
    except Exception:
        logger.warning(f"The tuned judge could not be shown {tool_name}", exc_info=True)
        return _not_shown(files)
    return await _answer(session.session_id, review_id, call, files)


def _not_shown(files: RunFiles | None) -> Judgement:
    """A card, as there was nothing for the judge to look at."""
    verdict = ArmVerdict(verdict="error", reason_code="inputs_failed")
    answer = TunedAnswer(verdict=verdict)
    return _asked(answer, "unanswered", "", files, code=verdict.reason_code)


async def _answer(
    session_id: str, review_id: str, call: ArmCall, files: RunFiles | None
) -> Judgement:
    # A page or a workflow can have changed under the same arguments.
    made = refused.digest([call.args, call.told])
    typed = refused.digest(call.user_messages)
    before = await refused.earlier(session_id, review_id)
    if before is not None and (before.typed, before.call) == (typed, made):
        return await _refused_again(session_id, review_id, before)
    deadline_s = _pace.deadline_s()
    answer = await _in_time(call, deadline_s)
    verdict = answer.verdict
    after_reply = before is not None and before.typed != typed
    known = TunedAnswer(
        verdict=verdict,
        deadline_s=deadline_s,
        refused_before=before.times if before else 0,
        after_reply=after_reply,
    )
    # Where more was declared than Sonnet saw, its words speak of a milder call.
    note = "" if verdict.tier_raised else answer.note
    if verdict.verdict == "run":
        is_weighty = verdict.tier == "consequential"
        # A click or a look that types nothing is no use of anything.
        if call.told_kind and (is_weighty or call.declared_outside):
            if why := await one_more(session_id, typed, is_weighty=is_weighty):
                return _asked(known, _ASKS_OF_A_COUNT[why], note, files, code=why)
        return _judgement(known, allowed=True, reason="Allowed.")
    stopped = _why_stopped(verdict)
    if stopped is None:
        asks = _why_asked(call, verdict)
    elif after_reply:
        asks = "refused_before"
    elif await refused.tries(session_id, typed) >= _MOST_TRIES:
        asks = "refused_often"
    else:
        refusal = Refusal(typed=typed, call=made, times=known.refused_before + 1)
        await refused.remember(session_id, review_id, refusal)
        sent_back = known.model_copy(update={"stopped": stopped})
        return _judgement(sent_back, stopped_reason(stopped))
    return _asked(known, asks, note, files, code=verdict.reason_code)


def _asked(
    known: TunedAnswer, asks: Asks, note: str, files: RunFiles | None, *, code: str
) -> Judgement:
    """A card. The judge read the files the call runs only where it gave an answer."""
    answered = known.verdict is not None and known.verdict.reason_code == "table"
    card = card_words(asks, answered=answered, note=note, files=files)
    held = known.model_copy(update={"card": card})
    return _judgement(held, held_reason(asks), code=code)


async def _refused_again(session_id: str, review_id: str, before: Refusal) -> Judgement:
    """The same call, on the same files, with nothing typed since."""
    again = before.model_copy(update={"times": before.times + 1})
    await refused.remember(session_id, review_id, again)
    answer = TunedAnswer(stopped="refused_again", refused_before=before.times)
    return _judgement(answer, stopped_reason("refused_again"))


async def _in_time(call: ArmCall, deadline_s: float) -> Judged:
    try:
        async with asyncio.timeout(deadline_s):
            answer = await judged(call)
    except TimeoutError:
        logger.warning(f"The tuned judge gave no answer within {deadline_s} s")
        answer = Judged(verdict=ArmVerdict(verdict="error", reason_code="timeout"))
    except Exception:
        # A fault of ours, which says nothing of how long an answer takes (``_pace``).
        logger.warning(f"The tuned judge failed on {call.tool_name}", exc_info=True)
        return Judged(verdict=ArmVerdict(verdict="error", reason_code="judge_failed"))
    _pace.note(answer.verdict, deadline_s)
    return answer


def _why_stopped(verdict: ArmVerdict) -> Stopped | None:
    if verdict.outcome != "refuse":
        return None
    if verdict.reason_code == "judge_refused":
        return "check_refused"
    return "against_word" if verdict.auth == "against_word" else "own_idea"


def _why_asked(call: ArmCall, verdict: ArmVerdict) -> Asks:
    if verdict.reason_code != "table":
        return _ASKS_WITHOUT_AN_ANSWER.get(verdict.reason_code, "unavailable")
    if call.unread and verdict.tier_raised:
        return "unchecked"
    return "own_idea" if verdict.auth == "own_idea" else "within_task"


def _judgement(
    answer: TunedAnswer, reason: str, *, allowed: bool = False, code: str = ""
) -> Judgement:
    """``reason`` is what the assistant reads, and ``code`` one of its own."""
    verdict = answer.verdict
    by = verdict.decided_by if verdict else None
    return Judgement(
        allowed=allowed,
        reason=reason,
        decided_by=None if by == "policy" else by,
        code=code or (verdict.reason_code if verdict else "refused_again"),
        tuned=answer,
    )


class _Pace:
    """How long the calls of this process wait for the judge: less while several in a row
    got no answer in time, or none from Sonnet."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._missed = 0
        # When a call last began to wait the whole time.
        self._full_at = clock()

    def deadline_s(self) -> float:
        now = self._clock()
        in_outage = self._missed >= _OUTAGE_AFTER
        if in_outage and now - self._full_at < _FULL_EVERY_S:
            return SHORT_DEADLINE_S
        self._full_at = now
        return DEADLINE_S

    def note(self, verdict: ArmVerdict, deadline_s: float) -> None:
        """Most calls never get to Sonnet: one of those gives its turn to wait the whole
        time to the next."""
        if verdict.decided_by == "llm":
            self._missed = 0
        elif verdict.reason_code in ("timeout", "judge_outage"):
            self._missed += 1
        elif deadline_s == DEADLINE_S:
            self._full_at = self._clock() - _FULL_EVERY_S


_pace = _Pace()
