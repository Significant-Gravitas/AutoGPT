"""How an onboarding interview ends.

The typed interview's ending follows the person's screen: the browser shows
the coverage meter on a narrow screen and the profile card on a wide one,
and says which with each start (``InterviewStartRequest.screen_ending``).
The server keeps that for the interview and stamps it when the interview
closes, so analysis can split by it; it reads no experiment.

The voice call's ending is an arm of a PostHog multivariate flag
(``Experiment.ONBOARDING_INTERVIEW_ENDING_VOICE``), read through
``backend.data.experiments``, which stores it on first read: it stays the
same whether or not the browser may report analytics, and the
``analytics.*`` views split by it.

The endings are frontend: every interview is handed off to the onboarding
pipeline as it closes, whatever its arm. A profile card's edits reach the
take afterwards, as a correction of it (``interview.correct_the_take``).
"""

import logging
from enum import Enum
from typing import Literal

from backend.data import experiments
from backend.data.experiments import Experiment
from backend.data.redis_client import get_redis_async
from backend.util.feature_flag import Flag, evaluate_feature_flag

logger = logging.getLogger(__name__)

InterviewMode = Literal["text", "voice"]


class InterviewEnding(str, Enum):
    """The endings; each value is the variant key of the PostHog flag."""

    PROFILE_CARD = "02-profile-card"
    COVERAGE_RING = "06-coverage-ring"


VOICE_ENDING_EXPERIMENT = Experiment.ONBOARDING_INTERVIEW_ENDING_VOICE

# The endings each mode offers: the ones that fit that mode.
MODE_ENDINGS: dict[InterviewMode, frozenset[InterviewEnding]] = {
    "text": frozenset({InterviewEnding.PROFILE_CARD, InterviewEnding.COVERAGE_RING}),
    "voice": frozenset({InterviewEnding.PROFILE_CARD}),
}


async def assigned_ending(user_id: str) -> str | None:
    """*user_id*'s arm of the voice call's ending experiment, read
    server-side.

    ``None`` while they are not enrolled, and when the arm cannot be read: an
    experiment never holds up a call, which then ends as an unenrolled one
    does.
    """
    try:
        assignment = await experiments.assign(user_id, VOICE_ENDING_EXPERIMENT)
    except Exception:
        logger.warning(
            f"Onboarding interview ending not assigned for user {user_id}",
            exc_info=True,
        )
        return None
    if assignment is None:
        return None
    if not fits_mode(assignment.variant, "voice"):
        logger.warning(
            f"Onboarding interview ending {assignment.variant!r} does not fit "
            "the voice mode"
        )
    return assignment.variant


# --- A tester's pick ---------------------------------------------------------
#
# With the picker flag on, a tester picks the ending on the step, and the
# start request carries the pick. A pick that fits the mode wins over the
# screen's ending for the typed interview, and over the experiment's arm for
# a call, and is never an enrolment: the experiment is not read under it.

# The typed interview's ending is stamped when it closes, so its pick is kept
# until then, one key per person.
_TEXT_PICK_KEY = "onboarding:interview:ending_pick:{user_id}"
# And the screen's ending, one key per interview.
_SCREEN_ENDING_KEY = "onboarding:interview:screen_ending:{session_id}"
_KEPT_TTL_S = 7 * 24 * 3600


async def picker_enabled(user_id: str) -> bool:
    """Whether *user_id* may pick their interview's ending; False when the
    flag cannot be read."""
    try:
        enabled, _ = await evaluate_feature_flag(
            Flag.ONBOARDING_INTERVIEW_ENDING_PICKER, user_id, default=False
        )
    except Exception:
        logger.warning("Ending picker flag could not be read", exc_info=True)
        return False
    return bool(enabled)


def fits_mode(pick: str | None, mode: InterviewMode) -> bool:
    return pick in {ending.value for ending in MODE_ENDINGS[mode]}


async def honoured_pick(
    user_id: str, mode: InterviewMode, pick: str | None
) -> str | None:
    """*pick*, when the picker is on for *user_id* and the arm fits *mode*;
    None otherwise, and the pick is ignored."""
    if pick is None or not fits_mode(pick, mode):
        return None
    return pick if await picker_enabled(user_id) else None


async def keep_text_pick(user_id: str, pick: str | None) -> None:
    """Keep a tester's pick for their typed interview until it closes. A
    start without one, from a tester, forgets any pick kept before ("By
    screen size" in the picker); anyone else's start leaves nothing
    behind."""
    if not await picker_enabled(user_id):
        return
    key = _TEXT_PICK_KEY.format(user_id=user_id)
    try:
        redis = await get_redis_async()
        if pick is not None and fits_mode(pick, "text"):
            await redis.set(key, pick, ex=_KEPT_TTL_S)
        else:
            await redis.delete(key)
    except Exception:
        logger.warning("Ending pick not kept", exc_info=True)


async def text_pick(user_id: str) -> str | None:
    """The tester's pick their typed interview closes on: None without one,
    when it cannot be read, or once the picker is off for them."""
    try:
        redis = await get_redis_async()
        pick = await redis.get(_TEXT_PICK_KEY.format(user_id=user_id))
    except Exception as exc:
        logger.warning(f"Ending pick unreadable: {type(exc).__name__}")
        return None
    if isinstance(pick, bytes):
        pick = pick.decode()
    if not fits_mode(pick, "text") or not await picker_enabled(user_id):
        return None
    return pick


# --- The screen's ending -----------------------------------------------------


async def keep_screen_ending(session_id: str, ending: str | None) -> None:
    """Keep the ending the person's screen shows for the typed interview
    *session_id*, for its close. Each start says it again, so the last one
    before the close decides; a start that says none, or names no typed
    ending, forgets it."""
    key = _SCREEN_ENDING_KEY.format(session_id=session_id)
    try:
        redis = await get_redis_async()
        if ending is not None and fits_mode(ending, "text"):
            await redis.set(key, ending, ex=_KEPT_TTL_S)
        else:
            await redis.delete(key)
    except Exception:
        logger.warning("Screen ending not kept", exc_info=True)


async def screen_ending(session_id: str) -> str | None:
    """The ending the screen showed for the typed interview *session_id*, as
    its last start said; None when none was said or it cannot be read."""
    try:
        redis = await get_redis_async()
        ending = await redis.get(_SCREEN_ENDING_KEY.format(session_id=session_id))
    except Exception as exc:
        logger.warning(f"Screen ending unreadable: {type(exc).__name__}")
        return None
    if isinstance(ending, bytes):
        ending = ending.decode()
    return ending if fits_mode(ending, "text") else None
