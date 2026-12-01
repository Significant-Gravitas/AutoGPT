"""How an onboarding interview ends.

The typed interview's ending follows the person's screen: the browser shows
the coverage meter on a narrow screen and the profile card on a wide one,
and says which with each start (``InterviewStartRequest.screen_ending``).
The server keeps that for the interview and stamps it when the interview
closes, so analysis can split by it; it reads no experiment.

Every voice call ends on the profile card (``VOICE_ENDING``), which its
start token carries to the call's record, so analysis can split calls from
typed interviews by it.

The endings are frontend: every interview is handed off to the onboarding
pipeline as it closes, whatever its ending. A profile card's edits reach the
take afterwards, as a correction of it (``interview.correct_the_take``).
"""

import logging
from enum import Enum

from backend.data.redis_client import get_redis_async
from backend.util.feature_flag import Flag, evaluate_feature_flag

logger = logging.getLogger(__name__)


class InterviewEnding(str, Enum):
    """The endings, by the names the frontend and the stamps use."""

    PROFILE_CARD = "02-profile-card"
    COVERAGE_RING = "06-coverage-ring"


# The ending every voice call is stamped with.
VOICE_ENDING = InterviewEnding.PROFILE_CARD

# The endings the typed interview offers.
TEXT_ENDINGS = frozenset({InterviewEnding.PROFILE_CARD, InterviewEnding.COVERAGE_RING})


# --- A tester's pick ---------------------------------------------------------
#
# With the picker flag on, a tester picks the typed interview's ending on the
# step, and the start request carries the pick. A pick that is a typed ending
# wins over the screen's ending.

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


def fits_text(pick: str | None) -> bool:
    """Whether *pick* is an ending the typed interview offers."""
    return pick in {ending.value for ending in TEXT_ENDINGS}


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
        if pick is not None and fits_text(pick):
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
    if not fits_text(pick) or not await picker_enabled(user_id):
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
        if ending is not None and fits_text(ending):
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
    return ending if fits_text(ending) else None
