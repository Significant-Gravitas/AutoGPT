"""How an onboarding interview ends.

The typed interview's ending names the person's screen layout while the
interview runs: the browser shows the coverage meter above the text box on
a narrow screen and the profile panel beside the chat on a wide one, and
says which with each start (``InterviewStartRequest.screen_ending``). Both
layouts end on the profile card. The server keeps the name for the
interview and stamps it when the interview closes, so analysis can split by
it; it reads no experiment.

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

logger = logging.getLogger(__name__)


class InterviewEnding(str, Enum):
    """The endings, by the names the frontend and the stamps use."""

    PROFILE_CARD = "02-profile-card"
    COVERAGE_RING = "06-coverage-ring"


# The ending every voice call is stamped with.
VOICE_ENDING = InterviewEnding.PROFILE_CARD

# The endings the typed interview offers.
TEXT_ENDINGS = frozenset({InterviewEnding.PROFILE_CARD, InterviewEnding.COVERAGE_RING})


# The screen's ending is kept until the interview closes, one key per
# interview.
_SCREEN_ENDING_KEY = "onboarding:interview:screen_ending:{session_id}"
_KEPT_TTL_S = 7 * 24 * 3600


def fits_text(ending: str | None) -> bool:
    """Whether *ending* is an ending the typed interview offers."""
    return ending in {arm.value for arm in TEXT_ENDINGS}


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
