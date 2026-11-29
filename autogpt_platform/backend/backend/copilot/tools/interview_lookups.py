"""The read-only lookups an onboarding interview may make, and their limits.

The typed interview may read a public page the person names as their own
(``web_fetch``) and check whether the platform connects to a tool they named
(``find_capability``). Neither costs a model call or a paid API. The limits
are held here in code, per interview, never in the prompt: a call past a
limit is answered with a short refusal telling Otto to carry on without it.
Other chats are unaffected.
"""

import logging

from backend.copilot.model import ONBOARDING_INTERVIEW_KIND, ChatSession
from backend.data.redis_client import get_redis_async
from backend.data.redis_helpers import incr_with_ttl

from .models import ErrorResponse

logger = logging.getLogger(__name__)

# Lookups per interview, by tool.
INTERVIEW_LOOKUP_LIMITS: dict[str, int] = {"web_fetch": 2, "find_capability": 3}

# ``web_fetch`` in an interview: its whole request, and the text it returns.
INTERVIEW_FETCH_TIMEOUT_S = 6
INTERVIEW_FETCH_MAX_CHARS = 6_000

# ``find_capability`` in an interview: the matches it names.
INTERVIEW_CAPABILITY_MATCHES = 5

_COUNT_KEY = "copilot:interview_lookups:{session_id}:{tool}"
# Longer than any interview stays open.
_COUNT_TTL_S = 7 * 24 * 3600

LOOKUP_REFUSED = "interview_lookup_refused"


def is_interview(session: ChatSession | None) -> bool:
    return session is not None and session.metadata.kind == ONBOARDING_INTERVIEW_KIND


async def take_interview_lookup(session: ChatSession, tool: str) -> bool:
    """Count one *tool* lookup against the interview *session*; False once
    its limit is used up, and whenever the count cannot be kept."""
    limit = INTERVIEW_LOOKUP_LIMITS[tool]
    try:
        redis = await get_redis_async()
        used = await incr_with_ttl(
            redis,
            _COUNT_KEY.format(session_id=session.session_id, tool=tool),
            _COUNT_TTL_S,
        )
    except Exception as exc:
        logger.warning(
            f"Interview lookup not counted for {session.session_id[:12]}: "
            f"{type(exc).__name__}"
        )
        return False
    return used <= limit


def lookup_refused(session: ChatSession) -> ErrorResponse:
    """What a refused lookup tells Otto."""
    return ErrorResponse(
        message="No more lookups in this interview. Carry on without it.",
        error=LOOKUP_REFUSED,
        session_id=session.session_id,
    )
