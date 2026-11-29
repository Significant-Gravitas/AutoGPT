"""The read-only lookups an onboarding interview may make, and their limits.

The typed interview may read a public page the person names as their own
(``web_fetch``) and check whether the platform connects to a tool they named
(``find_capability``). Neither costs a model call or a paid API. The limits
are held here in code, per interview, never in the prompt: a call past a
limit is answered with a short refusal telling Otto to carry on without it.
Other chats are unaffected.
"""

import logging
import re
from urllib.parse import urlsplit

from backend.copilot.expert_kickoff import is_hidden_chat_message
from backend.copilot.model import ONBOARDING_INTERVIEW_KIND, ChatSession
from backend.copilot.onboarding_interview import (
    onboarding_interview_kickoff_message_id,
)
from backend.copilot.service import split_leading_server_blocks
from backend.data.redis_client import get_redis_async
from backend.data.redis_helpers import incr_with_ttl

from .models import ErrorResponse

logger = logging.getLogger(__name__)

# Lookups per interview, by tool.
INTERVIEW_LOOKUP_LIMITS: dict[str, int] = {"web_fetch": 2, "find_capability": 3}

# ``web_fetch`` in an interview: its whole request, and the text it returns.
INTERVIEW_FETCH_TIMEOUT_S = 6
INTERVIEW_FETCH_MAX_CHARS = 6_000

# What an interview's fetch returns beside the text, each cut to its length.
INTERVIEW_FETCH_TITLE_CHARS = 200
INTERVIEW_FETCH_URL_CHARS = 300
INTERVIEW_FETCH_CONTENT_TYPE_CHARS = 100

# ``find_capability`` in an interview: the matches it names.
INTERVIEW_CAPABILITY_MATCHES = 5

_COUNT_KEY = "copilot:interview_lookups:{session_id}:{tool}"
# Longer than any interview stays open.
_COUNT_TTL_S = 7 * 24 * 3600

LOOKUP_REFUSED = "interview_lookup_refused"
PAGE_NOT_NAMED = "interview_page_not_named"

PAGE_NOT_NAMED_MESSAGE = "Only a page they named can be read. Carry on without it."
PAGE_UNREADABLE_MESSAGE = "That page can't be read. Carry on without it."
PAGE_FAILED_MESSAGE = "That page couldn't be read. Carry on without it."

# A host as someone types it, with or without a scheme. Not after "@", so an
# email address names no page.
_TYPED_HOST_RE = re.compile(
    r"(?<![@\w.-])(?:https?://)?((?:[\w-]+\.)+[^\W\d_]{2,})(?![\w-])",
    re.IGNORECASE,
)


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
    """What a refused lookup tells Otto. Wholly the platform's words."""
    return interview_refusal(
        session,
        "No more lookups in this interview. Carry on without it.",
        LOOKUP_REFUSED,
    )


def interview_refusal(session: ChatSession, message: str, error: str) -> ErrorResponse:
    """A refused or failed lookup in an interview, in the platform's words
    only, so it carries nothing from outside."""
    return ErrorResponse(
        message=message, error=error, session_id=session.session_id
    ).from_outside()


def _normal_host(host: str) -> str:
    host = host.strip().rstrip(".").lower()
    return host.removeprefix("www.")


def host_of(url: str) -> str | None:
    """The host *url* names, normalised; None when it names none."""
    url = url.strip()
    if "://" not in url:
        url = f"http://{url}"
    try:
        host = urlsplit(url).hostname
    except ValueError:
        return None
    return _normal_host(host) if host else None


def _typed_text(session: ChatSession) -> list[str]:
    """What the person typed in *session*: their own messages, without the
    hidden kickoff or any block the server put in front of their words."""
    kickoff_id = onboarding_interview_kickoff_message_id(
        session.user_id, session.session_id
    )
    return [
        split_leading_server_blocks(message.content)[1]
        for message in session.messages
        if message.role == "user"
        and message.content
        and message.id != kickoff_id
        and not is_hidden_chat_message(message.metadata)
    ]


def page_was_named(session: ChatSession, url: str) -> bool:
    """Whether the host of *url* appears in a message the person typed in
    this interview. Hosts compare without case, and ``www.`` names the same
    host as the bare domain."""
    host = host_of(url)
    if not host:
        return False
    return any(
        _normal_host(match) == host
        for text in _typed_text(session)
        for match in _TYPED_HOST_RE.findall(text)
    )
