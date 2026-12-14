"""What the person's typed interview has heard so far, for its ending
screens.

Read with the shared extraction (``onboarding_interview_details``) on the
platform's Gemini key, on the same lite model the voice relay reads a call's
with. Each read is kept per interview and per count of the person's turns,
an empty one too, and the model is asked at most ``MAX_READS_PER_TURN`` times
for one count however many reads arrive at once: a counter per count of
turns is taken before each model call. So the model is asked at most that
many times per turn of the person's, and the person's interview turn budget
(``rate_limit.enforce_interview_turn_budget``) bounds their turns across
every interview they hold, one started over included. Each
call's tokens go to the platform cost log, on the platform's account.

Each read starts from the profile's rows as they stand: the rows the person
confirmed on screen when they have, else the latest read that filled any.
A read that comes back empty or fails never takes that one's place.
"""

import asyncio
import json
import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from google.genai import Client as GeminiClient

from backend.api.features.onboarding_dump.interview import (
    CONFIRMED_PROFILE_KEY,
    _kept_profile,
    interview_transcript,
)
from backend.copilot.expert_kickoff import is_hidden_chat_message
from backend.copilot.model import ChatSession
from backend.copilot.onboarding_interview_details import (
    DetailsRead,
    InterviewDetails,
    ProfileRows,
    extract_details,
    rows_of,
    rows_text,
)
from backend.copilot.token_tracking import persist_and_record_usage
from backend.data.redis_client import AsyncRedisClient, get_redis_async
from backend.data.redis_helpers import incr_with_ttl
from backend.util.settings import Settings
from backend.voice_relay.config import DETAILS_MODEL, price_of

Client: type["GeminiClient"] | None = None

logger = logging.getLogger(__name__)
settings = Settings()

_CACHE_KEY = "onboarding:interview:details:{session_id}:{turns}"
_READS_KEY = "onboarding:interview:details_reads:{session_id}:{turns}"
# The latest read that filled any row, which the next read starts from.
_LATEST_KEY = "onboarding:interview:details_latest:{session_id}"
_CACHE_TTL_S = 24 * 3600
# An empty read is kept for a while, so a turn whose read came back empty is
# not read again on every request.
_EMPTY_TTL_S = 10 * 60
MAX_READS_PER_TURN = 2
READ_TIMEOUT_S = 8.0
BLOCK_NAME = "onboarding:interview_details"
COST_SOURCE = "onboarding_interview_details"


def interview_lines(session: ChatSession) -> list[tuple[str, str]]:
    """The interview as the extraction reads it: each of the person's
    messages whole, in their own words as the hand-off takes them, between
    Otto's replies."""
    lines: list[tuple[str, str]] = []
    for message in session.messages:
        if is_hidden_chat_message(message.metadata):
            continue
        if message.role == "assistant" and (message.content or "").strip():
            lines.append(("otto", message.content or ""))
        elif message.role == "user":
            own = interview_transcript([message]).strip()
            if own:
                lines.append(("user", own))
    return lines


async def read_interview_details(session: ChatSession) -> InterviewDetails | None:
    """The details of the interview *session* as it stands; None before the
    person has said anything, without a Gemini key, when the read comes back
    empty, and once this turn's reads are used up with none kept."""
    lines = interview_lines(session)
    turns = sum(1 for who, _ in lines if who == "user")
    if turns == 0 or not settings.secrets.gemini_api_key:
        return None
    keys = {"session_id": session.session_id, "turns": turns}
    cache_key = _CACHE_KEY.format(**keys)
    redis = await get_redis_async()
    try:
        cached = await redis.get(cache_key)
    except Exception as exc:
        logger.warning(f"Interview details cache unreadable: {type(exc).__name__}")
        return None
    if cached is not None:
        return _kept(cached)
    try:
        reads = await incr_with_ttl(redis, _READS_KEY.format(**keys), _CACHE_TTL_S)
    except Exception as exc:
        logger.warning(f"Interview details reads uncounted: {type(exc).__name__}")
        return None
    if reads > MAX_READS_PER_TURN:
        return None
    rows = await _rows_so_far(redis, session.session_id)
    details = await _read(session, lines, rows)
    try:
        await redis.set(
            cache_key,
            json.dumps(details.model_dump(mode="json") if details else None),
            ex=_CACHE_TTL_S if details else _EMPTY_TTL_S,
            # An empty read never takes the place of one already kept.
            nx=details is None,
        )
    except Exception as exc:
        logger.warning(f"Interview details not cached: {type(exc).__name__}")
    await _keep_latest(redis, session.session_id, details)
    return details


async def _rows_so_far(redis: AsyncRedisClient, session_id: str) -> ProfileRows | None:
    """The rows a read of *session_id* starts from: those the person
    confirmed, else the latest read that filled any; None with neither, or
    while they cannot be read."""
    try:
        confirmed = _kept_profile(
            await redis.get(CONFIRMED_PROFILE_KEY.format(session_id=session_id))
        )
        if confirmed is not None and not confirmed.is_empty():
            return ProfileRows(
                work=confirmed.work,
                customers=confirmed.customers,
                team=confirmed.team,
                time=confirmed.time,
                tools=confirmed.tools,
            )
        latest = await redis.get(_LATEST_KEY.format(session_id=session_id))
    except Exception as exc:
        logger.warning(f"Interview rows so far unreadable: {type(exc).__name__}")
        return None
    return rows_of(_kept(latest)) if latest is not None else None


async def _keep_latest(
    redis: AsyncRedisClient, session_id: str, details: InterviewDetails | None
) -> None:
    """Keep *details* as the read the next one starts from, unless it fills
    no row."""
    if details is None or not rows_text(rows_of(details)):
        return
    try:
        await redis.set(
            _LATEST_KEY.format(session_id=session_id),
            details.model_dump_json(),
            ex=_CACHE_TTL_S,
        )
    except Exception as exc:
        logger.warning(f"Interview details not kept: {type(exc).__name__}")


def _kept(cached: str | bytes) -> InterviewDetails | None:
    try:
        value = json.loads(cached)
        return None if value is None else InterviewDetails.model_validate(value)
    except Exception:
        logger.warning("Interview details kept in the cache could not be read")
        return None


async def _read(
    session: ChatSession, lines: list[tuple[str, str]], rows: ProfileRows | None
) -> InterviewDetails | None:
    client_cls = Client
    if client_cls is None:
        from google.genai import Client as client_cls

        from backend.util.metrics import enable_sentry_sdk_integration

        enable_sentry_sdk_integration("google_genai")

    client = client_cls(api_key=settings.secrets.gemini_api_key)
    try:
        read = await asyncio.wait_for(
            extract_details(client, model=DETAILS_MODEL, lines=lines, rows=rows),
            timeout=READ_TIMEOUT_S,
        )
    except Exception as exc:
        logger.warning(f"Interview details not read: {type(exc).__name__}")
        return None
    await _log_cost(session, read)
    return read.details


async def _log_cost(session: ChatSession, read: DetailsRead) -> None:
    """The read's tokens on the platform cost log, on the platform's
    account: the interview comes before any plan."""
    price = price_of(DETAILS_MODEL)
    usd = read.tokens_in * price.per_token(
        "text_in"
    ) + read.tokens_out * price.per_token("text_out")
    try:
        await persist_and_record_usage(
            session=None,
            user_id=session.user_id,
            prompt_tokens=read.tokens_in,
            completion_tokens=read.tokens_out,
            log_prefix="[InterviewDetails]",
            cost_usd=usd,
            model=DETAILS_MODEL,
            provider="google",
            block_name_override=BLOCK_NAME,
            extra_metadata={
                "source": COST_SOURCE,
                "session_id": session.session_id,
            },
            charge_plan=False,
        )
    except Exception as exc:
        logger.warning(f"Interview details cost not logged: {type(exc).__name__}")
