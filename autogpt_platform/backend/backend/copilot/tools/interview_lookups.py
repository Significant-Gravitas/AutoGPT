"""The read-only lookups an onboarding interview may make, and their limits.

The typed interview may read a public page the person names as their own
(``web_fetch``) and check whether the platform connects to a tool they named
(``find_capability``). Neither costs a model call or a paid API: the
capability search ranks the catalog locally, and the read screen hands an
interview's page read over without judging it (``gate.reads``). The limits
are held here in code, per interview, never in the prompt: a call past a
limit is answered with a short refusal telling Otto to carry on without it.
Other chats are unaffected.
"""

import functools
import logging
import re
from typing import Iterator
from urllib.parse import unquote, urlunsplit

import idna
from pydantic import BaseModel, ConfigDict

from backend.copilot.expert_kickoff import is_hidden_chat_message
from backend.copilot.model import ONBOARDING_INTERVIEW_KIND, ChatMessage, ChatSession
from backend.copilot.onboarding_interview import (
    onboarding_interview_kickoff_message_id,
)
from backend.copilot.service import split_leading_server_blocks
from backend.data.redis_client import get_redis_async
from backend.data.redis_helpers import incr_with_ttl
from backend.util.request import parse_url

from .models import ErrorResponse

logger = logging.getLogger(__name__)

# Lookups per interview, by tool.
INTERVIEW_LOOKUP_LIMITS: dict[str, int] = {"web_fetch": 2, "find_capability": 3}

# ``web_fetch`` in an interview: its whole read, the body it downloads, and
# the text it returns.
INTERVIEW_FETCH_TIMEOUT_S = 6
INTERVIEW_FETCH_MAX_CHARS = 6_000
INTERVIEW_FETCH_MAX_BYTES = 1_048_576

# What an interview's fetch returns beside the text, each cut to its length.
INTERVIEW_FETCH_TITLE_CHARS = 200
INTERVIEW_FETCH_URL_CHARS = 300
INTERVIEW_FETCH_CONTENT_TYPE_CHARS = 100

# ``find_capability`` in an interview: the matches it names, and the query
# it takes, cut to this length.
INTERVIEW_CAPABILITY_MATCHES = 5
INTERVIEW_CAPABILITY_QUERY_CHARS = 200

_COUNT_KEY = "copilot:interview_lookups:{session_id}:{tool}"
# Longer than any interview stays open.
_COUNT_TTL_S = 7 * 24 * 3600

LOOKUP_REFUSED = "interview_lookup_refused"
PAGE_NOT_NAMED = "interview_page_not_named"

PAGE_NOT_NAMED_MESSAGE = "Only a page they named can be read. Carry on without it."
PAGE_UNREADABLE_MESSAGE = "That page can't be read. Carry on without it."
PAGE_FAILED_MESSAGE = "That page couldn't be read. Carry on without it."

# The answer a question card sends (``buildAnswersMessage`` in the frontend):
# it quotes Otto's questions and option labels around the person's picks.
_CARD_ANSWER_HEADER = "**Here are my answers:**"

# A host name as DNS bounds it: labels of at most 63 characters, at most 127
# of them and 253 characters in all.
_LABEL = r"[^\W_](?:[\w-]{0,61}[^\W_])?"
_DOMAIN = rf"(?:{_LABEL}\.){{1,126}}[^\W\d_]{{2,63}}"
_MAX_HOST_CHARS = 253
# An address as someone types it: a domain, with or without a scheme, then
# any port, path and query.
_TYPED_ADDRESS_RE = re.compile(
    rf"(?:https?://)?{_DOMAIN}(?::\d{{1,5}})?(?:[/?#]\S*)?", re.IGNORECASE
)
# Every domain anywhere in a text, however it is surrounded. A match starts
# only where a host name can: at the start of a run of name characters or
# after a dot, with the hyphens and underscores no label starts with cut off.
_ANY_DOMAIN_RE = re.compile(rf"(?:^|(?<=\.)){_DOMAIN}", re.IGNORECASE)
_LABEL_LEAD_RE = re.compile(r"(?:^|(?<=\.))[-_]+")
_NAME_RUN_RE = re.compile(r"[\w.-]+")
_HAS_ENDING_RE = re.compile(r"\.[^\W\d_]{2}")
# What a queued message carries after the person's words from its request's
# page context (``pending_messages.pending_message_text``).
_PAGE_CONTEXT_TAIL_RE = re.compile(r"\n\n\[(?:Page URL: |Page content\]\n)")
_LEADING_PUNCTUATION = "([{<\"'"
_TRAILING_PUNCTUATION = ".,;:!?)]}>\"'"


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


class TypedAddress(BaseModel):
    """An address the person typed: *url* is what an interview reads, built
    from their text alone; *key* is what a requested address must equal."""

    model_config = ConfigDict(frozen=True)

    url: str
    host: str
    key: tuple[str, int | None, str, str]


def _host_key(host: str) -> str:
    host = host.strip().rstrip(".").lower().removeprefix("www.")
    try:
        return idna.encode(host, uts46=True).decode("ascii")
    except (idna.IDNAError, UnicodeError):
        return host


def parse_address(text: str) -> TypedAddress | None:
    """*text* as one address, read by the request helper's own parser with
    ``https`` by default; None when it is not one plain web address."""
    text = text.strip()
    if not text or "\\" in text or "@" in text:
        return None
    if "://" not in text:
        text = f"https://{text}"
    try:
        parsed = parse_url(text)
        port = parsed.port
    except ValueError:
        return None
    if (
        parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
    ):
        return None
    host = parsed.hostname.rstrip(".")
    netloc = host if port is None else f"{host}:{port}"
    url = urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, ""))
    key = (_host_key(host), port, parsed.path.rstrip("/"), parsed.query)
    return TypedAddress(url=url, host=key[0], key=key)


def _addresses_in(text: str) -> list[TypedAddress]:
    found = []
    for token in text.split():
        token = token.lstrip(_LEADING_PUNCTUATION).rstrip(_TRAILING_PUNCTUATION)
        if not _TYPED_ADDRESS_RE.fullmatch(token):
            continue
        address = parse_address(token)
        if address is not None:
            found.append(address)
    return found


def _strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def domains_in(text: str) -> Iterator[str]:
    """Every domain in *text*, in time linear in its length."""
    for run in _NAME_RUN_RE.findall(text):
        if not _HAS_ENDING_RE.search(run):
            continue
        for piece in _LABEL_LEAD_RE.split(run):
            for match in _ANY_DOMAIN_RE.findall(piece):
                if len(match) <= _MAX_HOST_CHARS:
                    yield match


@functools.lru_cache(maxsize=512)
def _hosts_in_text(text: str) -> frozenset[str]:
    """The hosts *text* names, as written and percent-decoded. A row's text
    never changes, so each is read once however often the interview looks."""
    return frozenset(
        _host_key(match) for form in {text, unquote(text)} for match in domains_in(form)
    )


def _hosts_in(message: ChatMessage) -> set[str]:
    hosts: set[str] = set()
    for text in _strings(message.model_dump(mode="json")):
        # Only a string that can hold a host is read, or kept: a row's time
        # and its ids hold none.
        if "%" in text or _HAS_ENDING_RE.search(text):
            hosts |= _hosts_in_text(text)
    return hosts


def _typed_words(session: ChatSession, message: ChatMessage) -> str | None:
    """The words the person typed in *message*; None when it is not a
    message they typed: Otto's, a tool's, the hidden kickoff, one sent from
    another session, or a question card's answer. Blocks the server put in
    front of their words are cut, and so is a page's context after them."""
    if message.role != "user":
        return None
    kickoff_id = onboarding_interview_kickoff_message_id(
        session.user_id, session.session_id
    )
    if (
        not message.content
        or message.id == kickoff_id
        or is_hidden_chat_message(message.metadata)
        or (message.metadata or {}).get("from_session_id")
    ):
        return ""
    words = split_leading_server_blocks(message.content)[1]
    if words.lstrip().startswith(_CARD_ANSWER_HEADER):
        return ""
    return _PAGE_CONTEXT_TAIL_RE.split(words, maxsplit=1)[0]


def typed_addresses(session: ChatSession) -> list[TypedAddress]:
    """The addresses the person typed in *session*, first-typed first. One
    counts only if neither it nor its host showed earlier in anything Otto
    produced: his replies, his tool calls, or a tool's result."""
    produced: set[str] = set()
    addresses: dict[tuple, TypedAddress] = {}
    for message in session.messages:
        words = _typed_words(session, message)
        if words is None:
            produced |= _hosts_in(message)
            continue
        for address in _addresses_in(words):
            if address.key not in addresses and address.host not in produced:
                addresses[address.key] = address
    return list(addresses.values())


def select_typed_address(session: ChatSession, url: str) -> TypedAddress | None:
    """The person's address that *url* picks: the one it equals apart from
    scheme, ``www.``, a trailing slash and the host's case, or, when *url*
    names only a host, the one address they typed on it. None otherwise."""
    wanted = parse_address(url)
    if wanted is None:
        return None
    addresses = typed_addresses(session)
    for address in addresses:
        if address.key == wanted.key:
            return address
    if wanted.key[1:] == (None, "", ""):
        on_host = [a for a in addresses if a.host == wanted.host]
        if len(on_host) == 1:
            return on_host[0]
    return None


def same_host(url: str, address: TypedAddress) -> str | None:
    """*url*, parsed as a request would read it, when it stays on
    *address*'s host without userinfo and never drops from ``https`` to
    ``http``; None otherwise."""
    try:
        parsed = parse_url(url)
        port = parsed.port
    except ValueError:
        return None
    if (
        "@" in parsed.netloc
        or parsed.scheme not in ("http", "https")
        or not parsed.hostname
        or _host_key(parsed.hostname) != address.host
        or port != address.key[1]
        or (address.url.startswith("https:") and parsed.scheme != "https")
    ):
        return None
    return parsed.geturl()
