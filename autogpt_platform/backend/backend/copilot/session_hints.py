"""The recalled-memory blocks and skill hints a chat's CLI session keeps.

Each copilot turn sends its query with a ``<temporal_context>`` memory block
(``graphiti/context_marker.py``) and, on an expert, a ``<matched_skills>``
hint. The CLI records the query as sent, and the uploaded session keeps it so:
the next request then begins with the previous one, and the provider's prompt
cache holds (SECRT-4108). Every restore drops what it may not keep
(``without_stale_send_hints``): the baseline engine keeps nothing, the SDK
engine keeps a query's hints only while that cache is warm, no forget of the
user's runs, and the query was sent well after the last one ended
(``graphiti/forget_marker.py``). A query whose hints must go but cannot be
taken out stops the restore (``SessionHintsError``).
"""

import json
import logging
import re
from datetime import UTC, datetime, timedelta

from pydantic import BaseModel, ValidationError

from backend.copilot.cli_session_entry import rewrite_user_entry, user_entry_texts
from backend.copilot.graphiti.context_marker import (
    INJECTED_MEMORY_ATTRIBUTE,
    strip_injected_memory_text,
)
from backend.copilot.graphiti.forget_marker import keep_blocks_sent_after

logger = logging.getLogger(__name__)

# The CLI's cache breakpoints are ``ephemeral``: the provider keeps a prefix
# for 5 minutes after it was last read.
PROMPT_CACHE_LIFETIME = timedelta(minutes=5)

_MATCHED_SKILLS_RE = re.compile(
    r"(?:\n\n)?<matched_skills>\n"
    r"Possible procedures for this request, selected from your current skills\."
    r"(?:(?!<matched_skills>).)*?</matched_skills>",
    re.DOTALL,
)
_PROBES = (INJECTED_MEMORY_ATTRIBUTE.encode(), b"<matched_skills>")


class SessionHintsError(ValueError):
    """The session holds hints it may not keep, in a form they cannot be
    taken out of."""


async def without_stale_send_hints(
    content: bytes, user_id: str, *, keep_cached: bool
) -> bytes:
    """*content*, a CLI session file, without the hints a restore may not
    keep. With ``keep_cached`` (the SDK engine's ``--resume``), a query keeps
    its hints while the provider still caches the previous request and the
    query was sent after ``keep_blocks_sent_after``; otherwise none does.

    Raises ``SessionHintsError`` when an entry's hints must go but cannot be
    taken out, or a rewritten entry cannot be written back.
    """
    if not any(probe in content for probe in _PROBES):
        return content
    text = content.decode("utf-8", errors="surrogateescape")
    keep_after = await _keep_after(text, user_id) if keep_cached else None
    lines = [
        _without_stale_hints_in_line(line, keep_after) for line in text.split("\n")
    ]
    try:
        return "\n".join(lines).encode("utf-8", errors="surrogateescape")
    except UnicodeEncodeError as exc:
        raise SessionHintsError("a rewritten session entry is not UTF-8") from exc


def without_send_hints_in_line(line: str) -> str:
    """*line*, one CLI session entry, with the memory block and skill hint
    removed from its query; any other line comes back as it is, and so does
    one they cannot be taken out of, which the next restore refuses."""
    try:
        return _without_stale_hints_in_line(line, None)
    except SessionHintsError:
        return line


async def _keep_after(text: str, user_id: str) -> datetime | None:
    last_sent = _last_entry_time(text)
    if last_sent is None or datetime.now(UTC) - last_sent >= PROMPT_CACHE_LIFETIME:
        return None
    return await keep_blocks_sent_after(user_id)


def _last_entry_time(text: str) -> datetime | None:
    """When the CLI last wrote an entry with a time, the previous request's
    answer; ``None`` when no entry carries one."""
    for line in reversed(text.splitlines()):
        stamp = _entry_time(line)
        if stamp is not None:
            return stamp
    return None


def _without_stale_hints_in_line(line: str, keep_after: datetime | None) -> str:
    if INJECTED_MEMORY_ATTRIBUTE not in line and "<matched_skills>" not in line:
        return line
    sent = _entry_time(line)
    if keep_after is not None and sent is not None and sent > keep_after:
        return line
    try:
        entry = json.loads(line)
    except ValueError as exc:
        raise SessionHintsError("a session entry holding hints is not JSON") from exc
    rewritten = rewrite_user_entry(entry, _without_send_hints)
    if rewritten is not None:
        return json.dumps(rewritten, ensure_ascii=False)
    # No rewrite also means one that would leave the query empty.
    if any(_without_send_hints(text) != text for text in user_entry_texts(entry)):
        raise SessionHintsError("a query holding only hints cannot keep them")
    return line


def _without_send_hints(text: str) -> str:
    return _MATCHED_SKILLS_RE.sub("", strip_injected_memory_text(text))


def _entry_time(line: str) -> datetime | None:
    try:
        stamp = _Stamped.model_validate_json(line).timestamp
    except ValidationError:
        return None
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=UTC)


class _Stamped(BaseModel):
    timestamp: datetime
