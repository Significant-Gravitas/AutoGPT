"""Which of a held call's arguments its card shows: the tool's allowlist
(``headline.CARD_SHOWS``), never an id that resolved to no name, a value
that is only an id, or the argument the headline already names.

The card stores every argument all the same: a held call lost from Redis is
rebuilt from them (``held._from_row``), and runs only if they hash back to
its review id.
"""

import re
from typing import Any

from .headline import CARD_SHOWS, Headline
from .plain_words import plain_line
from .references import Reference

# A block's or a connected server's card lists the call's own input, which is
# the customer's content (an email's body), as it always has.
_OWN_INPUT_SUBJECTS = frozenset({"block", "mcp"})
# The frontend's isIdKey: "folder_id", "agent_ids".
_ID_KEY = re.compile(r"(^|_)ids?$")
# A value that is only an id: a UUID, a run of digits (a numeric channel id),
# a reference to a block, tool or workflow, or a web page snapshot's element
# ref ("@e14", which the browser tools act on).
_ONLY_ID = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
    r"|\d{6,}|(?:block|tool|workflow):\S+|@e\d+",
    re.IGNORECASE,
)
# Arguments a model writes for the customer, shown only when they read plain,
# with the longest each may be.
_PLAIN_ONLY: dict[str, dict[str, int]] = {
    "run_sub_session": {"title": 120, "summary": 300},
}


def card_keys(
    tool_name: str,
    args: dict[str, Any],
    subject_kind: str | None,
    references: list[Reference],
    headline: Headline,
) -> list[str] | None:
    """The arguments the card shows, in order; None where the card keeps
    showing every argument: a block's or a server's input, or a tool the
    gate has no allowlist for."""
    allowed = CARD_SHOWS.get(tool_name)
    if subject_kind in _OWN_INPUT_SUBJECTS or allowed is None:
        return None
    named = {ref.key for ref in references if ref.name}
    plain = _PLAIN_ONLY.get(tool_name, {})
    return [
        key
        for key in allowed
        if key in args
        and key != headline.object_key
        and _shows(key, args[key], key in named, plain.get(key))
    ]


def _shows(key: str, value: Any, named: bool, plain_chars: int | None) -> bool:
    if named:
        return True
    if _ID_KEY.search(key) or _only_ids(value):
        return False
    if plain_chars is None:
        return True
    return isinstance(value, str) and plain_line(value, plain_chars) is not None


def _only_ids(value: Any) -> bool:
    values = value if isinstance(value, list) else [value]
    return bool(values) and all(
        isinstance(v, str) and _ONLY_ID.fullmatch(v.strip()) for v in values
    )
