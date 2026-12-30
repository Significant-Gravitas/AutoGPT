"""Full links for an External API client, such as an MCP client.

A path in the app opens only inside the app, so a tool's reply names the app's
pages in full for such a client. `ToolResponseBase`'s serializer (`models.py`)
decides when, and calls these helpers to do it.
"""

import re
from collections.abc import Mapping
from itertools import islice
from typing import Any

# Response fields that hold a path in the app.
APP_LINK_FIELDS = ("library_agent_link", "agent_page_link", "billing_url")
# The app's pages a tool's text names, as path patterns. Kept by hand in step
# with the paths the tools write, such as find_library_agent's "/library" and
# run_agent's "/library/agents/<id>": a page missing here reaches an External
# API client as a path, which opens nothing outside the app.
_APP_PAGES = (
    r"library/agents/[\w{}-]+",
    r"library",
    r"build\?flowID=[\w-]+",
    r"settings/[\w-]+",
    r"marketplace/agent/[\w{}-]+(?:/[\w{}-]+)?",
)
# One of those pages in a tool's text, not inside a file path; or a full link,
# such as one a fetched page carried, which is left as it is with any path in
# it. Matching the link first keeps a page inside it from being taken. The
# scheme is bounded: an MCP caller's own text is rewritten here, on the event
# loop, and an unbounded one rescans a long run of scheme characters from every
# position in it.
_LINK_OR_PAGE = re.compile(
    r"(?P<link>\b[A-Za-z][A-Za-z0-9+.-]{0,31}://\S+)"
    rf"|(?P<page>(?<![\w/.:~])/(?:{'|'.join(_APP_PAGES)})(?![\w/-]|\.\w))"
)
# Longer text is sent as written: a tool's own text is far shorter, so text this
# long is mostly what the caller sent, echoed back.
_MAX_REWRITTEN_CHARS = 100_000
# A call can send hundreds of thousands of strings, and they are looked for in
# its reply on the event loop, so only so many are, and only so many of its
# values are read to find them. A page inside one past these is rewritten like
# the tool's own text, which changes the echo and never breaks a link.
_MAX_CALLER_STRINGS = 64
_MAX_CALLER_VALUES_READ = 4_096
# The app's Files page (the frontend's `src/app/(platform)/artifacts` route),
# where a signed-in user finds a workspace file. An external client gets it in
# place of a `workspace://` reference only the chat resolves; a signed download
# link would leave a working secret in its chat.
FILES_PAGE = "/artifacts"


def caller_strings(args: Mapping[str, Any]) -> tuple[str, ...]:
    """The strings a call sent, alone or in a list, that name a page in the app,
    which its reply may echo: at most _MAX_CALLER_STRINGS of them, from its
    first _MAX_CALLER_VALUES_READ values, reading at most _MAX_REWRITTEN_CHARS
    characters of them in all."""
    values = (
        item
        for value in args.values()
        for item in (value if isinstance(value, list) else [value])
    )
    found: list[str] = []
    budget = _MAX_REWRITTEN_CHARS
    for item in islice(values, _MAX_CALLER_VALUES_READ):
        if len(found) == _MAX_CALLER_STRINGS:
            break
        if not isinstance(item, str) or "/" not in item or len(item) > budget:
            continue
        budget -= len(item)  # read, whether it names a page or not
        if _names_a_page(item):
            found.append(item)
    return tuple(found)


def pages_in_full(text: str, app: str, echoed: tuple[str, ...] = ()) -> str:
    """`text` with each page in the app as a full link, but a page wholly inside
    one of the `echoed` strings, which the text repeats from the caller: a
    longer page that only starts with one, such as the tool's own
    /library/agents/<id> after a search for /library, is the tool's."""
    if len(text) > _MAX_REWRITTEN_CHARS:
        return text
    kept: bytearray | None = None

    def in_full(match: re.Match[str]) -> str:
        nonlocal kept
        if match.group("link"):
            return match.group(0)
        if kept is None:  # only once a page is found, which most text has none of
            kept = _echoed_spans(text, echoed)
        if 0 not in kept[match.start() : match.end()]:
            return match.group(0)
        return app + match.group("page")

    return _LINK_OR_PAGE.sub(in_full, text)


def _echoed_spans(text: str, echoed: tuple[str, ...]) -> bytearray:
    """Marks the text's characters that repeat an echoed string naming a page,
    as sent or stripped, as tools often strip what they echo."""
    marks = bytearray(len(text))
    candidates = {value for string in echoed for value in (string, string.strip())}
    for value in candidates:
        if not value or len(value) > len(text):
            continue
        start = text.find(value)
        while start != -1:
            marks[start : start + len(value)] = b"\x01" * len(value)
            start = text.find(value, start + len(value))
    return marks


def _names_a_page(value: str) -> bool:
    return any(match.group("page") for match in _LINK_OR_PAGE.finditer(value))
