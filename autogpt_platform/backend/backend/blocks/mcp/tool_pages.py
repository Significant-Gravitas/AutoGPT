"""``tools/list`` paging: collect every page by following ``nextCursor``."""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any

logger = logging.getLogger(__name__)

# No further page is read past any of these, so a server that keeps sending
# cursors can't keep us reading. A page already read is kept whole.
MAX_TOOL_PAGES = 100
MAX_PAGED_TOOLS = 1000
MAX_PAGED_CHARS = 10_000_000
# For all pages after the first. Callers give the whole listing 20 s or more.
MAX_PAGING_SECONDS = 10


async def collect_tool_pages(
    send: Callable[[str, dict[str, Any] | None], Awaitable[Any]], server: str = ""
) -> list[dict[str, Any]]:
    """Return the raw tool entries from every ``tools/list`` page.

    The cursor is passed back as-is; an empty string is still a cursor and only
    a missing ``nextCursor`` ends the list (MCP pagination spec). An error on
    the first page is the caller's. When a later page fails, or the paging is
    broken or goes on too long, the tools read so far are returned, and logged
    as partial with *server*: they can still be used. That goes for a later
    page refused for a credential or a rate limit too: the server took the same
    credential for the first page.
    """
    result = await send("tools/list", None)
    if not result or "tools" not in result:
        return []
    if result.get("nextCursor") is None:
        return result["tools"]
    listed = _Listed()
    listed.add(result["tools"])
    try:
        async with asyncio.timeout(MAX_PAGING_SECONDS):
            stopped = await _follow(send, result, listed)
    except Exception as e:
        stopped = f"a later page failed ({type(e).__name__})"
    if stopped:
        logger.warning(f"MCP tool list of {server} cut short: {stopped}")
    return listed.tools


async def _follow(
    send: Callable[[str, dict[str, Any] | None], Awaitable[Any]],
    page: dict[str, Any],
    listed: "_Listed",
) -> str | None:
    """Read the pages after *page* into *listed*; why it stopped early, if so."""
    seen_cursors: set[str] = set()
    while (cursor := page.get("nextCursor")) is not None:
        if not isinstance(cursor, str):
            return "a cursor is not a string"
        if cursor in seen_cursors:
            return "a cursor came twice"
        if (
            len(seen_cursors) + 1 >= MAX_TOOL_PAGES
            or len(listed.tools) >= MAX_PAGED_TOOLS
            or listed.chars >= MAX_PAGED_CHARS
        ):
            return "the list goes on past our limit"
        seen_cursors.add(cursor)
        page = await send("tools/list", {"cursor": cursor})
        if not isinstance(page, dict) or not isinstance(page.get("tools"), list):
            return "a page has no tools"
        listed.add(page["tools"])
    return None


class _Listed:
    """The tools of the pages read so far. Exact repeats of an entry are left
    out: a server that ignores the cursor sends its first page again."""

    def __init__(self) -> None:
        self.tools: list[dict[str, Any]] = []
        self._entries: set[str] = set()
        self.chars = 0

    def add(self, page: list[dict[str, Any]]) -> None:
        for tool in page:
            entry = json.dumps(tool, sort_keys=True)
            if entry not in self._entries:
                self._entries.add(entry)
                self.tools.append(tool)
                self.chars += len(entry)
