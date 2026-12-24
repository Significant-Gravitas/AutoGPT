"""``tools/list`` paging: collect every page by following ``nextCursor``."""

import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

logger = logging.getLogger(__name__)

# No further page is asked for past any of these, so a server that keeps
# sending cursors can't keep us reading. A page already read is kept whole.
MAX_TOOL_PAGES = 100
MAX_PAGED_TOOLS = 1000
MAX_PAGING_SECONDS = 60


async def collect_tool_pages(
    send: Callable[[str, dict[str, Any] | None], Awaitable[Any]],
) -> list[dict[str, Any]]:
    """Return the raw tool entries from every ``tools/list`` page.

    The cursor is passed back as-is; an empty string is still a cursor and only
    a missing ``nextCursor`` ends the list (MCP pagination spec). When a
    server's paging is broken or goes on too long, the tools read so far are
    returned, and logged as partial: they can still be used.
    """
    result = await send("tools/list", None)
    if not result or "tools" not in result:
        return []
    tools: list[dict[str, Any]] = list(result["tools"])
    started = time.monotonic()
    seen_cursors: set[str] = set()
    pages = 1
    while (cursor := result.get("nextCursor")) is not None:
        if not isinstance(cursor, str):
            return _partial(tools, pages, "a cursor is not a string")
        if cursor in seen_cursors:
            return _partial(tools, pages, "a cursor came twice")
        if pages >= MAX_TOOL_PAGES or len(tools) >= MAX_PAGED_TOOLS:
            return _partial(tools, pages, "the list goes on past our limit")
        if time.monotonic() - started > MAX_PAGING_SECONDS:
            return _partial(tools, pages, "reading it took too long")
        seen_cursors.add(cursor)
        result = await send("tools/list", {"cursor": cursor})
        if not result or "tools" not in result:
            return _partial(tools, pages, "a page has no tools")
        tools.extend(result["tools"])
        pages += 1
    return tools


def _partial(
    tools: list[dict[str, Any]], pages: int, reason: str
) -> list[dict[str, Any]]:
    """*tools* without repeats: a server that ignores the cursor sends its
    first page again."""
    logger.warning(f"MCP tool list cut short after {pages} pages: {reason}")
    by_name: dict[Any, dict[str, Any]] = {}
    for tool in tools:
        by_name.setdefault(tool.get("name"), tool)
    return list(by_name.values())
