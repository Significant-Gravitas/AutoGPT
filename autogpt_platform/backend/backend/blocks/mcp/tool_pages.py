"""``tools/list`` paging: collect every page by following ``nextCursor``."""

from collections.abc import Awaitable, Callable
from typing import Any

# Cap paging so a server that keeps sending cursors cannot make us request forever.
MAX_TOOL_PAGES = 100


class ToolPagingError(Exception):
    """The server's ``tools/list`` cursors never end."""


async def collect_tool_pages(
    send: Callable[[str, dict[str, Any] | None], Awaitable[Any]],
) -> list[dict[str, Any]]:
    """Return the raw tool entries from every ``tools/list`` page.

    The cursor is passed back as-is; an empty string is still a cursor and only
    a missing ``nextCursor`` ends the list (MCP pagination spec).
    """
    tools: list[dict[str, Any]] = []
    params: dict[str, Any] | None = None
    seen_cursors: set[str] = set()
    for _ in range(MAX_TOOL_PAGES):
        result = await send("tools/list", params)
        if not result or "tools" not in result:
            if params is None:
                return tools
            raise ToolPagingError(
                f"tools/list page for cursor {params['cursor']!r} has no tools"
            )
        tools.extend(result["tools"])
        cursor = result.get("nextCursor")
        if cursor is None:
            return tools
        if cursor in seen_cursors:
            raise ToolPagingError(f"returned tools/list cursor {cursor!r} twice")
        seen_cursors.add(cursor)
        params = {"cursor": cursor}
    raise ToolPagingError(f"tools/list did not finish after {MAX_TOOL_PAGES} pages")
