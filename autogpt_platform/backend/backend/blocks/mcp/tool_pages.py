"""``tools/list`` paging: collect every page by following ``nextCursor``."""

import asyncio
import logging
from typing import Any, NamedTuple, Protocol

from backend.util.request import ReplyBytes

logger = logging.getLogger(__name__)

# No further page is read past any of these, so a server that keeps sending
# cursors can't keep us reading. A page already read is kept whole.
MAX_TOOL_PAGES = 100
MAX_PAGED_TOOLS = 1000
# Read in all, decompressed, the first page included: what a page holds costs
# us the same whether we keep it or not, and its cursor is sent back.
MAX_PAGED_BYTES = 10_000_000
# In a row. A server may send an empty page with more tools after it.
MAX_PAGES_WITH_NOTHING_NEW = 3
# From when the list is asked for, its first page included, so a caller's own
# time limit doesn't come first and lose it all. The first page may take longer.
MAX_PAGING_SECONDS = 10

_FIELD_TYPES = {"description": str, "inputSchema": dict}


class ToolPages(NamedTuple):
    """The raw tool entries read, and whether the list stopped before its
    last page."""

    tools: list[dict[str, Any]]
    cut_short: bool


class SendPage(Protocol):
    async def __call__(
        self, method: str, params: dict[str, Any] | None, *, reply_bytes: ReplyBytes
    ) -> Any: ...


async def collect_tool_pages(send: SendPage, server: str) -> ToolPages:
    """Return the raw tool entries from every ``tools/list`` page, and whether
    the list was cut short.

    The cursor is passed back as-is; an empty string is still a cursor and only
    a missing ``nextCursor`` ends the list (MCP pagination spec). An error on
    the first page is the caller's. When a later page fails, or the paging is
    broken or goes on too long, the tools read so far are returned, and logged
    as partial with *server*: they can still be used. That goes for a later
    page refused for a credential or a rate limit too: the server took the same
    credential for the first page.
    """
    # The first page is only counted: it alone is what a server could send
    # before we read any others.
    reply_bytes = ReplyBytes()
    started = asyncio.get_running_loop().time()
    result = await send("tools/list", None, reply_bytes=reply_bytes)
    if not result or "tools" not in result:
        return ToolPages([], cut_short=False)
    listed = _Listed()
    listed.add(result["tools"])
    if result.get("nextCursor") is None:
        return ToolPages(listed.tools, cut_short=False)
    reply_bytes.limit = MAX_PAGED_BYTES
    try:
        async with asyncio.timeout_at(started + MAX_PAGING_SECONDS):
            stopped = await _follow(send, result, listed, reply_bytes)
    except Exception as e:
        stopped = f"a later page failed ({type(e).__name__})"
    if stopped:
        logger.warning(f"MCP tool list of {server} cut short: {stopped}")
    return ToolPages(listed.tools, cut_short=bool(stopped))


async def _follow(
    send: SendPage,
    page: dict[str, Any],
    listed: "_Listed",
    reply_bytes: ReplyBytes,
) -> str | None:
    """Read the pages after *page* into *listed*; why it stopped early, if so."""
    seen_cursors: set[str] = set()
    nothing_new = 0
    while (cursor := page.get("nextCursor")) is not None:
        if not isinstance(cursor, str):
            return "a cursor is not a string"
        if cursor in seen_cursors:
            return "a cursor came twice"
        if (
            len(seen_cursors) + 1 >= MAX_TOOL_PAGES
            or len(listed.tools) >= MAX_PAGED_TOOLS
            or reply_bytes.left == 0
        ):
            return "the list goes on past our limit"
        seen_cursors.add(cursor)
        page = await send("tools/list", {"cursor": cursor}, reply_bytes=reply_bytes)
        if not isinstance(page, dict) or not isinstance(page.get("tools"), list):
            return "a page has no tools"
        nothing_new = 0 if listed.add(page["tools"]) else nothing_new + 1
        if (
            nothing_new >= MAX_PAGES_WITH_NOTHING_NEW
            and page.get("nextCursor") is not None
        ):
            return f"{nothing_new} pages in a row add no tool"
    return None


class _Listed:
    """The tools of the pages read so far, one for each name.

    A name is what a call identifies a tool by, so a second tool of that name
    can't be called: the first is kept. A server that ignores the cursor sends
    its first page again. An entry without a name is left out.
    """

    def __init__(self) -> None:
        self.tools: list[dict[str, Any]] = []
        self._names: set[str] = set()

    def add(self, page: list[Any]) -> bool:
        """Take in *page*'s tools; whether any was new."""
        before = len(self.tools)
        for entry in page:
            tool = _as_tool(entry)
            if tool is not None and tool["name"] not in self._names:
                self._names.add(tool["name"])
                self.tools.append(tool)
        return len(self.tools) > before


def _as_tool(entry: Any) -> dict[str, Any] | None:
    """*entry* as a tool, or None without a name to call it by. A description
    or schema we can't read counts as not sent: the tool can still be called."""
    if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
        return None
    return {
        field: value
        for field, value in entry.items()
        if isinstance(value, _FIELD_TYPES.get(field, object))
    }
