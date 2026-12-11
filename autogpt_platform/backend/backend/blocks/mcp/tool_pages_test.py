import pytest

from backend.blocks.mcp import tool_pages
from backend.blocks.mcp.tool_pages import ToolPagingError, collect_tool_pages


def _sender(pages):
    calls = []

    async def send(method, params=None):
        calls.append((method, params))
        return pages[(params or {}).get("cursor")]

    return send, calls


@pytest.mark.asyncio(loop_scope="session")
async def test_follows_next_cursor():
    send, calls = _sender(
        {
            None: {"tools": [{"name": "a"}, {"name": "b"}], "nextCursor": "p2"},
            "p2": {"tools": [{"name": "c"}], "nextCursor": "p3"},
            "p3": {"tools": [{"name": "d"}]},
        }
    )

    tools = await collect_tool_pages(send)

    assert [t["name"] for t in tools] == ["a", "b", "c", "d"]
    assert calls == [
        ("tools/list", None),
        ("tools/list", {"cursor": "p2"}),
        ("tools/list", {"cursor": "p3"}),
    ]


@pytest.mark.asyncio(loop_scope="session")
async def test_empty_cursor_is_a_cursor():
    send, _ = _sender(
        {
            None: {"tools": [{"name": "a"}], "nextCursor": ""},
            "": {"tools": [{"name": "b"}]},
        }
    )

    assert [t["name"] for t in await collect_tool_pages(send)] == ["a", "b"]


@pytest.mark.asyncio(loop_scope="session")
async def test_repeated_cursor_raises():
    send, _ = _sender(
        {None: {"tools": [], "nextCursor": "x"}, "x": {"tools": [], "nextCursor": "x"}}
    )

    with pytest.raises(ToolPagingError, match="twice"):
        await collect_tool_pages(send)


@pytest.mark.asyncio(loop_scope="session")
async def test_stops_after_max_pages(monkeypatch):
    monkeypatch.setattr(tool_pages, "MAX_TOOL_PAGES", 3)
    counter = iter(range(100))

    async def send(method, params=None):
        return {"tools": [], "nextCursor": f"c{next(counter)}"}

    with pytest.raises(ToolPagingError, match="3 pages"):
        await collect_tool_pages(send)


@pytest.mark.asyncio(loop_scope="session")
async def test_missing_result_ends_the_list():
    send, _ = _sender({None: None})

    assert await collect_tool_pages(send) == []


@pytest.mark.asyncio(loop_scope="session")
async def test_continuation_page_without_tools_raises():
    send, _ = _sender(
        {
            None: {"tools": [{"name": "a"}], "nextCursor": "p2"},
            "p2": {"nextCursor": "p3"},
        }
    )

    with pytest.raises(ToolPagingError, match="has no tools"):
        await collect_tool_pages(send)
