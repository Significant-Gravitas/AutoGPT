import asyncio

import pytest

from backend.blocks.mcp import tool_pages
from backend.blocks.mcp.tool_pages import collect_tool_pages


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
async def test_missing_result_ends_the_list():
    send, _ = _sender({None: None})

    assert await collect_tool_pages(send) == []


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "second_page",
    [
        {"tools": [{"name": "a"}, {"name": "b"}], "nextCursor": "p2"},
        {"tools": [{"name": "b"}], "nextCursor": {"not": "a string"}},
    ],
    ids=["same-cursor", "bad-cursor"],
)
async def test_a_broken_cursor_keeps_each_tool_read_so_far_once(second_page):
    send, calls = _sender(
        {None: {"tools": [{"name": "a"}], "nextCursor": "p2"}, "p2": second_page}
    )

    assert [t["name"] for t in await collect_tool_pages(send)] == ["a", "b"]
    assert len(calls) == 2


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "later",
    [{"nextCursor": "p3"}, {"tools": None}, {"tools": {"name": "b"}}, None],
)
async def test_a_page_without_tools_keeps_the_ones_before_it(later):
    send, calls = _sender(
        {None: {"tools": [{"name": "a"}], "nextCursor": "p2"}, "p2": later}
    )

    assert [t["name"] for t in await collect_tool_pages(send)] == ["a"]
    assert len(calls) == 2


@pytest.mark.asyncio(loop_scope="session")
async def test_only_a_failure_on_the_first_page_is_raised(caplog):
    async def send(method, params=None):
        if params is None:
            return {"tools": [{"name": "a"}], "nextCursor": "p2"}
        raise ConnectionError("gone")

    async def down(method, params=None):
        raise ConnectionError("gone")

    assert await collect_tool_pages(send, "mcp.example.com") == [{"name": "a"}]
    assert "mcp.example.com cut short" in caplog.text
    with pytest.raises(ConnectionError):
        await collect_tool_pages(down)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_page_that_never_answers_keeps_the_ones_before_it(monkeypatch):
    monkeypatch.setattr(tool_pages, "MAX_PAGING_SECONDS", 0)

    async def send(method, params=None):
        if params is None:
            return {"tools": [{"name": "a"}], "nextCursor": "p2"}
        await asyncio.Event().wait()

    assert await collect_tool_pages(send) == [{"name": "a"}]


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "limit, value, pages",
    [("MAX_TOOL_PAGES", 3, 3), ("MAX_PAGED_TOOLS", 4, 2), ("MAX_PAGED_CHARS", 30, 2)],
)
async def test_a_list_that_never_ends_is_left_at_each_limit(
    monkeypatch, limit, value, pages
):
    """Two tools a page."""
    monkeypatch.setattr(tool_pages, limit, value)
    sent = 0

    async def send(method, params=None):
        nonlocal sent
        sent += 1
        return {
            "tools": [{"name": f"{sent}-1"}, {"name": f"{sent}-2"}],
            "nextCursor": f"c{sent}",
        }

    assert len(await collect_tool_pages(send)) == 2 * pages
    assert sent == pages
