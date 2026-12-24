import asyncio

import pytest

from backend.blocks.mcp import tool_pages
from backend.blocks.mcp.tool_pages import collect_tool_pages
from backend.util.request import HTTPClientError

SERVER = "mcp.example.com"
# Bounds a hang; the wait is expected to finish.
_HANG_SECONDS = 10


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

    tools = await collect_tool_pages(send, SERVER)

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

    assert [t["name"] for t in await collect_tool_pages(send, SERVER)] == ["a", "b"]


@pytest.mark.asyncio(loop_scope="session")
async def test_missing_result_ends_the_list():
    send, _ = _sender({None: None})

    assert await collect_tool_pages(send, SERVER) == []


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

    assert [t["name"] for t in await collect_tool_pages(send, SERVER)] == ["a", "b"]
    assert len(calls) == 2


@pytest.mark.asyncio(loop_scope="session")
async def test_the_first_tool_of_a_name_is_the_one_kept():
    first = {"name": "a", "description": "first"}
    send, _ = _sender(
        {
            None: {"tools": [first, first], "nextCursor": "p2"},
            "p2": {"tools": [{"name": "a", "description": "later"}, {"name": "b"}]},
        }
    )

    assert await collect_tool_pages(send, SERVER) == [first, {"name": "b"}]


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "pages",
    [["a", "", "b"], ["a", "", "", "b", "", "", "c"]],
    ids=["one-empty", "never-three-in-a-row"],
)
async def test_the_tools_after_an_empty_page_are_listed(caplog, pages):
    replies = [
        {"tools": [{"name": name}] if name else [], "nextCursor": f"p{number}"}
        for number, name in enumerate(pages)
    ]
    del replies[-1]["nextCursor"]

    async def send(method, params=None):
        return replies.pop(0)

    tools = await collect_tool_pages(send, SERVER)

    assert [t["name"] for t in tools] == [name for name in pages if name]
    assert "cut short" not in caplog.text


@pytest.mark.asyncio(loop_scope="session")
async def test_three_pages_in_a_row_with_no_new_tool_end_the_list():
    """A server can send a fresh cursor each time."""
    sent = 0

    async def send(method, params=None):
        nonlocal sent
        sent += 1
        return {"tools": [{"name": "a"}], "nextCursor": f"c{sent}"}

    assert await collect_tool_pages(send, SERVER) == [{"name": "a"}]
    assert sent == 4


@pytest.mark.asyncio(loop_scope="session")
async def test_an_empty_last_page_is_a_whole_list(caplog):
    send, _ = _sender(
        {None: {"tools": [{"name": "a"}], "nextCursor": "p2"}, "p2": {"tools": []}}
    )

    assert await collect_tool_pages(send, SERVER) == [{"name": "a"}]
    assert "cut short" not in caplog.text


@pytest.mark.asyncio(loop_scope="session")
async def test_a_first_page_past_the_size_limit_is_kept_whole_and_the_last(monkeypatch):
    monkeypatch.setattr(tool_pages, "MAX_PAGED_CHARS", 100)
    big = [{"name": "a", "description": "x" * 100}, {"name": "b"}]
    send, calls = _sender({None: {"tools": big, "nextCursor": "p2"}})

    assert await collect_tool_pages(send, SERVER) == big
    assert len(calls) == 1


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "later",
    [{"nextCursor": "p3"}, {"tools": None}, {"tools": {"name": "b"}}, None],
)
async def test_a_page_without_tools_keeps_the_ones_before_it(later):
    send, calls = _sender(
        {None: {"tools": [{"name": "a"}], "nextCursor": "p2"}, "p2": later}
    )

    assert [t["name"] for t in await collect_tool_pages(send, SERVER)] == ["a"]
    assert len(calls) == 2


@pytest.mark.asyncio(loop_scope="session")
async def test_only_a_failure_on_the_first_page_is_raised(caplog):
    async def send(method, params=None):
        if params is None:
            return {"tools": [{"name": "a"}], "nextCursor": "p2"}
        raise ConnectionError("gone")

    async def down(method, params=None):
        raise ConnectionError("gone")

    assert await collect_tool_pages(send, SERVER) == [{"name": "a"}]
    assert f"{SERVER} cut short" in caplog.text
    with pytest.raises(ConnectionError):
        await collect_tool_pages(down, SERVER)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("status", [401, 403, 429])
async def test_a_refused_later_page_keeps_the_ones_before_it(status):
    """A server that lists its first page works today, whatever its next says."""

    async def send(method, params=None):
        if params is None:
            return {"tools": [{"name": "a"}], "nextCursor": "p2"}
        raise HTTPClientError("refused", status)

    assert await collect_tool_pages(send, SERVER) == [{"name": "a"}]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_page_that_never_answers_keeps_the_ones_before_it(monkeypatch):
    monkeypatch.setattr(tool_pages, "MAX_PAGING_SECONDS", 0)

    async def send(method, params=None):
        if params is None:
            return {"tools": [{"name": "a"}], "nextCursor": "p2"}
        await asyncio.Event().wait()

    listed = await asyncio.wait_for(collect_tool_pages(send, SERVER), _HANG_SECONDS)

    assert listed == [{"name": "a"}]


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "limit, value, pages",
    [("MAX_TOOL_PAGES", 3, 3), ("MAX_PAGED_TOOLS", 4, 2), ("MAX_PAGED_CHARS", 31, 2)],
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

    assert len(await collect_tool_pages(send, SERVER)) == 2 * pages
    assert sent == pages
