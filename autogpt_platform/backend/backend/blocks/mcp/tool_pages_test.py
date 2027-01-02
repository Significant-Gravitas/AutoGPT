import asyncio
import gzip
import json
from collections.abc import Awaitable, Callable
from typing import Any
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestServer
from pydantic import BaseModel
from yarl import URL

from backend.blocks.mcp import tool_pages
from backend.blocks.mcp.client import MCPClient
from backend.blocks.mcp.protocol import (
    ERROR_HEADER_MISMATCH,
    ERROR_UNSUPPORTED_PROTOCOL_VERSION,
    MODERN_PROTOCOL_VERSION,
    MCPProtocolEra,
)
from backend.blocks.mcp.tool_pages import ReplyBytes, collect_tool_pages
from backend.util import request
from backend.util.request import (
    HTTPClientError,
    Requests,
    ResponseTooLargeError,
)

SERVER = "mcp.example.com"
# Bounds a hang; the wait is expected to finish.
_HANG_SECONDS = 10


def _sender(pages):
    calls = []

    async def send(method, params=None, *, reply_bytes):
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

    listed = await collect_tool_pages(send, SERVER)

    assert [t["name"] for t in listed.tools] == ["a", "b", "c", "d"]
    assert not listed.cut_short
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

    listed = await collect_tool_pages(send, SERVER)

    assert [t["name"] for t in listed.tools] == ["a", "b"]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_list_of_one_page_is_read_as_any_other_page_is():
    first = {"name": "a", "description": "first"}
    send, calls = _sender(
        {
            None: {
                "tools": [
                    first,
                    {"name": "a", "description": "later"},
                    {"description": "it has no name"},
                    {"name": "b", "inputSchema": "not an object"},
                    "c",
                    {"name": ["c"]},
                    {"name": "d"},
                ]
            }
        }
    )

    listed = await collect_tool_pages(send, SERVER)

    assert listed.tools == [first, {"name": "b"}, {"name": "d"}]
    assert not listed.cut_short
    assert len(calls) == 1


@pytest.mark.asyncio(loop_scope="session")
async def test_missing_result_ends_the_list():
    send, _ = _sender({None: None})

    assert (await collect_tool_pages(send, SERVER)).tools == []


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

    listed = await collect_tool_pages(send, SERVER)

    assert [t["name"] for t in listed.tools] == ["a", "b"]
    assert listed.cut_short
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

    assert (await collect_tool_pages(send, SERVER)).tools == [first, {"name": "b"}]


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

    async def send(method, params=None, *, reply_bytes):
        return replies.pop(0)

    listed = await collect_tool_pages(send, SERVER)

    assert [t["name"] for t in listed.tools] == [name for name in pages if name]
    assert "cut short" not in caplog.text


@pytest.mark.asyncio(loop_scope="session")
async def test_three_pages_in_a_row_with_no_new_tool_end_the_list():
    """A server can send a fresh cursor each time."""
    sent = 0

    async def send(method, params=None, *, reply_bytes):
        nonlocal sent
        sent += 1
        return {"tools": [{"name": "a"}], "nextCursor": f"c{sent}"}

    listed = await collect_tool_pages(send, SERVER)

    assert listed.tools == [{"name": "a"}]
    assert listed.cut_short
    assert sent == 4


@pytest.mark.asyncio(loop_scope="session")
async def test_an_empty_last_page_is_a_whole_list(caplog):
    send, _ = _sender(
        {None: {"tools": [{"name": "a"}], "nextCursor": "p2"}, "p2": {"tools": []}}
    )

    listed = await collect_tool_pages(send, SERVER)

    assert listed.tools == [{"name": "a"}]
    assert not listed.cut_short
    assert "cut short" not in caplog.text


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "later",
    [{"nextCursor": "p3"}, {"tools": None}, {"tools": {"name": "b"}}, None],
)
async def test_a_page_without_tools_keeps_the_ones_before_it(later):
    send, calls = _sender(
        {None: {"tools": [{"name": "a"}], "nextCursor": "p2"}, "p2": later}
    )

    listed = await collect_tool_pages(send, SERVER)

    assert [t["name"] for t in listed.tools] == ["a"]
    assert listed.cut_short
    assert len(calls) == 2


@pytest.mark.asyncio(loop_scope="session")
async def test_only_a_failure_on_the_first_page_is_raised(caplog):
    async def send(method, params=None, *, reply_bytes):
        if params is None:
            return {"tools": [{"name": "a"}], "nextCursor": "p2"}
        raise ConnectionError("gone")

    async def down(method, params=None, *, reply_bytes):
        raise ConnectionError("gone")

    listed = await collect_tool_pages(send, SERVER)

    assert listed.tools == [{"name": "a"}]
    assert listed.cut_short
    assert caplog.messages == [
        f"MCP tool list of {SERVER} cut short: a later page failed (ConnectionError)"
    ]
    with pytest.raises(ConnectionError):
        await collect_tool_pages(down, SERVER)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("status", [401, 403, 429])
async def test_a_refused_later_page_keeps_the_ones_before_it(status):
    """A server that lists its first page works today, whatever its next says."""

    async def send(method, params=None, *, reply_bytes):
        if params is None:
            return {"tools": [{"name": "a"}], "nextCursor": "p2"}
        raise HTTPClientError("refused", status)

    listed = await collect_tool_pages(send, SERVER)

    assert listed.tools == [{"name": "a"}]
    assert listed.cut_short


@pytest.mark.asyncio(loop_scope="session")
async def test_a_page_that_never_answers_keeps_the_ones_before_it(monkeypatch):
    monkeypatch.setattr(tool_pages, "MAX_PAGING_SECONDS", 0)

    async def send(method, params=None, *, reply_bytes):
        if params is None:
            return {"tools": [{"name": "a"}], "nextCursor": "p2"}
        await asyncio.Event().wait()

    listed = await asyncio.wait_for(collect_tool_pages(send, SERVER), _HANG_SECONDS)

    assert listed.tools == [{"name": "a"}]
    assert listed.cut_short


@pytest.mark.asyncio(loop_scope="session")
async def test_the_time_limit_counts_the_first_page(monkeypatch):
    """A caller times the whole list. The first page is kept, however long it
    took, and no more are waited for."""
    monkeypatch.setattr(tool_pages, "MAX_PAGING_SECONDS", 0.05)

    async def send(method, params=None, *, reply_bytes):
        if params is None:
            await asyncio.sleep(0.1)
            return {"tools": [{"name": "a"}], "nextCursor": "p2"}
        await asyncio.sleep(0)
        return {"tools": [{"name": "b"}]}

    listed = await collect_tool_pages(send, SERVER)

    assert listed.tools == [{"name": "a"}]
    assert listed.cut_short


@pytest.mark.asyncio(loop_scope="session")
async def test_a_slow_list_of_one_page_is_a_whole_list(monkeypatch):
    monkeypatch.setattr(tool_pages, "MAX_PAGING_SECONDS", 0)

    async def send(method, params=None, *, reply_bytes):
        await asyncio.sleep(0.01)
        return {"tools": [{"name": "a"}]}

    listed = await collect_tool_pages(send, SERVER)

    assert listed.tools == [{"name": "a"}]
    assert not listed.cut_short


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "limit, value, pages",
    [("MAX_TOOL_PAGES", 3, 3), ("MAX_PAGED_TOOLS", 4, 2), ("MAX_PAGED_BYTES", 20, 2)],
)
async def test_a_list_that_never_ends_is_left_at_each_limit(
    monkeypatch, limit, value, pages
):
    """Two tools and ten bytes a page."""
    monkeypatch.setattr(tool_pages, limit, value)
    sent = 0

    async def send(method, params=None, *, reply_bytes):
        nonlocal sent
        sent += 1
        reply_bytes.read += 10
        return {
            "tools": [{"name": f"{sent}-1"}, {"name": f"{sent}-2"}],
            "nextCursor": f"c{sent}",
        }

    listed = await collect_tool_pages(send, SERVER)

    assert len(listed.tools) == 2 * pages
    assert listed.cut_short
    assert sent == pages


class Busy(BaseModel):
    """A 429 with a body, which is asked again."""

    body: bytes


@pytest_asyncio.fixture(loop_scope="session")
async def serve(monkeypatch: pytest.MonkeyPatch):
    """Lists the tools of a server on this machine that answers with *pages*
    (the last one again and again), or asks it what *ask* does, and says what it
    was sent. These tests are about sizes, so the time limit is out of the way."""
    monkeypatch.setattr(tool_pages, "MAX_PAGING_SECONDS", 600)
    # No waits between the tries of a request either.
    monkeypatch.setattr(request, "sleep", AsyncMock())
    servers: list[TestServer] = []
    trusted_here = Requests.__init__

    def init(self, *args, **kwargs):
        trusted_here(self, *args, **{**kwargs, "trusted_origins": [str(origin)]})

    origin: URL | None = None

    async def names(client: MCPClient) -> list[str]:
        return [tool.name for tool in await client.list_tools()]

    async def list_from(
        pages: list[bytes | Busy],
        era: MCPProtocolEra = MCPProtocolEra.LEGACY,
        ask: Callable[[MCPClient], Awaitable[Any]] = names,
    ) -> tuple[Any, list[int]]:
        nonlocal origin
        sent: list[int] = []

        async def answer(asked: web.Request) -> web.Response:
            sent.append(len(await asked.read()))
            page = pages[min(len(sent), len(pages)) - 1]
            busy = isinstance(page, Busy)
            return web.Response(
                status=429 if busy else 200,
                body=gzip.compress(page.body if busy else page, 1),
                headers={
                    "Content-Type": "application/json",
                    "Content-Encoding": "gzip",
                },
            )

        app = web.Application(client_max_size=100_000_000)
        app.router.add_post("/mcp", answer)
        servers.append(TestServer(app))
        await servers[-1].start_server()
        origin = servers[-1].make_url("/")
        monkeypatch.setattr(Requests, "__init__", init)
        client = MCPClient(str(servers[-1].make_url("/mcp")))
        client.era = era
        return await ask(client), sent

    yield list_from
    for server in servers:
        await server.close()


def _page(name: str, cursor: str | None = None, filler: int = 0) -> bytes:
    tools = [{"name": name}, *([0] * filler)]
    result = {"tools": tools} | ({"nextCursor": cursor} if cursor else {})
    return json.dumps({"jsonrpc": "2.0", "id": 1, "result": result}).encode()


@pytest.mark.asyncio(loop_scope="session")
async def test_a_page_past_the_size_limit_is_not_read(serve):
    """Counted as read, decompressed, whether or not its entries are tools."""
    over = tool_pages.MAX_PAGED_BYTES // len("0, ") + 1

    names, sent = await serve([_page("a", "p2"), _page("b", "p3", filler=over)])

    assert names == ["a"]
    assert len(sent) == 2


@pytest.mark.asyncio(loop_scope="session")
async def test_pages_count_together_toward_the_size_limit(serve):
    half = tool_pages.MAX_PAGED_BYTES // len("0, ") // 2

    names, sent = await serve(
        [
            _page("a", "p2"),
            _page("b", "p3", filler=half),
            _page("c", "p4", filler=half),
            _page("d"),
        ]
    )

    assert names == ["a", "b"]
    assert len(sent) == 3


@pytest.mark.asyncio(loop_scope="session")
async def test_the_replies_a_page_was_asked_again_after_count_too(serve):
    most = b"0" * (tool_pages.MAX_PAGED_BYTES * 2 // 3)
    half = tool_pages.MAX_PAGED_BYTES // len("0, ") // 2

    names, sent = await serve(
        [_page("a", "p2"), Busy(body=most), _page("b", filler=half)]
    )

    assert names == ["a"]
    assert len(sent) == 3


@pytest.mark.asyncio(loop_scope="session")
async def test_a_page_asked_again_after_a_short_reply_is_read(serve):
    names, _ = await serve([_page("a", "p2"), Busy(body=b"wait"), _page("b")])

    assert names == ["a", "b"]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_first_page_past_the_size_limit_is_kept_whole_and_the_last(serve):
    over = tool_pages.MAX_PAGED_BYTES // len("0, ") + 1

    names, sent = await serve([_page("a", "p2", filler=over), _page("b")])

    assert names == ["a"]
    assert len(sent) == 1


@pytest.mark.asyncio(loop_scope="session")
async def test_the_cursors_sent_back_stay_within_the_size_limit(serve):
    pages = [_page(f"t{n}", f"{n}" + "x" * 3_000_000) for n in range(8)]

    names, sent = await serve(pages)

    assert names == ["t0", "t1", "t2"]
    assert sum(sent) < tool_pages.MAX_PAGED_BYTES


def _error(code: int, **data: Any) -> bytes:
    error = {"code": code, "message": "try again", "data": data}
    return json.dumps({"jsonrpc": "2.0", "id": 1, "error": error}).encode()


@pytest.mark.asyncio(loop_scope="session")
async def test_a_page_asked_for_again_in_another_version_has_the_same_limit(serve):
    over = tool_pages.MAX_PAGED_BYTES // len("0, ") + 1
    another_version = _error(
        ERROR_UNSUPPORTED_PROTOCOL_VERSION, supported=[MODERN_PROTOCOL_VERSION]
    )

    names, sent = await serve(
        [_page("a", "p2"), another_version, _page("b", filler=over)],
        MCPProtocolEra.MODERN,
    )

    assert names == ["a"]
    assert len(sent) == 3


@pytest.mark.asyncio(loop_scope="session")
async def test_a_call_sent_again_with_its_headers_has_the_same_limit(serve):
    """Its tools are listed in between, for the headers."""
    reply_bytes = ReplyBytes(limit=1_000)

    async def call(client: MCPClient):
        with pytest.raises(ResponseTooLargeError):
            await client._send_request(
                "tools/call", {"name": "a", "arguments": {}}, reply_bytes=reply_bytes
            )

    _, sent = await serve(
        [_error(ERROR_HEADER_MISMATCH), _page("a"), _page("b", filler=1_000)],
        MCPProtocolEra.MODERN,
        call,
    )

    assert len(sent) == 3
