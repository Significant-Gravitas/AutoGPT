import pytest
from aiohttp import web

from backend.util.request_test_helpers import local_requests, serve


@pytest.mark.asyncio
async def test_percent_encoded_ampersand_in_path_is_sent_unchanged():
    seen: list[str] = []

    async def handler(request: web.Request) -> web.Response:
        seen.append(request.raw_path)
        return web.Response(text="ok")

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handler)
    runner, base = await serve(app)
    try:
        await local_requests().get(f"{base}/a%26b?x=%26")
    finally:
        await runner.cleanup()

    assert seen == ["/a%26b?x=%26"]


@pytest.mark.asyncio
async def test_unencoded_spaces_in_params_and_query_are_percent_encoded():
    seen: list[str] = []

    async def handler(request: web.Request) -> web.Response:
        seen.append(request.raw_path)
        return web.Response(text="ok")

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handler)
    runner, base = await serve(app)
    try:
        await local_requests().get(f"{base}/mcp;name=hello world")
        await local_requests().get(f"{base}/mcp?name=hello world&x=%26")
    finally:
        await runner.cleanup()

    assert seen == [
        "/mcp;name=hello%20world",
        "/mcp?name=hello%20world&x=%26",
    ]
