import json
from typing import Any

import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestServer

from backend.blocks.serpapi import _api
from backend.util.request import Requests


class FakeSerpApi:
    """What the local stand-in for serpapi.com answers, and what it was sent."""

    def __init__(self):
        self.status = 200
        self.body: str = json.dumps(_api.load_example_payload("google_answer"))
        self.redirect_to = ""
        self.headers: dict[str, str] = {}
        self.received: list[dict[str, str]] = []

    def reply(self, status: int, body: Any) -> None:
        self.status = status
        self.body = body if isinstance(body, str) else json.dumps(body)


@pytest_asyncio.fixture
async def serpapi_server(monkeypatch):
    fake = FakeSerpApi()

    async def respond(request: web.Request):
        fake.received.append(dict(request.query))
        if fake.redirect_to:
            raise web.HTTPFound(fake.redirect_to)
        return web.Response(status=fake.status, text=fake.body, headers=fake.headers)

    app = web.Application()
    app.router.add_get("/search.json", respond)
    async with TestServer(app) as server:
        base = str(server.make_url("")).rstrip("/")

        class LocalRequests(Requests):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **{**kwargs, "trusted_origins": [base]})

            async def get(self, url: str, *args, **kwargs):
                assert url == f"{_api.SERPAPI_URL}/search.json"
                return await super().get(f"{base}/search.json", *args, **kwargs)

        monkeypatch.setattr(_api, "Requests", LocalRequests)
        yield fake
