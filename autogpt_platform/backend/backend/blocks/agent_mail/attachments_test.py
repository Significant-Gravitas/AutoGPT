"""The attachment blocks against AgentMail's own client and a local server."""

import base64
from collections.abc import AsyncIterator
from functools import partial
from typing import Any

import httpx
import pytest
from agentmail import AsyncAgentMail
from agentmail.environment import AgentMailEnvironment
from aiohttp import web
from aiohttp.test_utils import TestServer

from backend.blocks.agent_mail import attachments
from backend.blocks.agent_mail._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.blocks.agent_mail.attachments import (
    AgentMailGetMessageAttachmentBlock,
    AgentMailGetThreadAttachmentBlock,
)
from backend.util.request import Requests

BLOCKS = [
    (AgentMailGetMessageAttachmentBlock, {"message_id": "m1"}),
    (AgentMailGetThreadAttachmentBlock, {"thread_id": "t1"}),
]
FILE = b"\x00\xff%PDF" * 100


@pytest.fixture
async def agentmail_api(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[None]:
    """AgentMail and the store its signed links point to, on one local server."""

    async def attachment(request: web.Request) -> web.Response:
        return web.json_response(
            {
                "attachment_id": request.match_info["id"],
                "size": len(FILE),
                "download_url": f"{base}/{request.match_info['id']}?sig=secret",
                "expires_at": "2030-01-01T00:00:00Z",
            }
        )

    async def file(request: web.Request) -> web.Response:
        assert "Authorization" not in request.headers
        return web.Response(body=FILE)

    async def expired(_: web.Request) -> web.Response:
        return web.Response(status=403, text="Request has expired")

    app = web.Application()
    for owner in ("messages/m1", "threads/t1"):
        app.router.add_get(f"/v0/inboxes/i1/{owner}/attachments/{{id}}", attachment)
    app.router.add_get("/a1", file)
    app.router.add_get("/old", expired)
    async with (
        TestServer(app, host="127.0.0.1") as server,
        httpx.AsyncClient() as http,
    ):
        base = f"http://127.0.0.1:{server.port}"
        client = AsyncAgentMail(
            api_key="k",
            environment=AgentMailEnvironment(http=base, websockets=base),
            httpx_client=http,
        )
        monkeypatch.setattr(attachments, "_client", lambda _credentials: client)
        monkeypatch.setattr(
            attachments, "Requests", partial(Requests, trusted_origins=[base])
        )
        yield


async def _run(block_type, where: dict[str, str], attachment_id: str) -> dict[str, Any]:
    block = block_type()
    values = {
        "credentials": TEST_CREDENTIALS_INPUT,
        "inbox_id": "i1",
        "attachment_id": attachment_id,
    }
    return {
        name: value
        async for name, value in block.run(
            block.Input(**values, **where), credentials=TEST_CREDENTIALS
        )
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("block_type, where", BLOCKS)
async def test_the_file_behind_the_link_is_returned(agentmail_api, block_type, where):
    output = await _run(block_type, where, "a1")

    assert base64.b64decode(output["content_base64"]) == FILE
    assert output["attachment_id"] == "a1"
    assert "error" not in output


@pytest.mark.asyncio
@pytest.mark.parametrize("block_type, where", BLOCKS)
async def test_a_link_that_fails_is_an_error(agentmail_api, block_type, where):
    output = await _run(block_type, where, "old")

    assert set(output) == {"error"}
    assert "403" in output["error"]


@pytest.mark.asyncio
async def test_a_file_over_the_download_limit_is_refused(agentmail_api, monkeypatch):
    small = partial(attachments.Requests, max_response_bytes=len(FILE) - 1)
    monkeypatch.setattr(attachments, "Requests", small)

    output = await _run(*BLOCKS[0], "a1")

    assert set(output) == {"error"}
    assert "larger than" in output["error"]
