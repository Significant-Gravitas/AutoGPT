"""A local model server, as Ollama is under ``CHAT_USE_LOCAL=true``, for tests
of the helpers ``get_openai_client()`` serves.

It answers OpenAI's chat completions over real HTTP for the models it has, and
any other model as Ollama does: a 404 naming it. ``local_transport`` points the
chat config at it, so the code under test reaches it through its real client.
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest
from aiohttp import web

from backend.copilot.config import ChatConfig
from backend.util import clients
from backend.util.request_test_helpers import serve

# The operator's chat model (``CHAT_FAST_STANDARD_MODEL``).
LOCAL_MODEL = "local-test-model:1b"


class LocalModelServer:
    """``replies`` holds the models this server has and what each answers;
    ``models`` is the model each request named, in order, and ``most_at_once``
    the most requests it was answering at the same time. Each answer takes
    ``delay`` seconds, as a slow local model's does. With ``overlap_wait`` set,
    each answer first waits up to that many seconds for a second request to
    arrive, so a test can make two requests overlap without guessing a delay."""

    def __init__(self) -> None:
        self.replies: dict[str, str] = {}
        self.models: list[str] = []
        self.delay = 0.0
        self.overlap_wait = 0.0
        self.most_at_once = 0
        self._answering = 0
        self._overlapped = asyncio.Event()

    async def chat_completions(self, request: web.Request) -> web.Response:
        model = (await request.json())["model"]
        self.models.append(model)
        self._answering += 1
        self.most_at_once = max(self.most_at_once, self._answering)
        if self._answering > 1:
            self._overlapped.set()
        try:
            if self.overlap_wait:
                try:
                    async with asyncio.timeout(self.overlap_wait):
                        await self._overlapped.wait()
                except TimeoutError:
                    pass  # No second request came: answer, and let the test say so.
            await asyncio.sleep(self.delay)
        finally:
            self._answering -= 1
        if model not in self.replies:
            # Ollama 0.40's answer, word for word.
            return web.json_response(
                {
                    "error": {
                        "message": f"model '{model}' not found",
                        "type": "not_found_error",
                        "param": None,
                        "code": None,
                    }
                },
                status=404,
            )
        return web.json_response(
            {
                "id": "chatcmpl-local",
                "object": "chat.completion",
                "created": 0,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": self.replies[model],
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            }
        )


@asynccontextmanager
async def local_transport() -> AsyncIterator[LocalModelServer]:
    """A ``LocalModelServer`` the chat config routes to, with ``LOCAL_MODEL`` as
    the chat model, the way ``CHAT_USE_LOCAL=true``, ``CHAT_BASE_URL`` and
    ``CHAT_FAST_STANDARD_MODEL`` set one up."""
    server = LocalModelServer()
    app = web.Application()
    app.router.add_post("/v1/chat/completions", server.chat_completions)
    runner, url = await serve(app)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            "backend.copilot.sdk.env.config",
            ChatConfig(
                use_local=True,
                api_key="ollama",
                base_url=f"{url}/v1",
                fast_standard_model=LOCAL_MODEL,
            ),
        )
        _reset_clients()
        try:
            yield server
        finally:
            await clients._get_local_openai_client().close()
            _reset_clients()
            await runner.cleanup()


def _reset_clients() -> None:
    """Drop the cached clients, so the next ``get_openai_client()`` reads the
    chat config as it is now, and what ``helper_model`` logs once per process,
    so each test sees its own first time."""
    clients.get_openai_client.cache_clear()
    clients._get_local_openai_client.cache_clear()
    clients._log_replaced_cloud_model.cache_clear()
    clients._warn_unknown_vendor.cache_clear()
