"""A local stand-in for AI/ML API's tools API, reached over real HTTP, and what
the run block's tests share."""

from collections.abc import AsyncIterator, Callable
from typing import Any

import pytest
import pytest_asyncio
from aiohttp import web
from pydantic import BaseModel

from backend.blocks.aiml_tools import _api, _tool_run
from backend.blocks.aiml_tools._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.blocks.aiml_tools.run import AimlToolsRunBlock
from backend.data.execution import ExecutionContext
from backend.util.exceptions import BlockError, BlockExecutionError
from backend.util.request_test_helpers import serve

TOOL = "serpapi/walmart-product-reviews"
RESULT = {"reviews": [{"rating": 5, "text": "Quiet."}]}
CEILING = 0.4


class Received(BaseModel):
    method: str
    path: str
    authorization: str | None
    body: dict[str, Any] | None


class FakeAiml:
    """Answers each request with the next of ``replies``; the last one repeats."""

    def __init__(self):
        self.replies: list[Callable[[web.Request], web.Response]] = []
        self.received: list[Received] = []
        # What the blocks waited between requests, noted instead of slept.
        self.waits: list[float] = []

    def will(
        self,
        body: Any,
        *,
        status: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.replies.append(
            lambda _: web.json_response(body, status=status, headers=headers)
        )

    def will_refuse(
        self, status: int, code: str, message: str, headers: dict | None = None
    ) -> None:
        error = {"message": message, "type": "api_error", "code": code}
        self.will({"error": error}, status=status, headers=headers)

    def will_drop_the_connection(self) -> None:
        def drop(request: web.Request) -> web.Response:
            assert request.transport is not None
            request.transport.close()
            return web.Response()

        self.replies.append(drop)

    @property
    def calls(self) -> list[tuple[str, str]]:
        return [(request.method, request.path) for request in self.received]

    async def handle(self, request: web.Request) -> web.Response:
        self.received.append(
            Received(
                method=request.method,
                path=request.path,
                authorization=request.headers.get("Authorization"),
                body=await request.json() if request.can_read_body else None,
            )
        )
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return reply(request)


@pytest_asyncio.fixture
async def aiml(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[FakeAiml]:
    fake = FakeAiml()
    app = web.Application()
    app.router.add_route("*", "/{path:.*}", fake.handle)
    runner, url = await serve(app)

    async def note_wait(seconds: float) -> None:
        fake.waits.append(seconds)

    monkeypatch.setattr(_api.settings.config, "aiml_tools_base_url", url)
    monkeypatch.setattr(_api, "sleep", note_wait)
    monkeypatch.setattr(_tool_run, "sleep", note_wait)
    try:
        yield fake
    finally:
        await runner.cleanup()


def run_reply(
    status: str = "completed", quoted: Any = 0.02, actual: Any = 0.0195, **fields: Any
) -> dict[str, Any]:
    cost = {"quoted_usd": quoted, "actual_usd": actual, "credits": 39000}
    return {
        "id": "run_1",
        "tool": TOOL,
        "status": status,
        "is_error": False,
        "cost": {**cost, "over_max": False},
        "output": RESULT if status == "completed" else None,
        **fields,
    }


def queued(poll_ms: int = 700, **fields: Any) -> dict[str, Any]:
    # A run still going has charged nothing yet, and may say so.
    return run_reply("queued", actual=0, next_poll_hint_ms=poll_ms, **fields)


async def run_tool(block: AimlToolsRunBlock, **inputs: Any) -> list[tuple[str, Any]]:
    data = {
        "credentials": TEST_CREDENTIALS_INPUT,
        "tool": TOOL,
        "input": {"product_id": "42"},
        "max_cost_usd": CEILING,
        **inputs,
    }
    outputs = block.execute(
        data, credentials=TEST_CREDENTIALS, execution_context=ExecutionContext()
    )
    return [output async for output in outputs]


async def fail_tool(block: AimlToolsRunBlock, **inputs: Any) -> BlockError:
    with pytest.raises(BlockExecutionError) as raised:
        await run_tool(block, **inputs)
    return raised.value


def recorded_cost(block: AimlToolsRunBlock) -> float | None:
    stats = block.execution_stats
    assert stats.provider_cost_type == "cost_usd"
    return stats.provider_cost
