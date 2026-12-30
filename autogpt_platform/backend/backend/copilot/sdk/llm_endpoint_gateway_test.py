import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from aiohttp import ClientSession, web
from openai import AsyncOpenAI

from backend.copilot.llm_endpoints import LlmEndpoint
from backend.copilot.sdk.llm_endpoint_gateway import LlmEndpointGateway
from backend.copilot.sdk.openai_translate import ToolNames

KEY = "sk-secret-endpoint-key"


class _Upstream:
    """An OpenAI-style server that records what it is sent."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.headers: list[dict] = []
        self.reply: web.StreamResponse | None = None
        self.status = 200
        self.error_text = "model not found"
        self.stream_chunks: list[dict] = []
        self.completion: dict = {
            "choices": [{"message": {"content": "pong"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
        }

    async def handle(self, request: web.Request) -> web.StreamResponse:
        body = await request.json()
        self.requests.append(body)
        self.headers.append(dict(request.headers))
        if self.status != 200:
            return web.json_response(
                {"error": {"message": self.error_text}}, status=self.status
            )
        if not body.get("stream"):
            return web.json_response(self.completion)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for chunk in self.stream_chunks:
            await response.write(f"data: {json.dumps(chunk)}\n\n".encode())
        await response.write(b"data: [DONE]\n\n")
        return response


@asynccontextmanager
async def _running(
    upstream: _Upstream, **endpoint_fields
) -> AsyncIterator[LlmEndpointGateway]:
    app = web.Application()
    app.router.add_post("/v1/chat/completions", upstream.handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    base = f"http://127.0.0.1:{port}/v1"
    endpoint = LlmEndpoint(
        id="e",
        name="Local box",
        base_url=base,
        api_key=KEY,
        models=("llama3",),
        **endpoint_fields,
    )
    client = AsyncOpenAI(api_key=KEY, base_url=base, max_retries=0)
    gateway = LlmEndpointGateway(endpoint, "llama3", client=client)
    try:
        async with gateway:
            yield gateway
    finally:
        await client.close()
        await runner.cleanup()


def _auth(gateway: LlmEndpointGateway) -> dict[str, str]:
    return {"Authorization": f"Bearer {gateway.auth_token}"}


PAYLOAD = {
    "model": "claude-haiku-4-5",
    "max_tokens": 32000,
    "messages": [{"role": "user", "content": "ping"}],
}


@pytest.mark.asyncio
async def test_non_streamed_round_trip_uses_endpoint_model_and_key():
    upstream = _Upstream()
    async with _running(upstream) as gw, ClientSession() as http:
        async with http.post(
            f"{gw.base_url}/v1/messages", json=PAYLOAD, headers=_auth(gw)
        ) as r:
            body = await r.json()
    assert r.status == 200
    assert body["content"] == [{"type": "text", "text": "pong"}]
    assert body["usage"] == {"input_tokens": 3, "output_tokens": 1}
    sent = upstream.requests[0]
    assert sent["model"] == "llama3" and sent["max_tokens"] == 8192
    assert upstream.headers[0]["Authorization"] == f"Bearer {KEY}"


@pytest.mark.asyncio
async def test_streamed_tool_call():
    upstream = _Upstream()
    upstream.stream_chunks = [
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c1",
                                "function": {
                                    "name": "Bash",
                                    "arguments": '{"c": "ls"}',
                                },
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        },
        {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 4}},
    ]
    async with _running(upstream) as gw, ClientSession() as http:
        async with http.post(
            f"{gw.base_url}/v1/messages?beta=true",
            json={
                **PAYLOAD,
                "stream": True,
                "tools": [{"name": "Bash", "input_schema": {"type": "object"}}],
            },
            headers=_auth(gw),
        ) as r:
            text = await r.text()
    assert r.status == 200
    assert upstream.requests[0]["stream_options"] == {"include_usage": True}
    assert "event: message_start" in text and "event: message_stop" in text
    assert '"name": "Bash"' in text and '"stop_reason": "tool_use"' in text


@pytest.mark.asyncio
async def test_a_stream_that_stops_early_is_an_error_not_a_finished_answer():
    upstream = _Upstream()
    upstream.stream_chunks = [{"choices": [{"delta": {"content": "half an ans"}}]}]
    async with _running(upstream) as gw, ClientSession() as http:
        async with http.post(
            f"{gw.base_url}/v1/messages?beta=true",
            json={**PAYLOAD, "stream": True},
            headers=_auth(gw),
        ) as r:
            text = await r.text()
    assert "event: error" in text
    assert "event: message_stop" not in text


@pytest.mark.asyncio
async def test_the_upstream_stream_is_closed_when_the_cli_has_already_gone():
    class _Stream:
        closed = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

        async def close(self):
            self.closed = True

    class _GoneResponse:
        async def prepare(self, _request):
            raise ConnectionResetError("closing transport")

    stream = _Stream()
    gw = LlmEndpointGateway.__new__(LlmEndpointGateway)
    gw._client = MagicMock()
    gw._client.chat.completions.create = AsyncMock(return_value=stream)
    gw.model = "m"
    with patch(
        "backend.copilot.sdk.llm_endpoint_gateway.web.StreamResponse",
        return_value=_GoneResponse(),
    ):
        with pytest.raises(ConnectionResetError):
            await gw._stream(MagicMock(), {"messages": []}, ToolNames())
    assert stream.closed


@pytest.mark.asyncio
async def test_requests_without_the_token_are_refused():
    upstream = _Upstream()
    async with _running(upstream) as gw, ClientSession() as http:
        async with http.post(f"{gw.base_url}/v1/messages", json=PAYLOAD) as none:
            pass
        async with http.post(
            f"{gw.base_url}/v1/messages",
            json=PAYLOAD,
            headers={"Authorization": f"Bearer {KEY}"},
        ) as wrong:
            pass
        async with http.post(
            f"{gw.base_url}/v1/messages",
            json=PAYLOAD,
            headers={"x-api-key": gw.auth_token},
        ) as header_ok:
            pass
    assert (none.status, wrong.status, header_ok.status) == (401, 401, 200)
    assert len(upstream.requests) == 1


@pytest.mark.asyncio
async def test_gateway_token_is_not_the_endpoint_key():
    async with _running(_Upstream()) as gw:
        assert gw.auth_token != KEY and KEY not in gw.base_url
        assert gw.base_url.startswith("http://127.0.0.1:")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,expected,fragment",
    [
        (404, 404, "model not found"),
        (400, 400, "model not found"),
        (401, 400, "rejected the API key"),
        (402, 400, "answered 402"),
        (500, 502, "answered 500"),
    ],
)
async def test_endpoint_errors_are_translated(status, expected, fragment):
    upstream = _Upstream()
    upstream.status = status
    async with _running(upstream) as gw, ClientSession() as http:
        async with http.post(
            f"{gw.base_url}/v1/messages", json=PAYLOAD, headers=_auth(gw)
        ) as r:
            body = await r.json()
    assert r.status == expected
    assert fragment in body["error"]["message"]
    assert gw.last_failure == body["error"]["message"]


@pytest.mark.asyncio
async def test_error_text_never_carries_the_key():
    upstream = _Upstream()
    upstream.status = 500
    upstream.error_text = f"bad request for {KEY}"
    async with _running(upstream) as gw, ClientSession() as http:
        async with http.post(
            f"{gw.base_url}/v1/messages", json=PAYLOAD, headers=_auth(gw)
        ) as r:
            text = await r.text()
    assert KEY not in text and "[REDACTED]" in text


@pytest.mark.asyncio
async def test_unreachable_endpoint_says_so():
    upstream = _Upstream()
    async with _running(upstream) as gw, ClientSession() as http:
        gw._client = AsyncOpenAI(
            api_key=KEY, base_url="http://127.0.0.1:1/v1", max_retries=0
        )
        async with http.post(
            f"{gw.base_url}/v1/messages", json=PAYLOAD, headers=_auth(gw)
        ) as r:
            body = await r.json()
    assert r.status == 400 and "Could not reach Local box" in body["error"]["message"]


@pytest.mark.asyncio
async def test_count_tokens_and_bad_body():
    async with _running(_Upstream()) as gw, ClientSession() as http:
        async with http.post(
            f"{gw.base_url}/v1/messages/count_tokens", json=PAYLOAD, headers=_auth(gw)
        ) as r:
            counted = await r.json()
        async with http.post(
            f"{gw.base_url}/v1/messages", data=b"nope", headers=_auth(gw)
        ) as bad:
            pass
    assert counted["input_tokens"] > 0 and bad.status == 400


@pytest.mark.asyncio
async def test_close_stops_listening_and_base_url_is_unavailable():
    gw = LlmEndpointGateway(
        LlmEndpoint(id="e", name="n", base_url="http://127.0.0.1:9/v1", models=("m",)),
        "m",
    )
    with pytest.raises(RuntimeError):
        _ = gw.base_url
    await gw.start()
    url = gw.base_url
    await gw.close()
    async with ClientSession() as http:
        with pytest.raises(Exception):
            await http.get(f"{url}/healthz")


def test_a_short_or_empty_key_does_not_mangle_the_error():
    for key in ("", "local"):
        endpoint = LlmEndpoint(
            id="e",
            name="E",
            base_url="http://localhost:1/v1",
            api_key=key,  # type: ignore[arg-type]
            models=("m",),
        )
        assert endpoint.redact("localhost refused") == "localhost refused"


@pytest.mark.asyncio
async def test_error_inside_a_stream_never_logs_the_key(caplog):
    upstream = _Upstream()
    upstream.stream_chunks = [{"error": {"message": f"worker died holding {KEY}"}}]
    async with _running(upstream) as gw, ClientSession() as http:
        async with http.post(
            f"{gw.base_url}/v1/messages",
            json={**PAYLOAD, "stream": True},
            headers=_auth(gw),
        ) as r:
            text = await r.text()
    assert "event: error" in text
    assert "[REDACTED]" in text and KEY not in text
    assert KEY not in caplog.text
    assert not [record for record in caplog.records if record.exc_info]
