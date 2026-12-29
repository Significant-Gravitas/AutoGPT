"""Loopback gateway that lets the SDK engine talk to an OpenAI-style endpoint.

The Claude Agent SDK CLI, the engine that runs a Local PC chat's tools on the
user's machine, speaks Anthropic's Messages protocol only. For a chat set to
an operator-registered endpoint (see ``copilot.llm_endpoints``) a gateway is
started for the turn: the CLI is pointed at it, it translates each request to
a chat completion (``openai_translate``), sends it to the endpoint with the
endpoint's own key, and translates the answer back.

The key never reaches the CLI: the CLI gets a one-off token that only this
gateway accepts, and the gateway listens on loopback only.
"""

from __future__ import annotations

import asyncio
import json
import logging
import secrets
from contextlib import suppress
from typing import Any, cast

import openai
from aiohttp import web
from openai import AsyncOpenAI

from backend.copilot.llm_endpoints import LlmEndpoint, get_llm_endpoint_client
from backend.copilot.sdk.openai_translate import (
    EndpointStreamError,
    StreamTranslator,
    ToolNames,
    build_chat_request,
    estimate_input_tokens,
    message_from_completion,
)

logger = logging.getLogger(__name__)

_MAX_REQUEST_BYTES = 64 * 1024 * 1024
_MAX_ERROR_CHARS = 300
# What an upstream status becomes for the CLI. 401 and 403 are not relayed:
# the CLI would read them as a bad Anthropic login.
# Failures no retry can clear (a rejected key, no credit, a server that is not
# running) go out as a 400: the CLI retries 5xx with backoff, and would keep
# asking before showing the message that names the endpoint.
_NOT_RETRIED = 400
_MIN_REDACTED_KEY_CHARS = 8
_RELAYED = {
    400: "invalid_request_error",
    404: "not_found_error",
    429: "rate_limit_error",
}


def _error_body(error_type: str, message: str) -> dict[str, Any]:
    return {"type": "error", "error": {"type": error_type, "message": message}}


class LlmEndpointGateway:
    def __init__(
        self,
        endpoint: LlmEndpoint,
        model: str,
        *,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self._endpoint = endpoint
        self.model = model
        self._client = client or get_llm_endpoint_client(endpoint)
        self._auth_token = secrets.token_urlsafe(32)
        self._runner: web.AppRunner | None = None
        self._base_url: str | None = None
        # The last failure the endpoint caused, in words the user can act on.
        self.last_failure: str | None = None

    @property
    def base_url(self) -> str:
        if self._base_url is None:
            raise RuntimeError("LLM endpoint gateway is not running")
        return self._base_url

    @property
    def auth_token(self) -> str:
        return self._auth_token

    async def start(self) -> None:
        if self._runner is not None:
            return
        application = web.Application(client_max_size=_MAX_REQUEST_BYTES)
        application.router.add_post("/v1/messages", self._handle_messages)
        application.router.add_post(
            "/v1/messages/count_tokens", self._handle_count_tokens
        )
        application.router.add_get("/healthz", self._handle_health)
        runner = web.AppRunner(application, access_log=None, shutdown_timeout=2)
        await runner.setup()
        self._runner = runner
        try:
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            server = cast(asyncio.Server | None, site._server)
            if server is None or not server.sockets:
                raise RuntimeError("LLM endpoint gateway failed to bind")
            port = int(server.sockets[0].getsockname()[1])
        except BaseException:
            await self.close()
            raise
        self._base_url = f"http://127.0.0.1:{port}"

    async def close(self) -> None:
        runner, self._runner = self._runner, None
        self._base_url = None
        if runner is not None:
            with suppress(Exception):
                await asyncio.wait_for(runner.cleanup(), timeout=5)

    async def __aenter__(self) -> "LlmEndpointGateway":
        await self.start()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    # -- request handling ---------------------------------------------------

    def _authorized(self, request: web.Request) -> bool:
        header = request.headers.get("Authorization", "")
        supplied = (
            header[7:] if header.lower().startswith("bearer ") else None
        ) or request.headers.get("x-api-key", "")
        return secrets.compare_digest(supplied, self._auth_token)

    async def _handle_health(self, request: web.Request) -> web.Response:
        if not self._authorized(request):
            return self._refuse(401, "authentication_error", "Unauthorized")
        return web.json_response({"status": "ok"})

    async def _handle_count_tokens(self, request: web.Request) -> web.Response:
        payload = await self._read_json(request)
        if isinstance(payload, web.Response):
            return payload
        return web.json_response({"input_tokens": estimate_input_tokens(payload)})

    async def _handle_messages(self, request: web.Request) -> web.StreamResponse:
        payload = await self._read_json(request)
        if isinstance(payload, web.Response):
            return payload
        names = ToolNames()
        body = build_chat_request(
            payload,
            model=self.model,
            names=names,
            max_output_tokens=self._endpoint.max_output_tokens,
        )
        if payload.get("stream"):
            return await self._stream(request, body, names)
        try:
            completion = await self._client.chat.completions.create(**body)
        except Exception as exc:
            return self._upstream_failure(exc)
        try:
            message = message_from_completion(
                completion.model_dump(), model=self.model, names=names
            )
        except EndpointStreamError as exc:
            return self._upstream_failure(exc)
        return web.json_response(message)

    async def _read_json(self, request: web.Request) -> dict[str, Any] | web.Response:
        if not self._authorized(request):
            return self._refuse(401, "authentication_error", "Unauthorized")
        try:
            payload = await request.json()
        except (ValueError, UnicodeDecodeError):
            return self._refuse(400, "invalid_request_error", "Body is not JSON")
        if not isinstance(payload, dict):
            return self._refuse(400, "invalid_request_error", "Body is not an object")
        return payload

    async def _stream(
        self, request: web.Request, body: dict[str, Any], names: ToolNames
    ) -> web.StreamResponse:
        try:
            stream = await self._client.chat.completions.create(
                **body, stream=True, stream_options={"include_usage": True}
            )
        except Exception as exc:
            return self._upstream_failure(exc)
        response = web.StreamResponse(
            headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"}
        )
        translator = StreamTranslator(model=self.model, names=names)
        # Preparing can fail when the CLI has already gone, so it sits inside
        # the block that closes the upstream stream.
        try:
            await response.prepare(request)
            for event in translator.start():
                await response.write(event)
            async for chunk in stream:
                for event in translator.feed(chunk.model_dump()):
                    await response.write(event)
            for event in translator.finish():
                await response.write(event)
        except (ConnectionResetError, asyncio.CancelledError):
            raise
        except Exception as exc:
            _status, error_type, message = self._describe(exc)
            self.last_failure = message
            await response.write(
                f"event: error\ndata: {json.dumps(_error_body(error_type, message))}\n\n".encode()
            )
        finally:
            with suppress(Exception):
                await stream.close()
        with suppress(ConnectionResetError):
            await response.write_eof()
        return response

    # -- errors -------------------------------------------------------------

    def _refuse(self, status: int, error_type: str, message: str) -> web.Response:
        return web.json_response(_error_body(error_type, message), status=status)

    def _describe(self, exc: Exception) -> tuple[int, str, str]:
        """Status, Anthropic error type and a message for an endpoint failure.

        The endpoint's own error text is kept (it names the real problem, such
        as an unknown model) with the key redacted in case a server echoes it.
        """
        name = self._endpoint.name
        if isinstance(exc, EndpointStreamError):
            return 502, "api_error", f"{name} {exc}"
        if isinstance(exc, openai.APIStatusError):
            detail = self._redact(str(exc.message) or "")[:_MAX_ERROR_CHARS]
            if exc.status_code in (401, 403):
                message = f"{name} rejected the API key set for it ({exc.status_code})."
            else:
                message = f"{name} answered {exc.status_code}: {detail}"
            if exc.status_code in (401, 402, 403):
                return _NOT_RETRIED, "invalid_request_error", message
            status = exc.status_code if exc.status_code in _RELAYED else 502
            return status, _RELAYED.get(status, "api_error"), message
        if isinstance(exc, openai.APITimeoutError):
            return 504, "api_error", f"{name} did not answer in time."
        if isinstance(exc, openai.APIConnectionError):
            return (
                _NOT_RETRIED,
                "invalid_request_error",
                f"Could not reach {name}. Is the server running?",
            )
        logger.exception("LLM endpoint gateway failed for %s", self._endpoint.id)
        return 502, "api_error", f"{name} failed to answer."

    def _redact(self, text: str) -> str:
        """Hide the key if the server echoed it. A short or empty key (a local
        server's placeholder) would also match ordinary words, so it is left."""
        # Held as ``api_key``, a name Sentry masks in frame variables.
        api_key = self._endpoint.api_key.get_secret_value()
        if len(api_key) < _MIN_REDACTED_KEY_CHARS:
            return text
        return text.replace(api_key, "[REDACTED]")

    def _upstream_failure(self, exc: Exception) -> web.Response:
        status, error_type, message = self._describe(exc)
        self.last_failure = message
        return self._refuse(status, error_type, message)
