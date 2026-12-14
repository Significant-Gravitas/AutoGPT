"""A fake Anthropic Messages API for tests that run the real Claude Code CLI.

It records every model call and answers each with a short streamed text
reply whose input usage grows with the conversation, so a CLI given
``real_cli_test_support.compacting_cli_env`` compacts after a couple of big
turns. The CLI's compaction request gets a summary for its reply.
"""

import json
import uuid
from typing import Any

from aiohttp import web
from pydantic import BaseModel

SUMMARY_REPLY = "<summary>Earlier turns.</summary>"
TURN_REPLY = "noted"


class CapturedRequest(BaseModel):
    """One model call the fake API received."""

    path: str
    headers: dict[str, str]
    body: str

    def payload(self) -> dict[str, Any]:
        """The request body, parsed."""
        return json.loads(self.body)


async def start_fake_anthropic_api(
    captured: list[CapturedRequest],
) -> tuple[web.AppRunner, int]:
    """Serve the fake API on a free local port; returns the runner, which
    the caller cleans up, and the port.

    ``POST /v1/messages`` is recorded into *captured* and answered;
    ``/v1/messages/count_tokens`` answers 1; any other path, such as the
    CLI's account probes, gets a 404 so it falls through at once.
    """

    async def messages(request: web.Request) -> web.StreamResponse:
        body = await request.text()
        captured.append(
            CapturedRequest(path=request.path, headers=dict(request.headers), body=body)
        )
        payload = json.loads(body)
        compacting = is_summary_request(payload)
        text = SUMMARY_REPLY if compacting else TURN_REPLY
        tokens = 1 if compacting else len(json.dumps(payload.get("messages"))) // 4
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for event in reply_events(payload.get("model", ""), text, tokens):
            await response.write(
                f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()
            )
        await response.write_eof()
        return response

    async def count_tokens(_: web.Request) -> web.Response:
        return web.json_response({"input_tokens": 1})

    app = web.Application(client_max_size=1024**3)
    app.router.add_post("/v1/messages", messages)
    app.router.add_post("/v1/messages/count_tokens", count_tokens)
    app.router.add_route("*", "/{tail:.*}", _not_found)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
    except BaseException:
        await runner.cleanup()
        raise
    return runner, runner.addresses[0][1]


def is_summary_request(payload: dict[str, Any]) -> bool:
    """The CLI's compaction request: its last message asks for the summary."""
    last = (payload.get("messages") or [{}])[-1]
    return "detailed summary of the conversation" in json.dumps(last)


def reply_events(model: str, text: str, input_tokens: int) -> list[dict[str, Any]]:
    """The stream events of one text reply that reports *input_tokens*."""
    usage = {"input_tokens": input_tokens, "output_tokens": 1}
    return [
        {
            "type": "message_start",
            "message": {
                "id": f"msg_stub_{uuid.uuid4().hex}",
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": usage,
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": text},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": usage,
        },
        {"type": "message_stop"},
    ]


async def _not_found(_: web.Request) -> web.Response:
    return web.Response(status=404)
