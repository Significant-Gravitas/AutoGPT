"""Usage analytics for the MCP server, through PostHog's MCP Analytics.

`instrument` hands the server to PostHog's SDK (`posthog.mcp`), which sends
`$mcp_initialize`, `$mcp_tools_list` and `$mcp_tool_call`: which tool was
called, whether it worked, how long it took and which client called it, for
the platform user whose credential made the request (see "MCP server" in
`docs/engineering/tracking-plan.md`).

What a call carries never leaves: the arguments, the result and the error text
are dropped before an event is sent, so a workflow's inputs and outputs and a
file's contents stay out of PostHog. Nor does the SDK change anything a client
sees: it adds no tool parameters (`context`, `llm_model`, `conversation_id`),
which directory reviewers flag, and no text to a result.
"""

import asyncio
from collections.abc import Callable

from mcp.server.fastmcp import FastMCP
from posthog import Posthog
from posthog.mcp import McpAnalytics
from posthog.mcp import instrument as instrument_server
from posthog.mcp.types import MCPAnalyticsOptions, PostHogCaptureEvent

from backend.util.posthog_client import new_posthog_client
from backend.util.settings import Settings

# The emitter, as the tracking plan's `source` base property names it.
SOURCE = "mcp_server"

# What a call sent or got back, and anything else a person wrote.
CONTENT_PROPERTIES = frozenset(
    {
        "$mcp_parameters",
        "$mcp_response",
        "$mcp_error_message",
        "$mcp_intent",
        "$exception_list",
    }
)


class MCPAnalytics:
    """The analytics of a running MCP server.

    The SDK queues a request's events from a task of its own once the request
    is answered, so `flush` waits for those before anything reads the client.
    """

    def __init__(self, handle: McpAnalytics, client: Posthog) -> None:
        self._handle = handle
        self._client = client

    async def flush(self) -> None:
        """Wait until the events of the requests answered so far are queued."""
        await self._handle.flush()

    async def close(self) -> None:
        """Queue the events still in flight, send them, and stop the client."""
        await self._handle.flush()
        await asyncio.to_thread(self._client.shutdown)


def instrument(
    server: FastMCP, current_user: Callable[[], str | None]
) -> MCPAnalytics | None:
    """Send the server's usage to PostHog, for the user `current_user` names
    for the running request. None with analytics off.

    The events go through a client of the server's own: the 7.x SDK labels
    everything its client sends as MCP's, the flag requests included.
    """
    client = new_posthog_client()
    if client is None:
        return None
    settings = Settings()
    base_properties = {"environment": settings.config.app_env.value, "source": SOURCE}
    handle = instrument_server(
        server,
        client,
        MCPAnalyticsOptions(
            context=False,
            capture_model=False,
            enable_conversation_id=False,
            # Sentry has the errors, with the text this would carry.
            enable_exception_autocapture=False,
            # Not `identify`: see `for_user`.
            before_send=lambda event: for_user(event, current_user()),
            event_properties=lambda _request, _extra: base_properties,
            server_build=settings.config.sentry_release.strip() or None,
        ),
    )
    return MCPAnalytics(handle, client)


def for_user(
    event: PostHogCaptureEvent, user_id: str | None
) -> PostHogCaptureEvent | None:
    """The event as it is sent: for `user_id`, without what the call carried.

    Nothing without a user, as a made-up distinct id creates a person nobody
    can merge. The user comes from the request the event belongs to (the SDK
    queues an event from a task that copies the request's context), not from
    the SDK's `identify`, which keeps one identity per MCP session: on posthog
    7.x every request that names no session shares the process's, so the
    cached identity could be another caller's.
    """
    if not user_id:
        return None
    event["distinct_id"] = user_id
    event["properties"] = {
        key: value
        for key, value in event.get("properties", {}).items()
        if key not in CONTENT_PROPERTIES and key != "$process_person_profile"
    }
    return event
