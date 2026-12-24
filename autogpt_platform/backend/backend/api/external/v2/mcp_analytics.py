"""Usage analytics for the MCP server, through PostHog's MCP Analytics.

`instrument` hands the server to PostHog's SDK (`posthog.mcp`), which sends
`$mcp_initialize`, `$mcp_tools_list` and `$mcp_tool_call`: which tool was
called, whether it worked, how long it took and which client called it, for
the platform user whose credential made the request (see "MCP server" in
`docs/engineering/tracking-plan.md`).

What a call carries never leaves: an event is sent with the properties in
`SENT_PROPERTIES` and the client's own markers in `CLIENT_PROPERTIES`, and
nothing else, so the arguments, the result and the error text, and with them
a workflow's inputs and outputs and a file's contents, stay out of PostHog.
Nor does the SDK change anything a client
sees: it adds no tool parameters (`context`, `llm_model`, `conversation_id`),
which directory reviewers flag, and no text to a result.
"""

import asyncio
from collections.abc import Callable
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types.version import MODERN_PROTOCOL_VERSIONS
from posthog import Posthog
from posthog.mcp import McpAnalytics
from posthog.mcp import instrument as instrument_server
from posthog.mcp.types import MCPAnalyticsOptions, PostHogCaptureEvent

from backend.util.posthog_client import new_posthog_client
from backend.util.settings import Settings

# The emitter, as the tracking plan's `source` base property names it.
SOURCE = "mcp_server"

# The only properties an event is sent with: what was called, how it went and
# which client called it (the tracking plan's "MCP server" table), and the
# base properties. Everything else the SDK builds is dropped, so the
# arguments (`$mcp_parameters`), the result (`$mcp_response`) and the error
# text (`$mcp_error_message`) never leave, nor does a property a later SDK
# adds until it is reviewed and listed here. `$process_person_profile` is
# left out too: the SDK sets it false on an event it has no identity for,
# and `for_user` sets the user instead.
SENT_PROPERTIES = frozenset(
    {
        "$mcp_tool_name",
        "$mcp_resource_name",
        "$mcp_is_error",
        "$mcp_error_type",
        "$mcp_error_status",
        "$mcp_duration_ms",
        "$mcp_input_keys",
        "$mcp_listed_tool_names",
        "$mcp_client_name",
        "$mcp_client_version",
        "$mcp_client_user_agent",
        "$mcp_vendor_client",
        "$mcp_protocol_version",
        "$mcp_server_name",
        "$mcp_server_version",
        "$mcp_server_build",
        "$mcp_interface",
        "$mcp_source",
        "$session_id",
        "environment",
        "source",
    }
)


# What the PostHog client itself adds to every event it sends: the build
# (`revision`, a super property of every backend client) and its own SDK and
# ingestion markers. The client's last step before queueing keeps these and
# `SENT_PROPERTIES` only, so nothing it merges in after `for_user`, such as a
# PostHog context tag, goes out unlisted.
CLIENT_PROPERTIES = frozenset(
    {"revision", "$lib", "$lib_version", "$geoip_disable", "$is_server", "$release_id"}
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
    server: MCPServer, current_user: Callable[[], str | None]
) -> MCPAnalytics | None:
    """Send the server's usage to PostHog, for the user `current_user` names
    for the running request. None with analytics off.

    The events go through a client of the server's own: the 7.x SDK labels
    everything its client sends as MCP's, the flag requests included.
    """
    client = new_posthog_client(before_send=listed_properties_only)
    if client is None:
        return None
    try:
        settings = Settings()
        base_properties = {
            "environment": settings.config.app_env.value,
            "source": SOURCE,
        }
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
    except Exception:
        client.shutdown()
        raise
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
    properties = {
        key: value
        for key, value in event.get("properties", {}).items()
        if key in SENT_PROPERTIES
    }
    # On 2026-07-28 there is no `initialize` for the SDK to mint a session at,
    # so posthog 7.x falls back to the process's own session, which every such
    # caller shares: better no session than one that joins different people.
    if properties.get("$mcp_protocol_version") in MODERN_PROTOCOL_VERSIONS:
        properties.pop("$session_id", None)
    event["properties"] = properties
    return event


def listed_properties_only(message: dict[str, Any]) -> dict[str, Any]:
    """The analytics client's last step: the event as queued, with only the
    properties `SENT_PROPERTIES` and `CLIENT_PROPERTIES` list."""
    message["properties"] = {
        key: value
        for key, value in (message.get("properties") or {}).items()
        if key in SENT_PROPERTIES or key in CLIENT_PROPERTIES
    }
    return message
