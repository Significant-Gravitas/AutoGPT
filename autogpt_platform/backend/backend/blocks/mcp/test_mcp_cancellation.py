import asyncio
from contextlib import suppress
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.blocks.mcp.client import MCPClient
from backend.blocks.mcp.protocol import MCPProtocolEra

_HANG_SECONDS = 10.0


@pytest.mark.asyncio
@pytest.mark.parametrize("era", [MCPProtocolEra.LEGACY, MCPProtocolEra.MODERN])
async def test_cancelled_call_tool_emits_notifications_cancelled(era: MCPProtocolEra):
    client = MCPClient("https://mcp.example.com/mcp")
    client.era = era
    client.protocol_version = (
        "2025-03-26" if era is MCPProtocolEra.LEGACY else "2026-07-28"
    )
    if era is MCPProtocolEra.LEGACY:
        client._session_id = "sess-1"

    sent: list[tuple[str, dict | None, int | None]] = []
    started = asyncio.Event()

    async def slow_post(payload: dict, headers: dict[str, str]):
        started.set()
        await asyncio.sleep(_HANG_SECONDS)

    async def capture_notification(
        method: str,
        params: dict | None = None,
        headers: dict[str, str] | None = None,
        *,
        retry_max_attempts: int = 3,
    ):
        sent.append((method, params, retry_max_attempts))

    with (
        patch.object(client, "_post", side_effect=slow_post),
        patch.object(client, "_send_notification", side_effect=capture_notification),
    ):
        task = asyncio.create_task(client.call_tool("slow_tool", {"x": 1}))
        try:
            await asyncio.wait_for(started.wait(), timeout=_HANG_SECONDS)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    assert len(sent) == 1
    method, params, retries = sent[0]
    assert method == "notifications/cancelled"
    assert params is not None
    assert isinstance(params["requestId"], int)
    assert params["reason"] == "Client cancelled request"
    assert retries == 1


@pytest.mark.asyncio
async def test_cancelled_initialize_does_not_emit_notifications_cancelled():
    client = MCPClient("https://mcp.example.com/mcp")
    sent: list[str] = []
    started = asyncio.Event()

    async def slow_post(payload: dict, headers: dict[str, str]):
        started.set()
        await asyncio.sleep(_HANG_SECONDS)

    async def capture_notification(method: str, *_args, **_kwargs):
        sent.append(method)

    with (
        patch.object(client, "_post", side_effect=slow_post),
        patch.object(client, "_send_notification", side_effect=capture_notification),
    ):
        task = asyncio.create_task(client._legacy_initialize())
        try:
            await asyncio.wait_for(started.wait(), timeout=_HANG_SECONDS)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            if not task.done():
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task

    assert sent == []


@pytest.mark.asyncio
async def test_close_preserves_session_id_on_cancel_and_transient_errors_until_success():
    client = MCPClient("https://mcp.example.com/mcp")
    client._session_id = "sess-1"

    async def cancelled_delete(*_args, **_kwargs):
        await asyncio.sleep(_HANG_SECONDS)

    with patch("backend.blocks.mcp.client.Requests") as MockRequests:
        MockRequests.return_value.delete = AsyncMock(side_effect=cancelled_delete)
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(client.close(), timeout=0.05)

    assert client._session_id == "sess-1"

    with patch("backend.blocks.mcp.client.Requests") as MockRequests:
        MockRequests.return_value.delete = AsyncMock(
            return_value=MagicMock(status=503)
        )
        await client.close()

    assert client._session_id == "sess-1"

    with patch("backend.blocks.mcp.client.Requests") as MockRequests:
        MockRequests.return_value.delete = AsyncMock(
            return_value=MagicMock(status=204)
        )
        await client.close()

    assert client._session_id is None
