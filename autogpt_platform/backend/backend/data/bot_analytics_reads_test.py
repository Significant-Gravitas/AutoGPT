"""Tests for bot_analytics_reads query builders (timezone independence and row mapping)."""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import pytest

from backend.data import bot_analytics_reads


@pytest.mark.asyncio
async def test_get_bot_analytics_summary_compares_naive_utc():
    mock_query = AsyncMock(
        side_effect=[
            [
                {
                    "messages": 3,
                    "replies": 1,
                    "commands": 1,
                    "errors": 1,
                    "avg_reply_ms": 1000.0,
                }
            ],
            [{"live": 2}],
        ]
    )
    with patch.object(bot_analytics_reads, "query_raw_with_schema", mock_query):
        summary = await bot_analytics_reads.get_bot_analytics_summary(
            platform="DISCORD", days=1
        )

    assert summary.live_servers == 2
    assert summary.messages_received == 3
    assert summary.replies_sent == 1
    assert summary.commands_used == 1
    assert summary.stream_errors == 1
    assert summary.avg_reply_ms == 1000.0
    assert summary.error_rate == pytest.approx(1 / 3)

    sql, cutoff, plat = mock_query.await_args_list[0].args
    assert "($1::timestamptz AT TIME ZONE 'UTC')" in sql
    assert cutoff.tzinfo == timezone.utc
    assert plat == "DISCORD"


@pytest.mark.asyncio
async def test_get_bot_message_timeseries_uses_naive_utc_trunc_and_cutoff():
    bucket = datetime(2026, 12, 13, 0, 0)
    mock_query = AsyncMock(
        return_value=[{"day": bucket, "messages": 4, "replies": 3, "errors": 0}]
    )
    with patch.object(bot_analytics_reads, "query_raw_with_schema", mock_query):
        points = await bot_analytics_reads.get_bot_message_timeseries(
            platform="SLACK", days=7
        )

    assert len(points) == 1
    assert points[0].date == bucket
    assert points[0].messages == 4
    assert points[0].replies == 3
    assert points[0].errors == 0

    sql, cutoff, plat = mock_query.await_args.args
    assert "date_trunc('day', \"createdAt\") AS day" in sql
    assert '"createdAt" AT TIME ZONE' not in sql
    assert "($1::timestamptz AT TIME ZONE 'UTC')" in sql
    assert cutoff.tzinfo == timezone.utc
    assert plat == "SLACK"


@pytest.mark.asyncio
async def test_get_bot_top_servers_and_command_usage_compare_naive_utc():
    mock_query = AsyncMock(
        side_effect=[
            [
                {
                    "server_id": "srv-1",
                    "platform": "DISCORD",
                    "name": "Server One",
                    "messages": 5,
                    "commands": 2,
                }
            ],
            [{"command": "/stitch-count", "platform": "DISCORD", "uses": 2}],
        ]
    )
    with patch.object(bot_analytics_reads, "query_raw_with_schema", mock_query):
        servers = await bot_analytics_reads.get_bot_top_servers(
            platform="DISCORD", days=1, limit=10
        )
        commands = await bot_analytics_reads.get_bot_command_usage(
            platform=None, days=1
        )

    assert len(servers) == 1
    assert servers[0].server_id == "srv-1"
    srv_sql, _, srv_plat, srv_limit = mock_query.await_args_list[0].args
    assert "e.\"createdAt\" >= ($1::timestamptz AT TIME ZONE 'UTC')" in srv_sql
    assert 'AND e."platform"::text = $2' in srv_sql
    assert "LIMIT $3::int" in srv_sql
    assert srv_plat == "DISCORD"
    assert srv_limit == 10

    assert len(commands) == 1
    assert commands[0].command == "/stitch-count"
    cmd_sql, _ = mock_query.await_args_list[1].args
    assert "AND \"createdAt\" >= ($1::timestamptz AT TIME ZONE 'UTC')" in cmd_sql
