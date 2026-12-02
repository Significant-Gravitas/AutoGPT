"""Tests for the Gmail metadata-only batch scanner."""

import json

import httpx
import pytest

from backend.integrations.inbox_discovery.gmail_scanner import (
    MAX_GMAIL_BATCH_SIZE,
    build_gmail_queries,
    has_gmail_search_scope,
    parse_multipart_batch_response,
    scan_gmail_inbox,
)


def _make_multipart_response(
    parts: list[tuple[str, int, dict]], boundary: str = "batch_resp_123"
) -> tuple[str, bytes]:
    chunks = []
    for cid, status, payload in parts:
        body = json.dumps(payload)
        chunks.append(
            f"--{boundary}\r\n"
            "Content-Type: application/http\r\n"
            f"Content-ID: <response-{cid}>\r\n"
            "\r\n"
            f"HTTP/1.1 {status} OK\r\n"
            "Content-Type: application/json; charset=UTF-8\r\n"
            "\r\n"
            f"{body}\r\n"
        )
    chunks.append(f"--{boundary}--\r\n")
    return (
        f"multipart/mixed; boundary={boundary}",
        "".join(chunks).encode("utf-8"),
    )


def test_gmail_scope_gate_accepts_search_scopes_and_rejects_metadata_only():
    assert has_gmail_search_scope(["https://www.googleapis.com/auth/gmail.readonly"])
    assert has_gmail_search_scope(["https://www.googleapis.com/auth/gmail.modify"])
    assert has_gmail_search_scope(["https://mail.google.com/"])
    # gmail.metadata cannot execute q= search queries
    assert not has_gmail_search_scope(
        ["https://www.googleapis.com/auth/gmail.metadata"]
    )
    assert not has_gmail_search_scope(["openid", "email", "profile"])


def test_build_gmail_queries_includes_dedicated_buckets_and_wide():
    queries = build_gmail_queries(lookback_days=60)
    ids = [q.query_id for q in queries]
    assert "d_github" in ids
    assert "d_linear" in ids
    assert any(qid.startswith("b_") for qid in ids)
    assert ids[-1] == "wide_discovery"
    assert all("-in:spam -in:trash" in q.q for q in queries)
    assert all("newer_than:60d" in q.q for q in queries)


def test_parse_multipart_batch_response_roundtrip():
    content_type, raw = _make_multipart_response(
        [
            ("d_github", 200, {"messages": [{"id": "m1"}]}),
            ("d_linear", 429, {"error": {"code": 429}}),
        ]
    )
    items = parse_multipart_batch_response(content_type, raw)
    assert len(items) == 2
    assert items[0] == ("d_github", 200, {"messages": [{"id": "m1"}]})
    assert items[1][0] == "d_linear"
    assert items[1][1] == 429


@pytest.mark.asyncio
async def test_scan_gmail_inbox_two_pass_metadata_only_and_dedup():
    calls: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://www.googleapis.com/batch/gmail/v1"
        assert request.headers["Authorization"] == "Bearer test-token"
        body = request.content
        calls.append(body)

        if len(calls) == 1:
            # Verify Pass 1 never requests bodies and stays within batch limit.
            assert (
                body.count(b"GET /gmail/v1/users/me/messages?") <= MAX_GMAIL_BATCH_SIZE
            )
            ct, content = _make_multipart_response(
                [
                    ("d_github", 200, {"messages": [{"id": "msg-1"}, {"id": "msg-2"}]}),
                    # Duplicate msg-1 returned by wide query too.
                    (
                        "wide_discovery",
                        200,
                        {"messages": [{"id": "msg-1"}, {"id": "msg-3"}]},
                    ),
                ]
            )
            return httpx.Response(200, headers={"content-type": ct}, content=content)

        # Pass 2: verify format=metadata only and deduplicated message IDs.
        assert b"format=metadata" in body
        assert b"format=full" not in body
        assert body.count(b"GET /gmail/v1/users/me/messages/msg-") == 3
        ct, content = _make_multipart_response(
            [
                (
                    "m_0",
                    200,
                    {
                        "id": "msg-1",
                        "payload": {
                            "headers": [
                                {
                                    "name": "From",
                                    "value": "GitHub <notifications@github.com>",
                                },
                                {"name": "Subject", "value": "Pull request #42 merged"},
                                {
                                    "name": "Date",
                                    "value": "Mon, 1 Jan 2026 00:00:00 +0000",
                                },
                            ]
                        },
                    },
                ),
                (
                    "m_1",
                    200,
                    {
                        "id": "msg-2",
                        "payload": {
                            "headers": [
                                {
                                    "name": "From",
                                    "value": "Vercel <no-reply@vercel.com>",
                                },
                                {"name": "Subject", "value": "Deployment failed"},
                                {
                                    "name": "List-Unsubscribe",
                                    "value": "<mailto:unsub@vercel.com>",
                                },
                            ]
                        },
                    },
                ),
            ]
        )
        return httpx.Response(200, headers={"content-type": ct}, content=content)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        headers, stats = await scan_gmail_inbox("test-token", client=client)

    assert len(calls) == 2
    assert len(headers) == 2
    assert headers[0].from_email == "GitHub <notifications@github.com>"
    assert headers[0].has_list_unsubscribe is False
    assert headers[1].has_list_unsubscribe is True
    assert stats.partial is False
    assert stats.messages_inspected == 2


@pytest.mark.asyncio
async def test_scan_gmail_inbox_handles_403_gracefully():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            403, json={"error": {"message": "Insufficient Permission"}}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        headers, stats = await scan_gmail_inbox("bad-token", client=client)

    assert headers == []
    assert stats.partial is True
    assert stats.messages_inspected == 0


@pytest.mark.asyncio
async def test_scan_gmail_inbox_chunks_pass2_at_20_and_retries_429_items():
    calls: list[bytes] = []
    msg_ids = [f"msg-{i:02d}" for i in range(25)]

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content
        calls.append(body)
        if len(calls) == 1:
            ct, content = _make_multipart_response(
                [("wide_discovery", 200, {"messages": [{"id": m} for m in msg_ids]})]
            )
            return httpx.Response(200, headers={"content-type": ct}, content=content)

        if len(calls) == 2:
            # First Pass-2 batch must be capped at 20 messages.
            assert body.count(b"GET /gmail/v1/users/me/messages/msg-") == 20
            # Return 429 for m_0 and 200 for m_1..m_19.
            parts = [("m_0", 429, {"error": {"code": 429}})]
            parts.extend(
                (
                    f"m_{i}",
                    200,
                    {
                        "id": msg_ids[i],
                        "payload": {
                            "headers": [
                                {
                                    "name": "From",
                                    "value": "GitHub <notifications@github.com>",
                                },
                                {"name": "Subject", "value": f"PR {i}"},
                            ]
                        },
                    },
                )
                for i in range(1, 20)
            )
            ct, content = _make_multipart_response(parts)
            return httpx.Response(200, headers={"content-type": ct}, content=content)

        if len(calls) == 3:
            # Second Pass-2 batch has the remaining 5 messages.
            assert body.count(b"GET /gmail/v1/users/me/messages/msg-") == 5
            ct, content = _make_multipart_response(
                [
                    (
                        f"m_{i}",
                        200,
                        {
                            "id": msg_ids[20 + i],
                            "payload": {
                                "headers": [
                                    {
                                        "name": "From",
                                        "value": "Linear <notifications@linear.app>",
                                    },
                                    {"name": "Subject", "value": f"Issue {i}"},
                                ]
                            },
                        },
                    )
                    for i in range(5)
                ]
            )
            return httpx.Response(200, headers={"content-type": ct}, content=content)

        # Call 4: retry of the single 429'd message msg-00.
        assert b"/gmail/v1/users/me/messages/msg-00?" in body
        ct, content = _make_multipart_response(
            [
                (
                    "r_0",
                    200,
                    {
                        "id": "msg-00",
                        "payload": {
                            "headers": [
                                {
                                    "name": "From",
                                    "value": "Sentry <noreply@md.getsentry.com>",
                                },
                                {"name": "Subject", "value": "Alert"},
                            ]
                        },
                    },
                )
            ]
        )
        return httpx.Response(200, headers={"content-type": ct}, content=content)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        headers, stats = await scan_gmail_inbox(
            "test-token",
            client=client,
            quota_window_s=0.0,
            retry_backoff_s=0.0,
        )

    assert len(calls) == 4
    assert len(headers) == 25
    assert stats.partial is False
    assert stats.messages_inspected == 25
