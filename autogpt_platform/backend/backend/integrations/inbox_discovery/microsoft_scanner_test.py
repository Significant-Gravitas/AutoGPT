"""Tests for the Microsoft Graph single-pass JSON-batch inbox scanner."""

import json
from datetime import date

import httpx
import pytest

from backend.integrations.inbox_discovery.microsoft_scanner import (
    MAX_GRAPH_CONCURRENT_BATCH_SIZE,
    build_microsoft_queries,
    has_microsoft_mail_read_scope,
    scan_microsoft_inbox,
)


def test_microsoft_scope_gate_normalizes_graph_prefix_and_case():
    assert has_microsoft_mail_read_scope(["Mail.Read"])
    assert has_microsoft_mail_read_scope(["https://graph.microsoft.com/Mail.Read"])
    assert has_microsoft_mail_read_scope(["https://graph.microsoft.com/Mail.ReadWrite"])
    assert has_microsoft_mail_read_scope(["mail.read"])
    assert not has_microsoft_mail_read_scope(["User.Read", "Calendars.Read"])
    assert not has_microsoft_mail_read_scope(["Mail.Send"])


def test_build_microsoft_queries_formats_kql_and_date():
    queries = build_microsoft_queries(since_date=date(2026, 3, 1))
    assert any(q.query_id == "d_github" for q in queries)
    assert queries[-1].query_id == "wide_discovery"
    for q in queries:
        assert "received>=2026-03-01" in q.search_kql


@pytest.mark.asyncio
async def test_scan_microsoft_inbox_respects_4_concurrent_limit_and_headers():
    batch_sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://graph.microsoft.com/v1.0/$batch"
        assert request.headers["Authorization"] == "Bearer ms-token"
        body = json.loads(request.content.decode("utf-8"))
        reqs = body["requests"]
        batch_sizes.append(len(reqs))
        assert 1 <= len(reqs) <= MAX_GRAPH_CONCURRENT_BATCH_SIZE

        responses = []
        for req in reqs:
            assert req["method"] == "GET"
            assert req["url"].startswith("/me/mailFolders/inbox/messages?")
            assert req["headers"] == {"ConsistencyLevel": "eventual"}
            assert "internetMessageHeaders" not in req["url"]
            assert "body" not in req["url"]

            if req["id"] == "d_github":
                responses.append(
                    {
                        "id": req["id"],
                        "status": 200,
                        "body": {
                            "value": [
                                {
                                    "id": "m-gh-1",
                                    "from": {
                                        "emailAddress": {
                                            "name": "GitHub",
                                            "address": "notifications@github.com",
                                        }
                                    },
                                    "subject": "Pull request #16759",
                                    "receivedDateTime": "2026-04-01T12:00:00Z",
                                }
                            ]
                        },
                    }
                )
            elif req["id"] == "wide_discovery":
                responses.append(
                    {
                        "id": req["id"],
                        "status": 200,
                        "body": {
                            "value": [
                                # Duplicate of m-gh-1 should be deduped.
                                {
                                    "id": "m-gh-1",
                                    "from": {
                                        "emailAddress": {
                                            "name": "GitHub",
                                            "address": "notifications@github.com",
                                        }
                                    },
                                    "subject": "Pull request #16759",
                                    "receivedDateTime": "2026-04-01T12:00:00Z",
                                },
                                {
                                    "id": "m-vercel-1",
                                    "from": {
                                        "emailAddress": {
                                            "name": "Vercel",
                                            "address": "no-reply@vercel.com",
                                        }
                                    },
                                    "subject": "Deployment failed on production",
                                    "receivedDateTime": "2026-04-02T12:00:00Z",
                                },
                            ]
                        },
                    }
                )
            else:
                responses.append(
                    {"id": req["id"], "status": 200, "body": {"value": []}}
                )

        return httpx.Response(200, json={"responses": responses})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        headers, stats = await scan_microsoft_inbox(
            "ms-token", since_date=date(2026, 3, 1), client=client
        )

    assert batch_sizes and max(batch_sizes) <= 4
    assert len(headers) == 2
    assert {h.from_email for h in headers} == {
        "notifications@github.com",
        "no-reply@vercel.com",
    }
    assert all(h.has_list_unsubscribe is None for h in headers)
    assert stats.partial is False
    assert stats.messages_inspected == 2


@pytest.mark.asyncio
async def test_scan_microsoft_inbox_stops_on_inner_429_throttle():
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        body = json.loads(request.content.decode("utf-8"))
        responses = []
        for idx, req in enumerate(body["requests"]):
            if idx == 0:
                responses.append(
                    {
                        "id": req["id"],
                        "status": 200,
                        "body": {
                            "value": [
                                {
                                    "id": "m-ok",
                                    "from": {
                                        "emailAddress": {
                                            "name": "Linear",
                                            "address": "notifications@linear.app",
                                        }
                                    },
                                    "subject": "Issue assigned to you",
                                    "receivedDateTime": "2026-04-01T00:00:00Z",
                                }
                            ]
                        },
                    }
                )
            else:
                responses.append(
                    {"id": req["id"], "status": 429, "body": {"error": {"code": "429"}}}
                )
        return httpx.Response(200, json={"responses": responses})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        headers, stats = await scan_microsoft_inbox("ms-token", client=client)

    assert call_count == 1
    assert len(headers) == 1
    assert stats.partial is True


@pytest.mark.asyncio
async def test_scan_microsoft_inbox_aborts_on_inner_403():
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        body = json.loads(request.content.decode("utf-8"))
        responses = [
            {
                "id": req["id"],
                "status": 403,
                "body": {"error": {"code": "ErrorAccessDenied"}},
            }
            for req in body["requests"]
        ]
        return httpx.Response(200, json={"responses": responses})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        headers, stats = await scan_microsoft_inbox("ms-token", client=client)

    assert call_count == 1
    assert headers == []
    assert stats.partial is True
