"""Tests for the Gmail metadata-only batch scanner."""

import asyncio
import json
import re

import httpx
import pytest

from backend.integrations.inbox_discovery import gmail_scanner
from backend.integrations.inbox_discovery.gmail_scanner import (
    MAX_GMAIL_BATCH_SIZE,
    MAX_METADATA_MESSAGES,
    build_gmail_queries,
    has_gmail_search_scope,
    parse_multipart_batch_response,
    scan_gmail_inbox,
)

_REQUEST_RE = re.compile(rb"Content-ID: <([^>]+)>\r\n\r\nGET (\S+) HTTP/1\.1")
_RATE_LIMITED_403 = (
    403,
    {
        "error": {
            "code": 403,
            "message": "User Rate Limit Exceeded",
            "errors": [
                {
                    "domain": "usageLimits",
                    "reason": "userRateLimitExceeded",
                    "message": "User Rate Limit Exceeded",
                }
            ],
        }
    },
)
_REFUSED_403 = (
    403,
    {
        "error": {
            "code": 403,
            "message": "Request had insufficient authentication scopes.",
            "errors": [{"domain": "global", "reason": "insufficientPermissions"}],
        }
    },
)


@pytest.fixture
def still_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the scanner's own clock, so a paused CI runner never spends the
    scan's deadline before the mocked requests run."""
    monkeypatch.setattr(gmail_scanner, "monotonic", lambda: 1_000.0)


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


def _batch_response(parts: list[tuple[str, int, dict]]) -> httpx.Response:
    content_type, content = _make_multipart_response(parts)
    return httpx.Response(200, headers={"content-type": content_type}, content=content)


def _requests_in(body: bytes) -> list[tuple[str, str]]:
    """The ``(content_id, path)`` of each request a batch carries."""
    return [(cid.decode(), path.decode()) for cid, path in _REQUEST_RE.findall(body)]


def _message_id(path: str) -> str:
    return path.split("/messages/", 1)[1].split("?", 1)[0]


def _is_search(body: bytes) -> bool:
    return b"format=metadata" not in body


def _search_answer(
    body: bytes,
    hits: dict[str, list[str]],
    *,
    errors: dict[str, tuple[int, dict]] | None = None,
    unanswered: tuple[str, ...] = (),
) -> httpx.Response:
    """Pass 1's answer: each search finds its *hits*, or nothing at all."""
    parts: list[tuple[str, int, dict]] = []
    for cid, _ in _requests_in(body):
        if cid in unanswered:
            continue
        if errors and cid in errors:
            parts.append((cid, *errors[cid]))
        elif cid in hits:
            parts.append((cid, 200, {"messages": [{"id": m} for m in hits[cid]]}))
        else:
            parts.append((cid, 200, {"resultSizeEstimate": 0}))
    return _batch_response(parts)


def _metadata(msg_id: str, sender: str = "GitHub <notifications@github.com>") -> dict:
    return {
        "id": msg_id,
        "payload": {
            "headers": [
                {"name": "From", "value": sender},
                {"name": "Subject", "value": f"Pull request {msg_id} merged"},
            ]
        },
    }


def _metadata_answer(body: bytes) -> httpx.Response:
    """Pass 2's answer: every message requested, read."""
    return _batch_response(
        [(cid, 200, _metadata(_message_id(path))) for cid, path in _requests_in(body)]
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
    assert "d_zendesk" in ids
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
@pytest.mark.usefixtures("still_clock")
async def test_scan_gmail_inbox_two_pass_metadata_only_and_dedup():
    reads: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://www.googleapis.com/batch/gmail/v1"
        assert request.headers["Authorization"] == "Bearer test-token"
        body = request.content

        if _is_search(body):
            # Verify Pass 1 never requests bodies and stays within batch limit.
            assert (
                body.count(b"GET /gmail/v1/users/me/messages?") <= MAX_GMAIL_BATCH_SIZE
            )
            return _search_answer(
                body,
                {
                    "d_github": ["msg-1", "msg-2"],
                    # Duplicate msg-1 returned by wide query too.
                    "wide_discovery": ["msg-1", "msg-3"],
                },
            )

        # Pass 2: verify format=metadata only and deduplicated message IDs.
        reads.append(body)
        assert b"format=metadata" in body
        assert b"format=full" not in body
        assert body.count(b"GET /gmail/v1/users/me/messages/msg-") == 3
        return _batch_response(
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
                # Read, but with no sender there is nothing to classify.
                (
                    "m_2",
                    200,
                    {
                        "id": "msg-3",
                        "payload": {
                            "headers": [{"name": "Subject", "value": "No sender"}]
                        },
                    },
                ),
            ]
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        headers, stats = await scan_gmail_inbox(
            "test-token", client=client, quota_window_s=0.0
        )

    assert len(reads) == 1
    assert len(headers) == 2
    assert headers[0].from_email == "GitHub <notifications@github.com>"
    assert headers[0].has_list_unsubscribe is False
    assert headers[1].has_list_unsubscribe is True
    assert stats.partial is False
    assert stats.messages_inspected == 2


@pytest.mark.asyncio
@pytest.mark.usefixtures("still_clock")
async def test_scan_gmail_inbox_handles_403_gracefully():
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            403, json={"error": {"message": "Insufficient Permission"}}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        headers, stats = await scan_gmail_inbox("bad-token", client=client)

    assert calls == 1
    assert headers == []
    assert stats.partial is True
    assert stats.messages_inspected == 0


@pytest.mark.asyncio
@pytest.mark.usefixtures("still_clock")
async def test_scan_gmail_inbox_chunks_pass2_at_20_and_retries_429_items():
    reads: list[bytes] = []
    msg_ids = [f"msg-{i:02d}" for i in range(25)]

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content
        if _is_search(body):
            return _search_answer(body, {"wide_discovery": msg_ids})

        reads.append(body)
        if len(reads) == 1:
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
            return _batch_response(parts)

        if len(reads) == 2:
            # Second Pass-2 batch has the remaining 5 messages.
            assert body.count(b"GET /gmail/v1/users/me/messages/msg-") == 5
            return _batch_response(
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

        # Then the retry of the single 429'd message msg-00.
        assert b"/gmail/v1/users/me/messages/msg-00?" in body
        return _batch_response(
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

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        headers, stats = await scan_gmail_inbox(
            "test-token",
            client=client,
            quota_window_s=0.0,
            retry_backoff_s=0.0,
        )

    assert len(reads) == 3
    assert len(headers) == 25
    assert stats.partial is False
    assert stats.messages_inspected == 25


@pytest.mark.asyncio
@pytest.mark.usefixtures("still_clock")
async def test_a_message_missing_from_a_metadata_answer_leaves_the_scan_partial():
    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content
        if _is_search(body):
            return _search_answer(body, {"d_github": ["msg-1", "msg-2"]})
        # Gmail answers every request in a batch; msg-2's part never came.
        return _batch_response([("m_0", 200, _metadata("msg-1"))])

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        headers, stats = await scan_gmail_inbox(
            "test-token", client=client, quota_window_s=0.0
        )

    assert len(headers) == 1
    assert stats.partial is True


@pytest.mark.asyncio
@pytest.mark.usefixtures("still_clock")
@pytest.mark.parametrize(
    "search_answer",
    [
        {"errors": {"d_linear": (400, {"error": {"code": 400}})}},
        {"unanswered": ("d_linear",)},
    ],
    ids=["answered 400", "not answered"],
)
async def test_a_search_gmail_did_not_answer_leaves_the_scan_partial(
    search_answer: dict,
):
    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content
        if _is_search(body):
            return _search_answer(body, {"d_github": ["msg-1"]}, **search_answer)
        return _metadata_answer(body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        headers, stats = await scan_gmail_inbox(
            "test-token", client=client, quota_window_s=0.0
        )

    assert len(headers) == 1
    assert stats.partial is True


@pytest.mark.asyncio
@pytest.mark.usefixtures("still_clock")
async def test_a_refused_message_keeps_the_headers_read_beside_it():
    msg_ids = [f"msg-{i:02d}" for i in range(25)]
    metadata_batches = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal metadata_batches
        body = request.content
        if _is_search(body):
            return _search_answer(body, {"d_slack": msg_ids})
        metadata_batches += 1
        parts = [
            (cid, 200, _metadata(_message_id(path), "Slack <notifications@slack.com>"))
            for cid, path in _requests_in(body)
        ]
        parts[1] = (parts[1][0], *_REFUSED_403)
        return _batch_response(parts)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        headers, stats = await scan_gmail_inbox(
            "test-token", client=client, quota_window_s=0.0
        )

    # The batch's other nineteen are kept, and no batch follows a refusal.
    assert len(headers) == 19
    assert metadata_batches == 1
    assert stats.partial is True


@pytest.mark.asyncio
@pytest.mark.usefixtures("still_clock")
@pytest.mark.parametrize("whole_batch", [False, True], ids=["one message", "batch"])
async def test_a_rate_limited_403_is_retried_rather_than_taken_for_a_refusal(
    whole_batch: bool,
):
    msg_ids = [f"msg-{i:02d}" for i in range(25)]
    first_reads: set[str] = set()

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content
        if _is_search(body):
            return _search_answer(body, {"d_github": msg_ids})
        requests = _requests_in(body)
        if whole_batch and "msg-00" in {_message_id(p) for _, p in requests}:
            if "msg-00" not in first_reads:
                first_reads.add("msg-00")
                status, payload = _RATE_LIMITED_403
                return httpx.Response(status, json=payload)
        parts = []
        for cid, path in requests:
            msg_id = _message_id(path)
            if not whole_batch and msg_id == "msg-00" and msg_id not in first_reads:
                first_reads.add(msg_id)
                parts.append((cid, *_RATE_LIMITED_403))
            else:
                parts.append((cid, 200, _metadata(msg_id)))
        return _batch_response(parts)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        headers, stats = await scan_gmail_inbox(
            "test-token", client=client, quota_window_s=0.0, retry_backoff_s=0.0
        )

    assert len(headers) == 25
    assert stats.partial is False


@pytest.mark.asyncio
@pytest.mark.usefixtures("still_clock")
async def test_a_rate_limited_search_keeps_the_messages_the_others_found():
    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content
        if _is_search(body):
            return _search_answer(
                body, {"d_github": ["msg-1"]}, errors={"d_linear": _RATE_LIMITED_403}
            )
        return _metadata_answer(body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        headers, stats = await scan_gmail_inbox(
            "test-token", client=client, quota_window_s=0.0
        )

    assert len(headers) == 1
    assert stats.partial is True


@pytest.mark.asyncio
@pytest.mark.usefixtures("still_clock")
async def test_a_failed_batch_after_a_rate_limited_one_leaves_the_scan_partial():
    msg_ids = [f"msg-{i:02d}" for i in range(25)]

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content
        if _is_search(body):
            return _search_answer(body, {"d_github": msg_ids})
        requests = _requests_in(body)
        if len(requests) == 5:
            # The second batch is lost outright.
            return httpx.Response(503)
        return _batch_response(
            [
                (
                    (cid, 429, {"error": {"code": 429}})
                    if cid == "m_0"
                    else (cid, 200, _metadata(_message_id(path)))
                )
                for cid, path in requests
            ]
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        headers, stats = await scan_gmail_inbox(
            "test-token", client=client, quota_window_s=0.0, retry_backoff_s=0.0
        )

    # The first batch's nineteen and its retried message; the second's five lost.
    assert len(headers) == 20
    assert stats.partial is True


@pytest.mark.asyncio
@pytest.mark.usefixtures("still_clock")
async def test_the_metadata_cap_reads_every_search_s_first_hit_before_any_second():
    searches = [q for q in build_gmail_queries() if q.query_id != "wide_discovery"]
    # Together more than the cap, and with ids that sort against the order the
    # searches return them in.
    hits = {
        search.query_id: [
            f"{99 - place}-{search.query_id}" for place in range(search.max_results)
        ]
        for search in searches
    }
    assert sum(len(found) for found in hits.values()) > MAX_METADATA_MESSAGES
    read: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content
        if _is_search(body):
            return _search_answer(body, hits)
        read.extend(_message_id(path) for _, path in _requests_in(body))
        return _metadata_answer(body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        await scan_gmail_inbox("test-token", client=client, quota_window_s=0.0)

    assert len(read) == MAX_METADATA_MESSAGES
    first, rest = read[: len(searches)], read[len(searches) :]
    assert set(first) == {found[0] for found in hits.values()}
    # Then the tools with a search of their own, before the shared ones.
    dedicated = {
        msg_id
        for search in searches
        if search.priority == 0
        for msg_id in hits[search.query_id][1:]
    }
    assert set(rest[: len(dedicated)]) == dedicated


@pytest.mark.asyncio
@pytest.mark.usefixtures("still_clock")
async def test_wide_discovery_keeps_a_share_of_the_metadata_cap():
    catalog_ids = [f"cat-{i:03d}" for i in range(MAX_METADATA_MESSAGES + 10)]
    wide_ids = [f"wide-{i:03d}" for i in range(30)]
    read: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content
        if _is_search(body):
            return _search_answer(
                body, {"d_github": catalog_ids, "wide_discovery": wide_ids}
            )
        read.extend(_message_id(path) for _, path in _requests_in(body))
        return _metadata_answer(body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        _, stats = await scan_gmail_inbox(
            "test-token", client=client, quota_window_s=0.0
        )

    wide_read = [msg_id for msg_id in read if msg_id.startswith("wide-")]
    assert wide_read
    assert len(read) == MAX_METADATA_MESSAGES
    assert len(wide_read) == gmail_scanner.WIDE_DISCOVERY_RESERVED_MESSAGES
    # What the cap leaves unread is by design, not a scan cut short.
    assert stats.partial is False


@pytest.mark.asyncio
@pytest.mark.usefixtures("still_clock")
async def test_a_stalled_batch_ends_the_scan_at_its_deadline():
    entered = asyncio.Event()

    async def handler(request: httpx.Request) -> httpx.Response:
        entered.set()
        await asyncio.Event().wait()
        return httpx.Response(200)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        async with asyncio.timeout(10):
            headers, stats = await scan_gmail_inbox(
                "test-token", client=client, timeout_s=0.5
            )

    assert entered.is_set()
    assert headers == []
    assert stats.partial is True
