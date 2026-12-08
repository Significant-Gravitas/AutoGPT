"""Gmail metadata-only batch scanner for inbox tool discovery.

Uses Gmail's ``multipart/mixed`` batch endpoint in two bounded passes:
1. Pass 1 (1 batch HTTP request): per-domain ``messages.list`` queries
   (``maxResults=3`` for high-volume tools, compact OR buckets with
   ``maxResults=8`` for long-tail tools) plus one wide roadmap-discovery query
   (``maxResults=50``).
2. Pass 2 (paced sequential batches of <= 20 requests):
   ``messages.get?format=metadata`` fetching only ``From``, ``Subject``,
   ``Date``, and ``List-Unsubscribe``, paced under Gmail's 250 units/user/sec
   quota with a single retry on 429 responses.

Never requests message bodies or snippets. Requires a Gmail search-capable
scope (``gmail.readonly``, ``gmail.modify``, or ``mail.google.com``);
``gmail.metadata`` does not support the ``q`` search parameter.
"""

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import Sequence
from urllib.parse import urlencode

import httpx
from pydantic.dataclasses import dataclass

from backend.integrations.inbox_discovery.catalog import SUPPORTED_TOOL_CATALOG
from backend.integrations.inbox_discovery.models import (
    InboxMessageHeader,
    InboxScanStats,
)

logger = logging.getLogger(__name__)

GMAIL_BATCH_URL = "https://www.googleapis.com/batch/gmail/v1"
GMAIL_LIST_PATH = "/gmail/v1/users/me/messages"

GMAIL_SEARCH_SCOPES: frozenset[str] = frozenset(
    {
        "https://www.googleapis.com/auth/gmail.readonly",
        "https://www.googleapis.com/auth/gmail.modify",
        "https://mail.google.com/",
        "https://mail.google.com",
    }
)

DEFAULT_LOOKBACK_DAYS = 60
DEFAULT_SCAN_TIMEOUT_S = 15.0
DEDICATED_MAX_RESULTS = 3
BUCKET_MAX_RESULTS = 8
BUCKET_DOMAIN_SIZE = 6
WIDE_DISCOVERY_MAX_RESULTS = 50
# Gmail caps per-user quota at 250 units/sec; both messages.list and
# messages.get cost 5 units. Keeping Pass 2 at <= 20 requests (100 units)
# and pacing rolling windows at <= 200 units/1.05s leaves headroom and avoids
# burst 429s when Pass 2 follows Pass 1 immediately.
MAX_GMAIL_BATCH_SIZE = 40
MAX_GMAIL_METADATA_BATCH_SIZE = 20
GMAIL_REQUEST_QUOTA_UNITS = 5
GMAIL_QUOTA_BUDGET_UNITS = 200
GMAIL_QUOTA_WINDOW_S = 1.05
GMAIL_RETRY_BACKOFF_S = 1.1
MAX_METADATA_MESSAGES = 120

_WIDE_DISCOVERY_LOCAL_PARTS = (
    "noreply OR no-reply OR notifications OR alerts OR billing OR "
    "security OR support OR team OR hello"
)
_EXCLUSIONS = "-category:promotions -category:social -in:spam -in:trash"
_BOUNDARY_RE = re.compile(r'boundary=(?:"([^"]+)"|([^\s;]+))', re.IGNORECASE)
_HTTP_STATUS_RE = re.compile(r"^HTTP/\d(?:\.\d)?\s+(\d{3})\b")


@dataclass(frozen=True)
class GmailQuerySpec:
    query_id: str
    q: str
    max_results: int
    priority: int  # 0 = dedicated supported, 1 = bucket supported, 2 = wide discovery


def has_gmail_search_scope(scopes: Sequence[str]) -> bool:
    """Return True if *scopes* allow Gmail ``messages.list`` with ``q``."""
    return any(scope.strip() in GMAIL_SEARCH_SCOPES for scope in scopes)


def build_gmail_queries(
    *, lookback_days: int = DEFAULT_LOOKBACK_DAYS
) -> list[GmailQuerySpec]:
    """Build deterministic Pass-1 Gmail search queries covering supported + wide."""
    newer = f"newer_than:{lookback_days}d"
    queries: list[GmailQuerySpec] = []
    bucket_domains: list[str] = []

    for entry in SUPPORTED_TOOL_CATALOG:
        if entry.dedicated_query:
            domain_expr = (
                f"from:{entry.domains[0]}"
                if len(entry.domains) == 1
                else f"from:({' OR '.join(entry.domains)})"
            )
            queries.append(
                GmailQuerySpec(
                    query_id=f"d_{entry.slug}",
                    q=f"{domain_expr} {_EXCLUSIONS} {newer}",
                    max_results=DEDICATED_MAX_RESULTS,
                    priority=0,
                )
            )
        else:
            bucket_domains.extend(entry.domains)

    for idx in range(0, len(bucket_domains), BUCKET_DOMAIN_SIZE):
        chunk = bucket_domains[idx : idx + BUCKET_DOMAIN_SIZE]
        queries.append(
            GmailQuerySpec(
                query_id=f"b_{idx // BUCKET_DOMAIN_SIZE}",
                q=f"from:({' OR '.join(chunk)}) {_EXCLUSIONS} {newer}",
                max_results=BUCKET_MAX_RESULTS,
                priority=1,
            )
        )

    queries.append(
        GmailQuerySpec(
            query_id="wide_discovery",
            q=f"from:({_WIDE_DISCOVERY_LOCAL_PARTS}) {_EXCLUSIONS} {newer}",
            max_results=WIDE_DISCOVERY_MAX_RESULTS,
            priority=2,
        )
    )
    return queries


def _encode_multipart_batch(
    requests: Sequence[tuple[str, str]],
    boundary: str,
) -> bytes:
    """Encode ``(content_id, request_path)`` pairs into a Gmail batch body."""
    parts: list[str] = []
    for content_id, path in requests:
        parts.append(
            f"--{boundary}\r\n"
            "Content-Type: application/http\r\n"
            f"Content-ID: <{content_id}>\r\n"
            "\r\n"
            f"GET {path} HTTP/1.1\r\n"
            "\r\n"
        )
    parts.append(f"--{boundary}--\r\n")
    return "".join(parts).encode("utf-8")


def parse_multipart_batch_response(
    content_type: str, body: bytes
) -> list[tuple[str | None, int, dict]]:
    """Parse a Gmail ``multipart/mixed`` batch response into ``(id, status, json)``."""
    match = _BOUNDARY_RE.search(content_type)
    if not match:
        return []
    boundary = (match.group(1) or match.group(2) or "").encode("ascii", "ignore")
    if not boundary:
        return []

    delimiter = b"--" + boundary
    raw_parts = body.split(delimiter)
    parsed: list[tuple[str | None, int, dict]] = []

    for part in raw_parts[1:]:
        part = part.lstrip(b"\r\n")
        if not part or part.startswith(b"--"):
            continue
        # Outer MIME headers vs inner HTTP response.
        outer_headers, sep, inner_http = _split_headers_body(part)
        if not sep:
            continue
        content_id = _extract_content_id(outer_headers)
        inner_headers, inner_sep, inner_body = _split_headers_body(inner_http)
        if not inner_sep:
            continue

        status_line = inner_headers.splitlines()[0].decode("latin-1", "ignore").strip()
        status_match = _HTTP_STATUS_RE.match(status_line)
        if not status_match:
            continue
        status_code = int(status_match.group(1))

        payload: dict = {}
        body_text = inner_body.strip()
        if body_text:
            try:
                decoded = json.loads(body_text.decode("utf-8", "ignore"))
                if isinstance(decoded, dict):
                    payload = decoded
            except ValueError:
                payload = {}

        parsed.append((content_id, status_code, payload))

    return parsed


def _split_headers_body(blob: bytes) -> tuple[bytes, bool, bytes]:
    for sep in (b"\r\n\r\n", b"\n\n"):
        idx = blob.find(sep)
        if idx != -1:
            return blob[:idx], True, blob[idx + len(sep) :]
    return blob, False, b""


def _extract_content_id(outer_headers: bytes) -> str | None:
    for raw_line in outer_headers.splitlines():
        line = raw_line.decode("latin-1", "ignore")
        if line.lower().startswith("content-id:"):
            cid = line.split(":", 1)[1].strip().strip("<>")
            return cid.removeprefix("response-")
    return None


def _message_to_header(payload: dict) -> InboxMessageHeader | None:
    headers_list = (payload.get("payload") or {}).get("headers") or []
    if not isinstance(headers_list, list):
        return None
    by_name: dict[str, str] = {}
    for item in headers_list:
        if isinstance(item, dict) and item.get("name"):
            key = str(item["name"]).lower()
            if key not in by_name:
                by_name[key] = str(item.get("value") or "")

    raw_from = by_name.get("from", "")
    if not raw_from:
        return None
    return InboxMessageHeader(
        from_name="",
        from_email=raw_from,
        subject=by_name.get("subject", ""),
        received_at=by_name.get("date", ""),
        has_list_unsubscribe="list-unsubscribe" in by_name,
    )


async def _send_gmail_batch(
    client: httpx.AsyncClient,
    access_token: str,
    requests: Sequence[tuple[str, str]],
    timeout_s: float,
) -> tuple[list[tuple[str | None, int, dict]], bool, bool, bool]:
    """Execute one Gmail batch request.

    Returns ``(parsed_items, auth_failed, throttled_batch, throttled_or_partial)``.
    """
    boundary = f"batch_{uuid.uuid4().hex}"
    body = _encode_multipart_batch(requests, boundary)
    resp = await client.post(
        GMAIL_BATCH_URL,
        content=body,
        headers={
            "Authorization": f"Bearer {access_token}",
            "Content-Type": f"multipart/mixed; boundary={boundary}",
        },
        timeout=timeout_s,
    )
    if resp.status_code in (401, 403):
        return [], True, False, True
    if resp.status_code == 429:
        return [], False, True, True
    if resp.status_code >= 500 or resp.status_code != 200:
        return [], False, False, True

    items = parse_multipart_batch_response(
        resp.headers.get("content-type", ""), resp.content
    )
    auth_failed = any(status in (401, 403) for _, status, _ in items)
    partial = any(status == 429 or status >= 500 for _, status, _ in items)
    return items, auth_failed, False, partial


class _QuotaPacer:
    """Rolling 1-second quota pacer to stay under Gmail's 250 units/user/sec cap."""

    def __init__(
        self,
        *,
        budget_units: int = GMAIL_QUOTA_BUDGET_UNITS,
        window_s: float = GMAIL_QUOTA_WINDOW_S,
    ) -> None:
        self._budget = budget_units
        self._window_s = window_s
        self._window_start = time.monotonic()
        self._window_units = 0

    async def acquire(self, units: int, deadline: float) -> bool:
        now = time.monotonic()
        elapsed = now - self._window_start
        if elapsed >= self._window_s:
            self._window_start = now
            self._window_units = 0

        if self._window_units > 0 and self._window_units + units > self._budget:
            wait_s = self._window_s - (now - self._window_start)
            if wait_s > 0:
                if deadline - now <= wait_s + 0.25:
                    return False
                await asyncio.sleep(wait_s)
            self._window_start = time.monotonic()
            self._window_units = 0

        self._window_units += units
        return True

    def reset_after_backoff(self) -> None:
        self._window_start = time.monotonic()
        self._window_units = 0


async def scan_gmail_inbox(
    access_token: str,
    *,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    timeout_s: float = DEFAULT_SCAN_TIMEOUT_S,
    client: httpx.AsyncClient | None = None,
    quota_window_s: float = GMAIL_QUOTA_WINDOW_S,
    retry_backoff_s: float = GMAIL_RETRY_BACKOFF_S,
) -> tuple[list[InboxMessageHeader], InboxScanStats]:
    """Fetch transient metadata headers from Gmail using bounded batch requests."""
    started = time.monotonic()
    deadline = started + timeout_s
    pacer = _QuotaPacer(window_s=quota_window_s)
    queries = build_gmail_queries(lookback_days=lookback_days)
    priority_by_id = {q.query_id: q.priority for q in queries}

    list_requests = [
        (
            spec.query_id,
            f"{GMAIL_LIST_PATH}?"
            + urlencode({"q": spec.q, "maxResults": spec.max_results}),
        )
        for spec in queries
    ]

    partial = False
    queries_run = 0
    # message_id -> best priority (lower is higher priority)
    discovered_ids: dict[str, int] = {}

    owns_client = client is None
    http_client = client or httpx.AsyncClient()
    try:
        # Pass 1: chunked messages.list batches.
        for idx in range(0, len(list_requests), MAX_GMAIL_BATCH_SIZE):
            chunk = list_requests[idx : idx + MAX_GMAIL_BATCH_SIZE]
            if not await pacer.acquire(
                len(chunk) * GMAIL_REQUEST_QUOTA_UNITS, deadline
            ):
                partial = True
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0.25:
                partial = True
                break
            queries_run += len(chunk)
            try:
                items, auth_failed, _, batch_partial = await _send_gmail_batch(
                    http_client, access_token, chunk, remaining
                )
            except (httpx.HTTPError, TimeoutError) as exc:
                logger.warning("Gmail inbox discovery Pass 1 failed: %s", exc)
                partial = True
                break

            if batch_partial:
                partial = True
            if auth_failed:
                logger.info("Gmail inbox discovery rejected with 401/403")
                partial = True
                break

            for cid, status_code, payload in items:
                if status_code != 200:
                    continue
                prio = priority_by_id.get(cid or "", 2)
                for msg in payload.get("messages") or []:
                    msg_id = msg.get("id") if isinstance(msg, dict) else None
                    if not isinstance(msg_id, str) or not msg_id:
                        continue
                    prev = discovered_ids.get(msg_id)
                    if prev is None or prio < prev:
                        discovered_ids[msg_id] = prio

        # Cap Pass 2 to MAX_METADATA_MESSAGES, preferring dedicated & bucket hits.
        ordered_ids = [
            msg_id
            for msg_id, _ in sorted(
                discovered_ids.items(), key=lambda pair: (pair[1], pair[0])
            )[:MAX_METADATA_MESSAGES]
        ]

        headers: list[InboxMessageHeader] = []
        retry_ids: list[str] = []
        meta_query = urlencode(
            [
                ("format", "metadata"),
                ("metadataHeaders", "From"),
                ("metadataHeaders", "Subject"),
                ("metadataHeaders", "Date"),
                ("metadataHeaders", "List-Unsubscribe"),
            ]
        )

        # Pass 2: paced chunked messages.get?format=metadata batches.
        for idx in range(0, len(ordered_ids), MAX_GMAIL_METADATA_BATCH_SIZE):
            batch_ids = ordered_ids[idx : idx + MAX_GMAIL_METADATA_BATCH_SIZE]
            if not await pacer.acquire(
                len(batch_ids) * GMAIL_REQUEST_QUOTA_UNITS, deadline
            ):
                partial = True
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0.25:
                partial = True
                break
            id_by_cid = {f"m_{i}": msg_id for i, msg_id in enumerate(batch_ids)}
            meta_requests = [
                (cid, f"{GMAIL_LIST_PATH}/{msg_id}?{meta_query}")
                for cid, msg_id in id_by_cid.items()
            ]
            try:
                items, auth_failed, throttled_batch, batch_partial = (
                    await _send_gmail_batch(
                        http_client, access_token, meta_requests, remaining
                    )
                )
            except (httpx.HTTPError, TimeoutError) as exc:
                logger.warning("Gmail inbox discovery Pass 2 failed: %s", exc)
                partial = True
                break

            if auth_failed:
                partial = True
                break
            if throttled_batch:
                retry_ids.extend(batch_ids)
                continue

            had_non_retryable_failure = False
            for cid, status_code, payload in items:
                if status_code == 200:
                    header = _message_to_header(payload)
                    if header is not None:
                        headers.append(header)
                elif status_code == 429 and cid and cid in id_by_cid:
                    retry_ids.append(id_by_cid[cid])
                elif status_code >= 500 or status_code == 429:
                    had_non_retryable_failure = True

            if had_non_retryable_failure or (batch_partial and not retry_ids):
                partial = True

        # Retry any 429-throttled Pass-2 messages once after backoff if budget permits.
        if retry_ids:
            remaining = deadline - time.monotonic()
            if remaining <= retry_backoff_s + 0.25:
                partial = True
            else:
                await asyncio.sleep(retry_backoff_s)
                pacer.reset_after_backoff()
                for idx in range(0, len(retry_ids), MAX_GMAIL_METADATA_BATCH_SIZE):
                    batch_ids = retry_ids[idx : idx + MAX_GMAIL_METADATA_BATCH_SIZE]
                    if not await pacer.acquire(
                        len(batch_ids) * GMAIL_REQUEST_QUOTA_UNITS, deadline
                    ):
                        partial = True
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.25:
                        partial = True
                        break
                    meta_requests = [
                        (f"r_{i}", f"{GMAIL_LIST_PATH}/{msg_id}?{meta_query}")
                        for i, msg_id in enumerate(batch_ids)
                    ]
                    try:
                        items, auth_failed, throttled_batch, batch_partial = (
                            await _send_gmail_batch(
                                http_client, access_token, meta_requests, remaining
                            )
                        )
                    except (httpx.HTTPError, TimeoutError) as exc:
                        logger.warning(
                            "Gmail inbox discovery Pass 2 retry failed: %s", exc
                        )
                        partial = True
                        break

                    if auth_failed or throttled_batch or batch_partial:
                        partial = True
                    if auth_failed:
                        break
                    for _, status_code, payload in items:
                        if status_code != 200:
                            continue
                        header = _message_to_header(payload)
                        if header is not None:
                            headers.append(header)
    finally:
        if owns_client:
            await http_client.aclose()

    duration_ms = int((time.monotonic() - started) * 1000)
    return headers, InboxScanStats(
        queries_run=queries_run,
        messages_inspected=len(headers),
        duration_ms=duration_ms,
        partial=partial,
    )
