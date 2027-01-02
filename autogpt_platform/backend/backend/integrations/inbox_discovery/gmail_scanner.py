"""Gmail metadata-only batch scanner for inbox tool discovery.

Uses Gmail's ``multipart/mixed`` batch endpoint in two bounded passes:
1. Pass 1 (batches of <= 40 requests): per-domain ``messages.list`` queries
   (``maxResults=3`` for high-volume tools, compact OR buckets with
   ``maxResults=8`` for long-tail tools) plus one wide roadmap-discovery query
   (``maxResults=50``).
2. Pass 2 (paced sequential batches of <= 20 requests):
   ``messages.get?format=metadata`` fetching only ``From``, ``Subject``,
   ``Date``, and ``List-Unsubscribe``, paced under Gmail's 250 units/user/sec
   quota with a single retry on rate-limited responses (429, or 403 with a
   rate or quota reason).

Never requests message bodies or snippets. Requires a Gmail search-capable
scope (``gmail.readonly``, ``gmail.modify``, or ``mail.google.com``);
``gmail.metadata`` does not support the ``q`` search parameter.
"""

import asyncio
import json
import logging
import re
import uuid
from collections.abc import Sequence
from time import monotonic
from typing import Literal
from urllib.parse import urlencode

import httpx
from pydantic import BaseModel, Field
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
WIDE_DISCOVERY_PRIORITY = 2
# Roadmap demand is found only by the wide query, whose hits rank after every
# catalog hit: this much of the metadata cap stays theirs however many
# catalog hits there are.
WIDE_DISCOVERY_RESERVED_MESSAGES = 20

_WIDE_DISCOVERY_LOCAL_PARTS = (
    "noreply OR no-reply OR notifications OR alerts OR billing OR "
    "security OR support OR team OR hello"
)
_EXCLUSIONS = "-category:promotions -category:social -in:spam -in:trash"
_BOUNDARY_RE = re.compile(r'boundary=(?:"([^"]+)"|([^\s;]+))', re.IGNORECASE)
_HTTP_STATUS_RE = re.compile(r"^HTTP/\d(?:\.\d)?\s+(\d{3})\b")
_METADATA_QUERY = urlencode(
    [
        ("format", "metadata"),
        ("metadataHeaders", "From"),
        ("metadataHeaders", "Subject"),
        ("metadataHeaders", "Date"),
        ("metadataHeaders", "List-Unsubscribe"),
    ]
)
# Gmail answers a rate or quota limit with 403 as well as 429, and tells it
# apart from a refusal of access only by the error's reason.
_RATE_LIMIT_REASONS = frozenset(
    {
        "rateLimitExceeded",
        "userRateLimitExceeded",
        "dailyLimitExceeded",
        "quotaExceeded",
    }
)


@dataclass(frozen=True)
class GmailQuerySpec:
    query_id: str
    q: str
    max_results: int
    priority: int  # 0 = dedicated supported, 1 = bucket supported, 2 = wide discovery


class _BatchOutcome(BaseModel):
    """One batch request's answer, by the Content-ID of each request in it."""

    answered: dict[str, dict] = Field(default_factory=dict)
    """The payload of each request answered 200."""
    throttled: list[str] = Field(default_factory=list)
    """Requests held back by a rate or quota limit, worth one retry."""
    refused: bool = False
    """Access was refused, so the scan sends nothing more."""
    failed: bool = False
    """A request went unanswered, or failed in another way."""


class _MetadataRead(BaseModel):
    """What Pass 2 read of the messages it was given."""

    headers: list[InboxMessageHeader] = Field(default_factory=list)
    throttled: list[str] = Field(default_factory=list)
    """Ids of the messages held back by a rate or quota limit."""
    partial: bool = False
    refused: bool = False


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
            priority=WIDE_DISCOVERY_PRIORITY,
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
) -> _BatchOutcome:
    """Execute one Gmail batch request and sort its answers.

    Gmail answers each request in a batch with a part of its own, so a
    request left without one went unread, as one answered with an error did.

    Raises:
        httpx.HTTPError: when the request fails.
        TimeoutError: when it has not finished within *timeout_s*.
    """
    boundary = f"batch_{uuid.uuid4().hex}"
    body = _encode_multipart_batch(requests, boundary)
    # httpx's timeout bounds each wait for a chunk; this bounds the whole
    # exchange, so a slow answer cannot carry the scan past its deadline.
    async with asyncio.timeout(timeout_s):
        resp = await client.post(
            GMAIL_BATCH_URL,
            content=body,
            headers={
                "Authorization": f"Bearer {access_token}",
                "Content-Type": f"multipart/mixed; boundary={boundary}",
            },
            timeout=timeout_s,
        )
    requested = [cid for cid, _ in requests]
    if resp.status_code != 200:
        kind = _failure_kind(resp.status_code, _json_object(resp))
        return _BatchOutcome(
            throttled=requested if kind == "throttled" else [],
            refused=kind == "refused",
            failed=kind == "failed",
        )

    answers = {
        cid: (status, payload)
        for cid, status, payload in parse_multipart_batch_response(
            resp.headers.get("content-type", ""), resp.content
        )
        if cid is not None
    }
    outcome = _BatchOutcome()
    for cid in requested:
        status, payload = answers.get(cid, (None, {}))
        if status == 200:
            outcome.answered[cid] = payload
            continue
        kind = _failure_kind(status, payload)
        if kind == "throttled":
            outcome.throttled.append(cid)
        elif kind == "refused":
            outcome.refused = True
        else:
            outcome.failed = True
    return outcome


def _failure_kind(
    status: int | None, payload: dict
) -> Literal["throttled", "refused", "failed"]:
    """How a request that was not answered 200 failed; *status* is ``None``
    for one the batch left without an answer."""
    if status == 429 or (status == 403 and _is_rate_limited(payload)):
        return "throttled"
    if status in (401, 403):
        return "refused"
    return "failed"


def _is_rate_limited(payload: dict) -> bool:
    error = payload.get("error")
    if not isinstance(error, dict):
        return False
    if error.get("status") == "RESOURCE_EXHAUSTED":
        return True
    details = error.get("errors")
    return isinstance(details, list) and any(
        isinstance(item, dict) and str(item.get("reason")) in _RATE_LIMIT_REASONS
        for item in details
    )


def _json_object(resp: httpx.Response) -> dict:
    try:
        payload = resp.json()
    except ValueError:
        return {}
    return payload if isinstance(payload, dict) else {}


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
        self._window_start = monotonic()
        self._window_units = 0

    async def acquire(self, units: int, deadline: float) -> bool:
        now = monotonic()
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
            self._window_start = monotonic()
            self._window_units = 0

        self._window_units += units
        return True

    def reset_after_backoff(self) -> None:
        self._window_start = monotonic()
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
    """Fetch transient metadata headers from Gmail using bounded batch requests.

    The scan is partial when a search or a message it set out to read went
    unread. Messages past the ``MAX_METADATA_MESSAGES`` cap are left unread
    by design, so they do not count. A refusal of access ends the scan with
    what it read before it.
    """
    started = monotonic()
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
    refused = False
    queries_run = 0
    # message_id -> the best place a search found it at, lowest first: the
    # search's priority, then its place among that search's hits.
    discovered_ids: dict[str, tuple[int, int]] = {}
    headers: list[InboxMessageHeader] = []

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
            remaining = deadline - monotonic()
            if remaining <= 0.25:
                partial = True
                break
            queries_run += len(chunk)
            try:
                outcome = await _send_gmail_batch(
                    http_client, access_token, chunk, remaining
                )
            except (httpx.HTTPError, TimeoutError) as exc:
                logger.warning("Gmail inbox discovery Pass 1 failed: %s", exc)
                partial = True
                break

            for cid, payload in outcome.answered.items():
                prio = priority_by_id.get(cid, WIDE_DISCOVERY_PRIORITY)
                for rank, msg in enumerate(payload.get("messages") or []):
                    msg_id = msg.get("id") if isinstance(msg, dict) else None
                    if not isinstance(msg_id, str) or not msg_id:
                        continue
                    place = (prio, rank)
                    prev = discovered_ids.get(msg_id)
                    if prev is None or place < prev:
                        discovered_ids[msg_id] = place
            # Pass 1 retries nothing, so a throttled search goes unread too.
            if outcome.throttled or outcome.failed or outcome.refused:
                partial = True
            if outcome.refused:
                logger.info("Gmail inbox discovery was refused its searches")
                refused = True
                break

        if not refused:
            headers, metadata_partial = await _read_all_metadata(
                http_client,
                access_token,
                _select_for_metadata(discovered_ids),
                pacer=pacer,
                deadline=deadline,
                retry_backoff_s=retry_backoff_s,
            )
            partial = partial or metadata_partial
    finally:
        if owns_client:
            await http_client.aclose()

    duration_ms = int((monotonic() - started) * 1000)
    return headers, InboxScanStats(
        queries_run=queries_run,
        messages_inspected=len(headers),
        duration_ms=duration_ms,
        partial=partial,
    )


def _select_for_metadata(discovered_ids: dict[str, tuple[int, int]]) -> list[str]:
    """The messages Pass 2 reads: at most ``MAX_METADATA_MESSAGES``, with up to
    ``WIDE_DISCOVERY_RESERVED_MESSAGES`` of them kept for messages only the
    wide query found. Every catalog search's first hit comes first, so the cap
    never leaves one search unread while another is read to the end; then the
    rest of the dedicated searches' hits, and then of the buckets'."""
    ranked = [
        msg_id
        for msg_id, _ in sorted(
            discovered_ids.items(),
            key=lambda pair: (pair[1][1] > 0, pair[1], pair[0]),
        )
    ]
    wide = [m for m in ranked if discovered_ids[m][0] == WIDE_DISCOVERY_PRIORITY]
    catalog = [m for m in ranked if discovered_ids[m][0] != WIDE_DISCOVERY_PRIORITY]
    reserved = min(len(wide), WIDE_DISCOVERY_RESERVED_MESSAGES)
    kept = catalog[: MAX_METADATA_MESSAGES - reserved]
    return kept + wide[: MAX_METADATA_MESSAGES - len(kept)]


async def _read_all_metadata(
    client: httpx.AsyncClient,
    access_token: str,
    msg_ids: Sequence[str],
    *,
    pacer: _QuotaPacer,
    deadline: float,
    retry_backoff_s: float,
) -> tuple[list[InboxMessageHeader], bool]:
    """Pass 2: the headers of *msg_ids*, and whether any went unread.

    A message held back by a rate or quota limit is retried once, after a
    backoff, when the deadline leaves time for it.
    """
    first = await _read_metadata(
        client, access_token, msg_ids, pacer=pacer, deadline=deadline, cid_prefix="m"
    )
    if not first.throttled:
        return first.headers, first.partial
    if first.refused or deadline - monotonic() <= retry_backoff_s + 0.25:
        return first.headers, True

    await asyncio.sleep(retry_backoff_s)
    pacer.reset_after_backoff()
    retry = await _read_metadata(
        client,
        access_token,
        first.throttled,
        pacer=pacer,
        deadline=deadline,
        cid_prefix="r",
    )
    return [*first.headers, *retry.headers], (
        first.partial or retry.partial or bool(retry.throttled)
    )


async def _read_metadata(
    client: httpx.AsyncClient,
    access_token: str,
    msg_ids: Sequence[str],
    *,
    pacer: _QuotaPacer,
    deadline: float,
    cid_prefix: str,
) -> _MetadataRead:
    """Read *msg_ids*' headers in paced batches of at most
    ``MAX_GMAIL_METADATA_BATCH_SIZE``, until a refusal or the deadline."""
    read = _MetadataRead()
    for idx in range(0, len(msg_ids), MAX_GMAIL_METADATA_BATCH_SIZE):
        batch_ids = msg_ids[idx : idx + MAX_GMAIL_METADATA_BATCH_SIZE]
        if not await pacer.acquire(
            len(batch_ids) * GMAIL_REQUEST_QUOTA_UNITS, deadline
        ):
            read.partial = True
            break
        remaining = deadline - monotonic()
        if remaining <= 0.25:
            read.partial = True
            break
        id_by_cid = {f"{cid_prefix}_{i}": m for i, m in enumerate(batch_ids)}
        requests = [
            (cid, f"{GMAIL_LIST_PATH}/{msg_id}?{_METADATA_QUERY}")
            for cid, msg_id in id_by_cid.items()
        ]
        try:
            outcome = await _send_gmail_batch(client, access_token, requests, remaining)
        except (httpx.HTTPError, TimeoutError) as exc:
            logger.warning("Gmail inbox discovery Pass 2 failed: %s", exc)
            read.partial = True
            break

        # What a batch answered is kept even when another of its parts failed.
        read.headers.extend(
            header
            for payload in outcome.answered.values()
            if (header := _message_to_header(payload)) is not None
        )
        read.throttled.extend(id_by_cid[cid] for cid in outcome.throttled)
        if outcome.failed or outcome.refused:
            read.partial = True
        if outcome.refused:
            logger.info("Gmail inbox discovery was refused message metadata")
            read.refused = True
            break
    return read
