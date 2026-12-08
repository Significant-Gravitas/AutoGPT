"""Microsoft Graph single-pass JSON-batch scanner for Outlook / M365 inboxes.

Queries ``/me/mailFolders/inbox/messages`` (inherently excluding Junk Email and
Deleted Items) with KQL ``$search`` and ``$select=from,sender,subject,receivedDateTime``.
Because Graph returns message headers directly in the search response, no
second metadata pass is required.

Exchange Online enforces a hard limit of 4 concurrent requests per mailbox, and
Graph executes independent ``$batch`` items in parallel. Each ``$batch`` call is
therefore capped at 4 sub-requests and executed sequentially so a scan stays
under throttling limits while completing in ~1-1.5 seconds.

Works with both Microsoft 365 work/school mailboxes and personal Outlook.com
accounts granted ``Mail.Read`` or ``Mail.ReadWrite``.
"""

import asyncio
import logging
from collections.abc import Sequence
from datetime import date, datetime, timedelta, timezone
from time import monotonic
from urllib.parse import urlencode

import httpx
from pydantic.dataclasses import dataclass

from backend.integrations.inbox_discovery.catalog import SUPPORTED_TOOL_CATALOG
from backend.integrations.inbox_discovery.models import (
    InboxMessageHeader,
    InboxScanStats,
)
from backend.integrations.oauth.microsoft_services import GRAPH_PREFIX

logger = logging.getLogger(__name__)

GRAPH_BATCH_URL = "https://graph.microsoft.com/v1.0/$batch"
GRAPH_INBOX_MESSAGES_PATH = "/me/mailFolders/inbox/messages"

MICROSOFT_MAIL_READ_SCOPES: frozenset[str] = frozenset(
    {
        "mail.read",
        "mail.readwrite",
    }
)

DEFAULT_LOOKBACK_DAYS = 60
DEFAULT_SCAN_TIMEOUT_S = 10.0
DEDICATED_TOP = 3
BUCKET_TOP = 12
BUCKET_DOMAIN_SIZE = 8
WIDE_DISCOVERY_TOP = 50
# Exchange Online caps concurrent mailbox requests at 4; Graph executes
# unchained $batch items concurrently, so keep each batch <= 4 requests.
MAX_GRAPH_CONCURRENT_BATCH_SIZE = 4

_WIDE_DISCOVERY_KQL_FROM = (
    "from:noreply OR from:no-reply OR from:notifications OR from:alerts OR "
    "from:billing OR from:security OR from:support OR from:team OR from:hello"
)


@dataclass(frozen=True)
class MicrosoftQuerySpec:
    query_id: str
    search_kql: str
    top: int


def has_microsoft_mail_read_scope(scopes: Sequence[str]) -> bool:
    """Return True if *scopes* include Microsoft Graph Mail.Read or Mail.ReadWrite."""
    for raw in scopes:
        normalized = raw.strip().removeprefix(GRAPH_PREFIX).lower()
        if normalized in MICROSOFT_MAIL_READ_SCOPES:
            return True
    return False


def build_microsoft_queries(
    *,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    since_date: date | None = None,
) -> list[MicrosoftQuerySpec]:
    """Build deterministic Graph KQL search queries covering supported + wide."""
    cutoff = since_date or (
        datetime.now(timezone.utc).date() - timedelta(days=lookback_days)
    )
    received_clause = f"received>={cutoff.isoformat()}"

    queries: list[MicrosoftQuerySpec] = []
    bucket_domains: list[str] = []

    for entry in SUPPORTED_TOOL_CATALOG:
        if entry.dedicated_query:
            if len(entry.domains) == 1:
                from_clause = f"from:{entry.domains[0]}"
            else:
                joined = " OR ".join(f"from:{d}" for d in entry.domains)
                from_clause = f"({joined})"
            queries.append(
                MicrosoftQuerySpec(
                    query_id=f"d_{entry.slug}",
                    search_kql=f"{from_clause} {received_clause}",
                    top=DEDICATED_TOP,
                )
            )
        else:
            bucket_domains.extend(entry.domains)

    for idx in range(0, len(bucket_domains), BUCKET_DOMAIN_SIZE):
        chunk = bucket_domains[idx : idx + BUCKET_DOMAIN_SIZE]
        joined = " OR ".join(f"from:{d}" for d in chunk)
        queries.append(
            MicrosoftQuerySpec(
                query_id=f"b_{idx // BUCKET_DOMAIN_SIZE}",
                search_kql=f"({joined}) {received_clause}",
                top=BUCKET_TOP,
            )
        )

    queries.append(
        MicrosoftQuerySpec(
            query_id="wide_discovery",
            search_kql=f"({_WIDE_DISCOVERY_KQL_FROM}) {received_clause}",
            top=WIDE_DISCOVERY_TOP,
        )
    )
    return queries


def _build_batch_payload(specs: Sequence[MicrosoftQuerySpec]) -> dict:
    requests = []
    for spec in specs:
        params = urlencode(
            {
                "$search": f'"{spec.search_kql}"',
                "$select": "id,from,sender,subject,receivedDateTime",
                "$top": str(spec.top),
            }
        )
        requests.append(
            {
                "id": spec.query_id,
                "method": "GET",
                "url": f"{GRAPH_INBOX_MESSAGES_PATH}?{params}",
                "headers": {"ConsistencyLevel": "eventual"},
            }
        )
    return {"requests": requests}


def _graph_message_to_header(msg: dict) -> tuple[str | None, InboxMessageHeader | None]:
    msg_id = msg.get("id")
    recipient = msg.get("from") or msg.get("sender") or {}
    email_obj = (
        recipient.get("emailAddress") if isinstance(recipient, dict) else None
    ) or {}
    address = str(email_obj.get("address") or "").strip()
    if not address:
        return None, None
    name = str(email_obj.get("name") or "").strip()
    return (
        str(msg_id) if msg_id else None,
        InboxMessageHeader(
            from_name=name,
            from_email=address,
            subject=str(msg.get("subject") or ""),
            received_at=str(msg.get("receivedDateTime") or ""),
            # Avoid requesting internetMessageHeaders (adds ~10KB/message).
            has_list_unsubscribe=None,
        ),
    )


async def scan_microsoft_inbox(
    access_token: str,
    *,
    lookback_days: int = DEFAULT_LOOKBACK_DAYS,
    timeout_s: float = DEFAULT_SCAN_TIMEOUT_S,
    since_date: date | None = None,
    client: httpx.AsyncClient | None = None,
) -> tuple[list[InboxMessageHeader], InboxScanStats]:
    """Fetch transient metadata headers from Outlook/M365 via Graph ``$batch``."""
    started = monotonic()
    deadline = started + timeout_s
    queries = build_microsoft_queries(
        lookback_days=lookback_days, since_date=since_date
    )

    partial = False
    queries_run = 0
    seen_ids: set[str] = set()
    headers: list[InboxMessageHeader] = []

    owns_client = client is None
    http_client = client or httpx.AsyncClient()
    try:
        for idx in range(0, len(queries), MAX_GRAPH_CONCURRENT_BATCH_SIZE):
            remaining = deadline - monotonic()
            if remaining <= 0.25:
                partial = True
                break

            chunk = queries[idx : idx + MAX_GRAPH_CONCURRENT_BATCH_SIZE]
            queries_run += len(chunk)
            payload = _build_batch_payload(chunk)

            try:
                # httpx's timeout bounds each wait for a chunk; this bounds
                # the whole exchange, so a slow answer cannot carry the scan
                # past its deadline.
                async with asyncio.timeout(remaining):
                    resp = await http_client.post(
                        GRAPH_BATCH_URL,
                        json=payload,
                        headers={
                            "Authorization": f"Bearer {access_token}",
                            "Content-Type": "application/json",
                        },
                        timeout=remaining,
                    )
            except (httpx.HTTPError, TimeoutError) as exc:
                logger.warning("Microsoft Graph inbox discovery batch failed: %s", exc)
                partial = True
                break

            if resp.status_code in (401, 403):
                logger.info(
                    "Microsoft Graph inbox discovery rejected with %s", resp.status_code
                )
                partial = True
                break
            if resp.status_code == 429 or resp.status_code >= 500:
                logger.warning(
                    "Microsoft Graph inbox discovery throttled/error (%s)",
                    resp.status_code,
                )
                partial = True
                break
            if resp.status_code != 200:
                partial = True
                break

            try:
                body = resp.json()
            except ValueError:
                partial = True
                break

            responses = body.get("responses") if isinstance(body, dict) else None
            if not isinstance(responses, list):
                partial = True
                break

            # Graph ties each answer to its request by id, and a batch can
            # come back without one of them.
            answers = {
                item["id"]: item
                for item in responses
                if isinstance(item, dict) and isinstance(item.get("id"), str)
            }
            abort_auth = False
            abort_throttled = False
            for spec in chunk:
                item = answers.get(spec.query_id, {})
                status = item.get("status")
                if status in (401, 403):
                    abort_auth = True
                    continue
                if status == 429:
                    abort_throttled = True
                    continue

                inner_body = item.get("body") if status == 200 else None
                messages = (
                    inner_body.get("value") if isinstance(inner_body, dict) else None
                )
                # Unanswered, answered with another error, or answered without
                # a result list; an empty list is a search that found nothing.
                if not isinstance(messages, list):
                    partial = True
                    continue
                for msg in messages:
                    if not isinstance(msg, dict):
                        continue
                    msg_id, header = _graph_message_to_header(msg)
                    if header is None:
                        continue
                    if msg_id:
                        if msg_id in seen_ids:
                            continue
                        seen_ids.add(msg_id)
                    headers.append(header)

            if abort_auth or abort_throttled:
                partial = True
                break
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
