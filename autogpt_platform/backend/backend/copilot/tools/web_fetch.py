"""Web fetch tool — safely retrieve public web page content."""

import asyncio
import logging
import re
from html import escape, unescape
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urljoin

import aiohttp
from prisma.enums import APIKeyPermission

from backend.copilot.model import ChatSession
from backend.util.html_to_text import BoundedHTML2Text
from backend.util.request import Requests, Response

from .base import BaseTool
from .interview_lookups import (
    INTERVIEW_FETCH_CONTENT_TYPE_CHARS,
    INTERVIEW_FETCH_MAX_BYTES,
    INTERVIEW_FETCH_MAX_CHARS,
    INTERVIEW_FETCH_TIMEOUT_S,
    INTERVIEW_FETCH_TITLE_CHARS,
    INTERVIEW_FETCH_URL_CHARS,
    PAGE_FAILED_MESSAGE,
    PAGE_NOT_NAMED,
    PAGE_NOT_NAMED_MESSAGE,
    PAGE_UNREADABLE_MESSAGE,
    TypedAddress,
    interview_refusal,
    is_interview,
    lookup_refused,
    same_host,
    select_typed_address,
    take_interview_lookup,
)
from .models import ErrorResponse, ToolResponseBase, WebFetchResponse
from .refused_pages import refused_page_notice

logger = logging.getLogger(__name__)

# Limits
_MAX_DOWNLOAD_BYTES = (
    2_097_152  # 2 MB of the response body is decoded and converted to text
)
_MAX_TEXT_CHARS = 100_000  # 100K characters text budget for the model
# Conversion stops here, leaving room for the whitespace it strips last.
_MAX_CONVERTED_CHARS = 10 * _MAX_TEXT_CHARS
_REQUEST_TIMEOUT = aiohttp.ClientTimeout(total=15)

# Content types we'll read as text
_TEXT_CONTENT_TYPES = {
    "text/html",
    "text/plain",
    "text/xml",
    "text/csv",
    "text/markdown",
    "application/json",
    "application/xml",
    "application/xhtml+xml",
    "application/rss+xml",
    "application/atom+xml",
    # RFC 7807 — JSON problem details; used by many REST APIs for error responses
    "application/problem+json",
    "application/problem+xml",
    "application/ld+json",
}

# SPA container and fallback signals
_SPA_SHELL_PATTERNS = re.compile(
    r"""(?<![-a-zA-Z0-9_])id\s*=\s*['"]?(?:root|__next|app)['"]?(?=[\s>/]|$)""",
    re.IGNORECASE,
)
_SPA_FALLBACK_TEXT = "you need to enable javascript to run this app"


class _HTMLCleaner(HTMLParser):
    """Filter out non-content elements (script, style, noscript, svg) before text extraction.

    While html2text ignores script and style contents natively, this cleaner additionally
    drops noscript and svg elements and strips non-content tags before markdown conversion.
    """

    _DROP_TAGS = frozenset({"script", "style", "noscript", "svg"})

    def __init__(self, collapse_whitespace: bool = False) -> None:
        super().__init__(convert_charrefs=False)
        self._skip_depth = 0
        self._pieces: list[str] = []
        # Every run of whitespace in the text, across tags and character
        # references, becomes one space: the text keeps its words, not its
        # layout, and converts in time linear in its size.
        self._collapse = collapse_whitespace
        self._after_space = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in self._DROP_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0:
            attr_str = "".join(
                f' {k}="{escape(v, quote=True)}"' if v is not None else f" {k}"
                for k, v in attrs
            )
            self._pieces.append(f"<{tag}{attr_str}>")

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in self._DROP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
                if self._skip_depth == 0:
                    self._pieces.append(" ")
        elif self._skip_depth == 0:
            self._pieces.append(f"</{tag}>")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in self._DROP_TAGS:
            if self._skip_depth == 0:
                self._pieces.append(" ")
        elif self._skip_depth == 0:
            attr_str = "".join(
                f' {k}="{escape(v, quote=True)}"' if v is not None else f" {k}"
                for k, v in attrs
            )
            self._pieces.append(f"<{tag}{attr_str} />")

    def handle_data(self, data: str) -> None:
        if self._skip_depth != 0:
            return
        if self._collapse:
            self._append_collapsed(escape(data, quote=False))
        else:
            self._pieces.append(data)

    def handle_entityref(self, name: str) -> None:
        if self._skip_depth == 0:
            self._append_reference(f"&{name};")

    def handle_charref(self, name: str) -> None:
        if self._skip_depth == 0:
            self._append_reference(f"&#{name};")

    def _append_reference(self, reference: str) -> None:
        if self._collapse and not unescape(reference).strip():
            self._append_collapsed(" ")
        else:
            self._after_space = False
            self._pieces.append(reference)

    def _append_collapsed(self, text: str) -> None:
        text = _WHITESPACE_RUN_RE.sub(" ", text)
        if self._after_space:
            text = text.lstrip(" ")
        if text:
            self._pieces.append(text)
            self._after_space = text.endswith(" ")

    def get_cleaned_html(self) -> str:
        return "".join(self._pieces)


_WHITESPACE_RUN_RE = re.compile(r"\s+")
# An element with nothing but whitespace in it, and a run of line breaks.
_EMPTY_ELEMENT_RE = re.compile(r"<([a-zA-Z][\w-]*)(?:\s[^<>]*)?>\s*</\1\s*>")
_LINE_BREAKS_RE = re.compile(r"(?:<br\b[^<>]*>\s*){3,}", re.IGNORECASE)
_EMPTY_ELEMENT_PASSES = 4


def _is_text_content(content_type: str) -> bool:
    base = content_type.split(";")[0].strip().lower()
    return base in _TEXT_CONTENT_TYPES or base.startswith("text/")


def _html_to_text(
    html: str,
    collapse_whitespace: bool = False,
    max_chars: int = _MAX_CONVERTED_CHARS,
) -> str:
    cleaner = _HTMLCleaner(collapse_whitespace)
    try:
        cleaner.feed(html)
        cleaned_html = cleaner.get_cleaned_html()
    except Exception as err:
        logger.debug(
            "HTML cleaner encountered an error, falling back to raw html: %s", err
        )
        cleaned_html = (
            _WHITESPACE_RUN_RE.sub(" ", html) if collapse_whitespace else html
        )
    h = BoundedHTML2Text(max_chars)
    h.ignore_links = False
    h.ignore_images = True
    h.body_width = 0
    return h.handle(cleaned_html).strip()


def _interview_html_to_text(html: str) -> str:
    """An interview's page as prose, in time linear in the page's size: its
    whitespace is collapsed and its empty elements dropped before it is
    converted, and the conversion stops a little past what the interview
    returns."""
    for _ in range(_EMPTY_ELEMENT_PASSES):
        html, dropped = _EMPTY_ELEMENT_RE.subn("", html)
        if not dropped:
            break
    html = _LINE_BREAKS_RE.sub("<br><br>", html)
    return _html_to_text(
        html, collapse_whitespace=True, max_chars=10 * INTERVIEW_FETCH_MAX_CHARS
    )


_TITLE_OPEN_RE = re.compile(r"<title", re.IGNORECASE)
_TITLE_CLOSE_RE = re.compile(r"</title>", re.IGNORECASE)


def _extract_title(html: str) -> str | None:
    # A later <title can't have an end the first one lacks.
    opening = _TITLE_OPEN_RE.search(html)
    if not opening:
        return None
    content_start = html.find(">", opening.end()) + 1
    if not content_start:
        return None
    closing = _TITLE_CLOSE_RE.search(html, content_start)
    if not closing:
        return None
    title = re.sub(r"\s+", " ", unescape(html[content_start : closing.start()]))
    return title.strip() or None


def _is_client_rendered_shell(raw_html: str, extracted_text: str) -> bool:
    """Near-empty readable text on a page that carries an SPA mount point or noscript fallback."""
    if len(extracted_text.strip()) >= 200:
        return False
    return bool(_SPA_SHELL_PATTERNS.search(raw_html)) or (
        _SPA_FALLBACK_TEXT in raw_html.lower()
    )


_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_INTERVIEW_MAX_REDIRECTS = 5


class _LeftNamedPages(Exception):
    """An interview's read was sent on to another host."""


async def _read_named_page(client: Requests, address: TypedAddress) -> Response:
    """Read the person's *address* for an interview, following a redirect
    only while it stays on that address's host."""
    url = address.url
    for _ in range(_INTERVIEW_MAX_REDIRECTS + 1):
        response = await client.get(
            url,
            allow_redirects=False,
            timeout=aiohttp.ClientTimeout(total=INTERVIEW_FETCH_TIMEOUT_S),
            max_body_bytes=INTERVIEW_FETCH_MAX_BYTES,
        )
        location = response.headers.get("location")
        if response.status not in _REDIRECT_STATUSES or not location:
            return response
        next_url = same_host(urljoin(response.url, location), address)
        if next_url is None:
            raise _LeftNamedPages
        url = next_url
    raise _LeftNamedPages


def _interview_text_and_title(raw_text: str) -> tuple[str, str | None]:
    """An interview page's readable text and its title; a title that cannot
    be read is left out."""
    text = _interview_html_to_text(raw_text)
    try:
        title = _extract_title(raw_text)
    except ValueError:
        title = None
    return text, title


async def _read_as_text(
    client: Requests, address: TypedAddress
) -> tuple[Response, str, str, str | None]:
    """The page at *address*: the response, its body as text, its readable
    text and its title. A body that is not text is left unread."""
    response = await _read_named_page(client, address)
    content_type = response.headers.get("content-type", "")
    if not _is_text_content(content_type):
        return response, "", "", None
    raw_text = response.content[:INTERVIEW_FETCH_MAX_BYTES].decode(
        "utf-8", errors="replace"
    )
    if "html" not in content_type.lower():
        return response, raw_text, raw_text, None
    text, title = await asyncio.to_thread(_interview_text_and_title, raw_text)
    return response, raw_text, text, title


class WebFetchTool(BaseTool):
    """Safely fetch content from a public URL using SSRF-protected HTTP."""

    @property
    def name(self) -> str:
        return "web_fetch"

    @property
    def allow_external_use(self):
        # Fetches a caller-chosen URL from platform infrastructure.
        return True, [APIKeyPermission.USE_TOOLS]

    @property
    def description(self) -> str:
        return "Fetch a public web page. Public URLs only — internal addresses blocked. Returns readable text from HTML by default."

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "Public HTTP/HTTPS URL.",
                },
                "extract_text": {
                    "type": "boolean",
                    "description": "Extract text from HTML (default: true).",
                    "default": True,
                },
            },
            "required": ["url"],
        }

    @property
    def requires_auth(self) -> bool:
        return False

    async def _execute(
        self,
        user_id: str | None,
        session: ChatSession,
        url: str = "",
        extract_text: bool = True,
        **kwargs: Any,
    ) -> ToolResponseBase:
        url = url.strip()
        session_id = session.session_id if session else None

        if not url:
            return ErrorResponse(
                message="Please provide a URL to fetch.",
                error="missing_url",
                session_id=session_id,
            ).from_outside()

        if is_interview(session):
            return await self._interview_fetch(session, url)

        try:
            client = Requests(raise_for_status=False, retry_max_attempts=1)
            # Read no more than the cap: the whole body was buffered first.
            response = await client.get(
                url, timeout=_REQUEST_TIMEOUT, max_body_bytes=_MAX_DOWNLOAD_BYTES
            )
        except ValueError as e:
            # validate_url raises ValueError for SSRF / blocked IPs
            return ErrorResponse(
                message=f"URL blocked: {e}",
                error="url_blocked",
                session_id=session_id,
            ).from_outside()
        except Exception as e:
            logger.warning(f"[web_fetch] Request failed for {url}: {e}")
            return ErrorResponse(
                message=f"Failed to fetch URL: {e}",
                error="fetch_failed",
                session_id=session_id,
            ).from_outside(str(e))

        content_type = response.headers.get("content-type", "")
        if not _is_text_content(content_type):
            return ErrorResponse(
                message=f"Non-text content type: {content_type.split(';')[0]}",
                error="unsupported_content_type",
                session_id=session_id,
            ).from_outside(content_type.split(";")[0])

        raw_bytes = response.content[:_MAX_DOWNLOAD_BYTES]
        raw_text = raw_bytes.decode("utf-8", errors="replace")

        title = None
        is_html = "html" in content_type.lower()
        raw_truncated = len(response.content) > _MAX_DOWNLOAD_BYTES
        text_truncated = False

        if is_html:
            title = _extract_title(raw_text)
            if extract_text:
                text = await asyncio.to_thread(_html_to_text, raw_text)
            else:
                text = raw_text
        else:
            text = raw_text

        # Enforce character budget on the extracted text
        if len(text) > _MAX_TEXT_CHARS:
            text = text[:_MAX_TEXT_CHARS]
            text_truncated = True

        notice = refused_page_notice(
            response.url,
            bot_check=response.headers.get("cf-mitigated", "").lower() == "challenge",
            # A server error or rate limit is worth a retry, not a sign-in wall.
            content_withheld=is_html
            and extract_text
            and not text.strip()
            and response.status < 500
            and response.status != 429,
        )
        if notice:
            # A declared part the response does not carry gets the whole
            # response judged, this notice included.
            return ErrorResponse(
                message=notice,
                error="page_refused",
                details={"url": response.url},
                session_id=session_id,
            ).from_outside(response.url)

        truncated = raw_truncated or text_truncated
        page = text

        message = f"Fetched {url}"

        # Detect JavaScript-rendered SPA shells and surface an actionable hint
        if is_html and extract_text and _is_client_rendered_shell(raw_text, text):
            hint = (
                "[Notice: Content not rendered. This page appears to require JavaScript "
                "to render its content. Use the 'tool:browser_navigate' tool instead.]"
            )
            text = f"{hint}\n\n{text}".strip()
            message = f"Fetched {url} — warning: content not rendered (use tool:browser_navigate)"

        if text_truncated and raw_truncated:
            message += f" (download capped at {_MAX_DOWNLOAD_BYTES:,} bytes, text truncated to {_MAX_TEXT_CHARS:,} chars)"
            text += (
                f"\n\n[Content truncated — response exceeded {_MAX_DOWNLOAD_BYTES:,} bytes "
                f"and text was capped at {_MAX_TEXT_CHARS:,} characters]"
            )
        elif text_truncated:
            message += f" (truncated to {_MAX_TEXT_CHARS:,} chars)"
            text += f"\n\n[Content truncated — limit of {_MAX_TEXT_CHARS:,} characters reached]"
        elif raw_truncated:
            message += f" (raw content truncated at {_MAX_DOWNLOAD_BYTES:,} bytes)"
            text += f"\n\n[Content truncated — response body exceeded network cap of {_MAX_DOWNLOAD_BYTES:,} bytes]"

        return WebFetchResponse(
            message=message,
            url=response.url,
            status_code=response.status,
            content_type=content_type.split(";")[0].strip(),
            content=text,
            title=title,
            content_length=len(response.content),
            truncated=truncated,
            session_id=session_id,
        ).from_outside(page, title, response.url, content_type.split(";")[0].strip())

    async def _interview_fetch(
        self, session: ChatSession, url: str
    ) -> ToolResponseBase:
        """An onboarding interview's read: an address the person typed, as
        they typed it, a few per interview, within one deadline, as text, and
        short. *url* only picks which of their addresses is read. Every answer
        but the page itself is in the platform's words."""
        address = select_typed_address(session, url)
        if address is None:
            return interview_refusal(session, PAGE_NOT_NAMED_MESSAGE, PAGE_NOT_NAMED)
        if not await take_interview_lookup(session, self.name):
            return lookup_refused(session)

        try:
            client = Requests(raise_for_status=False, retry_max_attempts=1)
            # One deadline for the whole read: every hop and the conversion.
            async with asyncio.timeout(INTERVIEW_FETCH_TIMEOUT_S):
                response, raw_text, text, title = await _read_as_text(client, address)
        except TimeoutError:
            return interview_refusal(session, PAGE_FAILED_MESSAGE, "fetch_timeout")
        except _LeftNamedPages:
            return interview_refusal(session, PAGE_FAILED_MESSAGE, "page_moved")
        except ValueError:
            return interview_refusal(session, PAGE_UNREADABLE_MESSAGE, "url_blocked")
        except Exception as e:
            logger.warning(f"[web_fetch] Interview read failed: {type(e).__name__}")
            return interview_refusal(session, PAGE_FAILED_MESSAGE, "fetch_failed")

        content_type = response.headers.get("content-type", "")
        if not _is_text_content(content_type):
            return interview_refusal(
                session, PAGE_UNREADABLE_MESSAGE, "unsupported_content_type"
            )
        is_html = "html" in content_type.lower()

        refused = refused_page_notice(
            response.url,
            bot_check=response.headers.get("cf-mitigated", "").lower() == "challenge",
            content_withheld=is_html
            and not text.strip()
            and response.status < 500
            and response.status != 429,
        )
        if refused:
            return interview_refusal(session, PAGE_FAILED_MESSAGE, "page_refused")
        if is_html and _is_client_rendered_shell(raw_text, text):
            return interview_refusal(
                session,
                "This page shows its content only in a browser. Carry on without it.",
                "page_not_rendered",
            )

        truncated = (
            len(response.content) > INTERVIEW_FETCH_MAX_BYTES
            or len(text) > INTERVIEW_FETCH_MAX_CHARS
        )
        text = text[:INTERVIEW_FETCH_MAX_CHARS]
        title = title[:INTERVIEW_FETCH_TITLE_CHARS] if title else None
        final_url = response.url[:INTERVIEW_FETCH_URL_CHARS]
        content_type = content_type.split(";")[0].strip()
        content_type = content_type[:INTERVIEW_FETCH_CONTENT_TYPE_CHARS]
        message = f"Fetched {final_url}"
        if truncated:
            message += f" (first {INTERVIEW_FETCH_MAX_CHARS:,} chars)"

        return WebFetchResponse(
            message=message,
            url=final_url,
            status_code=response.status,
            content_type=content_type,
            content=text,
            title=title,
            content_length=len(response.content),
            truncated=truncated,
            session_id=session.session_id,
        ).from_outside(text, title, final_url, content_type)
