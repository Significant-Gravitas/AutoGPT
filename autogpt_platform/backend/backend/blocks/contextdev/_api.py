import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from backend.sdk import APIKeyCredentials, Requests

from ._http import raise_for_status

CONTEXTDEV_API_URL = "https://api.context.dev"
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class ContextDevAuth(str, Enum):
    ANONYMOUS = "anonymous"
    API_KEY = "api_key"


def sanitize_upstream_text(text: str | None) -> str:
    if not text:
        return ""
    return _CONTROL_CHARS_RE.sub("", text).strip()


@dataclass
class ContextDevResult:
    url: str
    title: str
    description: str = ""
    published_at: str | None = None
    highlights: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "url": self.url,
            "title": self.title,
            "description": self.description,
        }
        if self.published_at:
            data["published_at"] = self.published_at
        if self.highlights:
            data["highlights"] = self.highlights
        return data


@dataclass
class ContextDevSearchResponse:
    results: list[ContextDevResult]
    request_id: str | None = None


@dataclass
class ContextDevScrapeResponse:
    url: str
    markdown: str
    request_id: str | None = None


class ContextDevClient:
    def __init__(
        self,
        auth: ContextDevAuth,
        credentials: APIKeyCredentials | None = None,
    ):
        headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if auth == ContextDevAuth.API_KEY:
            if not credentials:
                raise ValueError("API key credentials are required for API_KEY auth.")
            api_key = credentials.api_key.get_secret_value().strip()
            if not api_key:
                raise ValueError("Context.dev API key must not be empty.")
            headers["Authorization"] = f"Bearer {api_key}"

        self._auth = auth
        self._http = Requests(
            trusted_origins=[CONTEXTDEV_API_URL],
            extra_headers=headers,
            raise_for_status=False,
            retry_max_attempts=1,
        )

    async def search(
        self,
        query: str,
        max_results: int = 10,
        include_domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
    ) -> ContextDevSearchResponse:
        cleaned_query = query.strip()[:500]
        if not cleaned_query:
            raise ValueError("Search query must not be empty.")

        max_limit = 10 if self._auth == ContextDevAuth.ANONYMOUS else 100
        limit = max(1, min(max_results, max_limit))

        payload: dict[str, Any] = {
            "query": cleaned_query,
            "limit": limit,
        }
        index_cfg: dict[str, Any] = {"id": "web"}
        if include_domains:
            index_cfg["includeDomains"] = include_domains
        if exclude_domains:
            index_cfg["excludeDomains"] = exclude_domains
        if len(index_cfg) > 1:
            payload["index"] = index_cfg

        response = await self._http.post(
            f"{CONTEXTDEV_API_URL}/v1/search", json=payload
        )
        raise_for_status(response, "search")

        body = response.json()
        raw_results = body.get("results") or []
        results: list[ContextDevResult] = []
        for item in raw_results:
            if not isinstance(item, dict):
                continue
            url = sanitize_upstream_text(item.get("url"))
            if not url:
                continue
            title = sanitize_upstream_text(item.get("title")) or url
            description = sanitize_upstream_text(item.get("description"))
            published_at = sanitize_upstream_text(item.get("published_at")) or None
            raw_highlights = item.get("highlights")
            highlights = (
                [
                    sanitize_upstream_text(h)
                    for h in raw_highlights
                    if sanitize_upstream_text(h)
                ]
                if isinstance(raw_highlights, list)
                else []
            )
            results.append(
                ContextDevResult(
                    url=url,
                    title=title,
                    description=description,
                    published_at=published_at,
                    highlights=highlights,
                )
            )

        request_id = body.get("request_id") if isinstance(body, dict) else None
        return ContextDevSearchResponse(results=results, request_id=request_id)

    async def scrape(self, url: str) -> ContextDevScrapeResponse:
        cleaned_url = url.strip()
        if not cleaned_url:
            raise ValueError("URL must not be empty.")

        payload: dict[str, Any] = {
            "url": cleaned_url,
            "formats": {"markdown": True},
        }
        response = await self._http.post(
            f"{CONTEXTDEV_API_URL}/v1/web/scrape", json=payload
        )
        raise_for_status(response, "scrape")

        body = response.json()
        markdown_block = body.get("markdown") if isinstance(body, dict) else None
        if not isinstance(markdown_block, dict) or not markdown_block.get("success"):
            error_msg = (
                markdown_block.get("error")
                if isinstance(markdown_block, dict) and markdown_block.get("error")
                else "No markdown returned by Context.dev scrape endpoint."
            )
            raise ValueError(str(error_msg))

        markdown_text = sanitize_upstream_text(markdown_block.get("data"))
        resolved_url = sanitize_upstream_text(body.get("url")) or cleaned_url
        request_id = body.get("request_id") if isinstance(body, dict) else None
        return ContextDevScrapeResponse(
            url=resolved_url,
            markdown=markdown_text,
            request_id=request_id,
        )
