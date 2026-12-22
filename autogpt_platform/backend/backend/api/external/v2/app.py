"""
V2 External API Application

This module defines the FastAPI application for the v2 external API.
"""

from fastapi import FastAPI
from starlette.types import ASGIApp, Receive, Scope, Send

from backend.api.middleware.security import SecurityHeadersMiddleware
from backend.api.utils.openapi import serve_docs, sort_openapi

from .body_limit import BodySizeLimitMiddleware
from .errors import add_v2_exception_handlers
from .global_rate_limit import GlobalRateLimitMiddleware
from .mcp_server import MCP_PATH, mcp_mount
from .routes import v2_router

DESCRIPTION = """
The v2 API provides comprehensive access to the AutoGPT Platform for building
integrations, automations, and custom applications.

### Key Improvements over v1

- **Consistent naming**: Uses `graph_id`/`graph_version` consistently
- **One list shape**: every list endpoint takes `limit`/`cursor` and returns
  `{"items": [...], "next_cursor": ..., "total_count": ...}`
- **One error shape**: every non-2xx response is
  `{"error": {"code", "message", "details"}}`
- **Comprehensive coverage**: Access to library, runs, schedules, credits, and more
- **Human-in-the-loop**: Review and approve agent decisions via the API

For authentication details and usage examples, see the
[API Integration Guide](https://agpt.co/docs/platform/api-and-integrations/api-guide).

### Rate Limits

All endpoints are subject to a global rate limit per authenticated user:
**200 requests per minute**. Unauthenticated requests are limited to
**5 requests per minute** per client IP.

Some endpoints have additional per-endpoint rate limits (documented on each
endpoint). When a rate limit is exceeded, the API returns `429 Too Many Requests`.

### Pagination

List endpoints take `limit` (1-100, default 20) and `cursor`, and return
`{"items": [...], "next_cursor": ..., "total_count": ...}`. Pass `next_cursor`
back as `cursor` for the next page; it is `null` on the last page. Cursors are
opaque. `total_count` counts the matches across all pages, and is `null` only
where the source cannot report one.

### Status codes

`201` when a resource is created, `202` when work is queued, `204` on delete,
`200` on everything else. An endpoint that starts work, stores files or calls
out answers `402` (`payment_required`) for an account without an active plan.

### Errors

Every non-2xx response is `{"error": {"code", "message", "details"}}`. Branch
on `code`, a stable snake_case identifier; `message` is for humans.
""".strip()

v2_app = FastAPI(
    title="AutoGPT Platform External API",
    summary="External API for AutoGPT Platform integrations (v2)",
    description=DESCRIPTION,
    version="2.0.0",
    # serve_docs adds both pages, in a form that works behind a proxy prefix.
    docs_url=None,
    redoc_url=None,
    openapi_url="/openapi.json",
    # Otherwise the mount path is served as a relative first server, which is
    # wrong behind a proxy prefix such as the single container's `/_agpt`.
    root_path_in_servers=False,
    servers=[
        {
            "url": "https://backend.agpt.co/api/v2",
            "description": "AutoGPT Cloud",
        },
        {
            "url": "{origin}/api/v2",
            "description": "Self-hosted with Docker Compose",
            "variables": {"origin": {"default": "http://localhost:8006"}},
        },
        {
            "url": "{origin}/_agpt/api/v2",
            "description": "Self-hosted single container",
            "variables": {"origin": {"default": "http://localhost:3000"}},
        },
    ],
    openapi_tags=[
        {
            "name": "graphs",
            "x-page-title": "Graphs",
            "description": "Create, update, and manage agent graphs",
        },
        {
            "name": "schedules",
            "x-page-title": "Schedules",
            "description": "Manage scheduled graph executions",
        },
        {
            "name": "blocks",
            "x-page-title": "Blocks",
            "description": "Discover available building blocks",
        },
        {
            "name": "search",
            "x-page-title": "Search",
            "description": "Cross-domain hybrid search across agents, blocks, and docs",
        },
        {
            "name": "marketplace",
            "x-page-title": "Marketplace",
            "description": "Browse agents and creators, manage submissions",
        },
        {
            "name": "library",
            "x-page-title": "Library",
            "description": "Manage your agent library, run agents, organize with folders",
        },
        {
            "name": "presets",
            "x-page-title": "Presets",
            "description": "Saved run inputs for agents, and webhook triggers that run them",
        },
        {
            "name": "runs",
            "x-page-title": "Runs",
            "description": "Monitor, stop, delete, and share agent runs; manage human-in-the-loop reviews",
        },
        {
            "name": "credits",
            "x-page-title": "Credits",
            "description": "Check balance and view transaction history",
        },
        {
            "name": "integrations",
            "x-page-title": "Integrations",
            "description": "List, create, and delete integration credentials",
        },
        {
            "name": "files",
            "x-page-title": "Files",
            "description": "Upload, list, download, and delete workspace files",
        },
        {
            "name": "identity",
            "x-page-title": "Identity",
            "description": "Who the credentials act as, and in which organization and team",
        },
    ],
)


class MCPPathWithoutSlash:
    """Serves the MCP server's URL without its trailing slash as the mount
    serves it with one, instead of redirecting: Claude's connector check sends
    the URL that way and follows no redirect. The protected resource document
    names this URL as the resource."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        bare = scope.get("root_path", "") + MCP_PATH
        if scope["type"] == "http" and scope["path"] == bare:
            # In place, not on a copy: the platform app's body limit keeps this
            # scope and stands aside only if v2's own limit marks it.
            scope["path"] = f"{bare}/"
            if "raw_path" in scope:
                scope["raw_path"] += b"/"
        await self.app(scope, receive, send)


serve_docs(v2_app)

v2_app.add_middleware(GlobalRateLimitMiddleware)
# Inside the security headers, so its 413 carries them; outside the rate
# limiter, so a body declared too long is refused before any credential check.
v2_app.add_middleware(BodySizeLimitMiddleware)
v2_app.add_middleware(SecurityHeadersMiddleware)
# Outermost, so every middleware and the router see the path with its slash.
v2_app.add_middleware(MCPPathWithoutSlash)
v2_app.include_router(v2_router)

# Mounted sub-apps do NOT inherit exception handlers from the parent app,
# so we must register them here for the v2 API specifically.
add_v2_exception_handlers(v2_app)

# MCP server (Copilot tools via Streamable HTTP). The platform app's lifespan
# runs it; see `MCPMount`.
v2_app.mount(MCP_PATH, mcp_mount)

# Sort OpenAPI schema to eliminate diff on refactors
sort_openapi(v2_app)


def _route_try_it_through_the_docs_proxy(app: FastAPI) -> None:
    """The docs site calls the API from the reader's browser to "Test it",
    and the API does not allow that origin; GitBook's proxy makes the call
    server-side instead, and only to the hosts listed in `servers`."""
    wrapped = app.openapi

    def openapi():
        if app.openapi_schema:
            return app.openapi_schema
        schema = wrapped()
        schema["x-enable-proxy"] = True
        app.openapi_schema = schema
        return schema

    app.openapi = openapi


_route_try_it_through_the_docs_proxy(v2_app)
