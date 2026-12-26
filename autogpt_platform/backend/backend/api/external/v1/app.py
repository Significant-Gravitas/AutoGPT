"""
V1 External API Application

This module defines the FastAPI application for the v1 external API.
"""

from fastapi import FastAPI

from backend.api.external.middleware import add_auth_responses_to_openapi
from backend.api.middleware.security import SecurityHeadersMiddleware
from backend.api.utils.exceptions import add_exception_handlers
from backend.api.utils.openapi import serve_docs, sort_openapi

from .routes import v1_router

DESCRIPTION = """
The v1 API provides access to core AutoGPT functionality for external integrations.

**Deprecated**: v1 stops working on 2027-02-01; its last day of service is
2027-01-31. New integrations should use [v2](../../api/v2/docs).

For authentication details and usage examples, see the
[API Integration Guide](https://agpt.co/docs/platform/api-and-integrations/api-guide).
"""

v1_app = FastAPI(
    title="AutoGPT Platform API",
    summary="External API for AutoGPT Platform integrations (v1)",
    description=DESCRIPTION,
    version="1.0.0",
    # serve_docs adds both pages, in a form that works behind a proxy prefix.
    docs_url=None,
    redoc_url=None,
    openapi_url="/openapi.json",
    openapi_tags=[
        {"name": "user", "description": "User information"},
        {"name": "blocks", "description": "Block operations"},
        {"name": "graphs", "description": "Graph execution"},
        {"name": "store", "description": "Marketplace agents and creators"},
        {"name": "integrations", "description": "OAuth credential management"},
        {"name": "tools", "description": "AI assistant tools"},
    ],
)

serve_docs(v1_app)

v1_app.add_middleware(SecurityHeadersMiddleware)
v1_app.include_router(v1_router)

# Mounted sub-apps do NOT inherit exception handlers from the parent app.
# Third parties call v1, so a 500 says nothing about what failed inside.
add_exception_handlers(v1_app, server_error_detail=False)

# Add 401 responses to authenticated endpoints in OpenAPI spec
add_auth_responses_to_openapi(v1_app)
# Sort OpenAPI schema to eliminate diff on refactors
sort_openapi(v1_app)
