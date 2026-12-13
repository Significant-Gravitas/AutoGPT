"""Two organization features have no screen and stay out of the first release:
moving a workflow or a store listing to another organization (transfers), and
turning a personal organization into a team one (convert). Their code stays;
no route serves them."""

import re

from starlette.routing import Match

from backend.api.rest_api import app

UNSHIPPED_REQUESTS = [
    ("GET", "/api/internal/transfers"),
    ("POST", "/api/internal/transfers"),
    ("POST", "/api/internal/transfers/transfer-1/approve"),
    ("POST", "/api/internal/transfers/transfer-1/reject"),
    ("POST", "/api/internal/transfers/transfer-1/execute"),
    ("POST", "/api/internal/orgs/org-1/convert"),
]
UNSHIPPED_PATH = re.compile(r"^/api/internal/(transfers(/|$)|orgs/\{[^}]+\}/convert$)")


def test_transfers_and_convert_have_no_route() -> None:
    served = [
        f"{method} {path} -> {route!r}"
        for method, path in UNSHIPPED_REQUESTS
        for route in app.routes
        if route.matches({"type": "http", "method": method, "path": path})[0]
        is not Match.NONE
    ]
    in_schema = [path for path in app.openapi()["paths"] if UNSHIPPED_PATH.match(path)]

    assert served == []
    assert in_schema == []
