"""Two organization features have no screen and stay out of the first release:
moving a workflow or a store listing to another organization (transfers), and
turning a personal organization into a team one (convert). Their code stays;
no route serves them."""

import re

from starlette.routing import Match, Route

from backend.api.rest_api import app

UNSHIPPED_REQUESTS = [
    ("GET", "/api/transfers"),
    ("POST", "/api/transfers"),
    ("POST", "/api/transfers/transfer-1/approve"),
    ("POST", "/api/transfers/transfer-1/reject"),
    ("POST", "/api/transfers/transfer-1/execute"),
    ("POST", "/api/orgs/org-1/convert"),
]
UNSHIPPED_PATH = re.compile(r"^/api/(transfers(/|$)|orgs/\{[^}]+\}/convert$)")


def test_transfers_and_convert_have_no_route() -> None:
    served = [
        f"{method} {path} -> {route.path}"
        for method, path in UNSHIPPED_REQUESTS
        for route in app.routes
        if isinstance(route, Route)
        and route.matches({"type": "http", "method": method, "path": path})[0]
        is not Match.NONE
    ]
    in_schema = [path for path in app.openapi()["paths"] if UNSHIPPED_PATH.match(path)]

    assert served == []
    assert in_schema == []
