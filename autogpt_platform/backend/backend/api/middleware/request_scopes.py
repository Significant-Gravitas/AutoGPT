from starlette.types import ASGIApp, Receive, Scope, Send

from backend.data.request_scopes import request_scope_record


class RequestScopesMiddleware:
    """Each request to the REST or External API keeps a record of the scopes
    its context verified (`backend.data.request_scopes`), and the record ends
    with the request, so nothing verified is carried into another one."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        with request_scope_record():
            await self.app(scope, receive, send)
