from starlette.types import ASGIApp, Receive, Scope, Send

from backend.data.request_scopes import request_scope_record


class RequestScopesMiddleware:
    """Each request keeps a record of the scopes its context verified
    (`backend.data.request_scopes`), which `get_rollout_request_context`
    fills; an External API request has no such context, so its record stays
    empty. The record ends with the request, a streaming response included, so
    nothing verified is carried into another one."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        with request_scope_record():
            await self.app(scope, receive, send)
