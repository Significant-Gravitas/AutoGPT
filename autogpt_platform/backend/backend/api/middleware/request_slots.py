from starlette.types import ASGIApp, Receive, Scope, Send

from backend.data.request_slots import bounded_slot_waits


class BoundedSlotWaitMiddleware:
    """A request to the REST or External API waits for a request-transaction
    slot only so long, then is refused with 503 and ``Retry-After``
    (`backend.data.request_slots`). It hasn't acted yet, so it can be asked to
    retry. Work outside a request keeps waiting: nothing would retry it."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        with bounded_slot_waits():
            await self.app(scope, receive, send)
