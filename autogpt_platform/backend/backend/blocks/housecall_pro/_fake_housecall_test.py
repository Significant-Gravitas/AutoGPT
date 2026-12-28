"""A stand-in for one company's Housecall Pro API that the other test files
share. Replies follow the shapes in the API reference."""

from collections.abc import Iterator
from contextlib import contextmanager
from inspect import iscoroutinefunction
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

from pydantic_core import to_jsonable_python

from backend.blocks._base import Block
from backend.blocks.housecall_pro._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
)
from backend.data.execution import ExecutionContext
from backend.util import json

COMPANY = "GET /company"
CUSTOMERS = "GET /customers"
ADD_CUSTOMER = "POST /customers"
ADD_ADDRESS = "POST /customers/cus_1/addresses"
JOBS = "GET /jobs"
ADD_JOB = "POST /jobs"
JOB = "GET /jobs/job_1"
VISITS = "GET /jobs/job_1/appointments"
ADD_VISIT = "POST /jobs/job_1/appointments"
MOVE_VISIT = "PUT /jobs/job_1/appointments/appt_1"
ESTIMATES = "GET /estimates"
INVOICES = "GET /invoices"
ADD_LEAD = "POST /leads"

ADDRESS = {
    "id": "adr_1",
    "type": "service",
    "street": "123 Main Street",
    "street_line_2": None,
    "city": "Tulsa",
    "state": "OK",
    "zip": "74103",
    "country": "US",
}
CUSTOMER = {
    "id": "cus_1",
    "first_name": "Sam",
    "last_name": "Patel",
    "email": "sam@example.com",
    "mobile_number": "9185550100",
    "home_number": None,
    "work_number": None,
    "company": None,
    "notifications_enabled": True,
    "addresses": [ADDRESS],
}
SCHEDULE = {
    "scheduled_start": "2026-03-23T14:00:00Z",
    "scheduled_end": "2026-03-23T16:00:00Z",
    "time_zone": "America/Chicago",
    "scheduled_start_local": "2026-03-23T09:00:00-05:00",
    "scheduled_end_local": "2026-03-23T11:00:00-05:00",
    "arrival_window": 60,
}
UNSCHEDULED: dict[str, Any] = {key: None for key in SCHEDULE}


def job(**fields: Any) -> dict[str, Any]:
    return {
        "id": "job_1",
        "invoice_number": "1042",
        "description": "Water heater repair",
        "customer": CUSTOMER,
        "address": ADDRESS,
        "work_status": "scheduled",
        "schedule": SCHEDULE,
        "total_amount": 18005,
        "outstanding_balance": 8005,
        "assigned_employees": [
            {"id": "pro_1", "first_name": "Linda", "last_name": "Park"}
        ],
        **fields,
    }


def appointment(id: str = "appt_1", **fields: Any) -> dict[str, Any]:
    return {
        "id": id,
        "start_time": "2026-03-23T14:00:00Z",
        "end_time": "2026-03-23T16:00:00Z",
        "anytime": False,
        "arrival_window_minutes": 60,
        "dispatched_employees_ids": ["pro_1", "pro_2"],
        **fields,
    }


def listing(name: str, *rows: Any, pages: int = 1, total: int | None = None) -> dict:
    return {
        "page": 1,
        "page_size": 50,
        "total_pages": pages,
        "total_items": len(rows) if total is None else total,
        name: list(rows),
    }


def reply(
    body: object, status: int = 200, headers: dict[str, str] | None = None
) -> Mock:
    response = Mock(ok=200 <= status < 300, status=status, headers=headers or {})
    response.content = body if isinstance(body, bytes) else json.dumps(body).encode()
    return response


class FakeHousecallPro:
    """Answers each "METHOD /path" with its queued replies, in order; the last
    one repeats. The company is in Chicago and has no customers yet."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.sleep = AsyncMock()
        self._replies: dict[str, list[Any]] = {}
        self.on(COMPANY, {"id": "1", "time_zone": "America/Chicago"})
        self.on(CUSTOMERS, listing("customers"))

    def on(self, route: str, *replies: Any) -> None:
        self._replies[route] = list(replies)

    def sent(self, route: str) -> list[dict[str, Any]]:
        return [call for name, call in self.calls if name == route]

    def params(self, route: str) -> dict[str, Any]:
        return self.sent(route)[-1]["params"]

    def body(self, route: str) -> dict[str, Any]:
        (call,) = self.sent(route)
        return call["json"]

    def changes(self) -> list[str]:
        return [name for name, _ in self.calls if not name.startswith("GET ")]

    async def request(self, method: str, url: str, **kwargs: Any) -> Mock:
        host, _, path = url.partition(".com/")
        assert host == "https://api.housecallpro"
        route = f"{method} /{path}"
        self.calls.append((route, kwargs))
        assert route in self._replies, f"unexpected call: {route}"
        queue = self._replies[route]
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(answer, Exception):
            raise answer
        if iscoroutinefunction(answer):
            answer = await answer(kwargs["params"])
        return answer if isinstance(answer, Mock) else reply(answer)


@contextmanager
def fake_housecall_pro() -> Iterator[FakeHousecallPro]:
    fake = FakeHousecallPro()
    client = Mock(return_value=Mock(request=fake.request))
    with (
        patch("backend.blocks.housecall_pro._api.Requests", client),
        patch("backend.blocks.housecall_pro._api.sleep", fake.sleep),
    ):
        yield fake
        # Only one try: a second one could make the same change twice.
        one_try = {"raise_for_status": False, "retry_max_attempts": 1}
        assert all(call.kwargs == one_try for call in client.call_args_list)


async def run(block: Block, **inputs: Any) -> dict[str, Any]:
    """The block's outputs as JSON, by way of `execute`, which checks its inputs."""
    return {
        name: to_jsonable_python(value)
        async for name, value in block.execute(
            {"credentials": TEST_CREDENTIALS_INPUT, **inputs},
            credentials=TEST_CREDENTIALS,
            execution_context=ExecutionContext(),
        )
    }
