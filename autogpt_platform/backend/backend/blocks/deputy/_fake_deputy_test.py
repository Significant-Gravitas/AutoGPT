"""A stand-in for one Deputy account's API that the other test files share."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, Mock, patch

from pydantic_core import to_jsonable_python

from backend.blocks._base import Block
from backend.blocks.deputy._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT
from backend.data.execution import ExecutionContext
from backend.util import json

COMPANIES = "POST /v1/resource/Company/QUERY"
AREAS = "POST /v1/resource/OperationalUnit/QUERY"
EMPLOYEES = "POST /v1/resource/Employee/QUERY"
SHIFTS = "POST /v1/resource/Roster/QUERY"
TIMESHEETS = "POST /v1/resource/Timesheet/QUERY"
LEAVE = "POST /v1/resource/Leave/QUERY"
CREATE = "POST /management/v2/shifts"
PUBLISH = "POST /management/v2/shifts:publish"

MAIN_STREET = {"Id": 1, "CompanyName": "Main Street", "Active": True}
HARBOUR = {"Id": 2, "CompanyName": "Harbour", "Active": True}
KITCHEN = {
    "Id": 11,
    "Company": 1,
    "OperationalUnitName": "Kitchen",
    "Active": True,
    "DailyRosterBudget": 987.5,
}
COUNTER = {**KITCHEN, "Id": 12, "OperationalUnitName": "Counter"}
HARBOUR_KITCHEN = {**KITCHEN, "Id": 21, "Company": 2}
LINDA = {
    "Id": 2,
    "DisplayName": "Linda Park",
    "Active": True,
    "Company": 1,
    "DateOfBirth": "1990-01-01T00:00:00-06:00",
    "CompanyObject": MAIN_STREET,
}
RELATED = {
    "EmployeeInfo": {"Id": 2, "DisplayName": "Linda Park", "Photo": "https://x/p.jpg"},
    "OperationalUnitInfo": {
        "Id": 11,
        "OperationalUnitName": "Kitchen",
        "Company": 1,
        "CompanyName": "Main Street",
    },
    "SwapManageByInfo": [],
}


def shift(id: int = 714, **fields: Any) -> dict[str, Any]:
    return {
        "Id": id,
        "Date": "2026-11-16T00:00:00-06:00",
        "StartTime": 1794841200,
        "EndTime": 1794870000,
        "StartTimeLocalized": "2026-11-16T09:00:00-06:00",
        "EndTimeLocalized": "2026-11-16T17:00:00-06:00",
        "TotalTime": 7.5,
        "Cost": 220,
        "OnCost": 231,
        "OperationalUnit": 11,
        "Employee": 2,
        "Comment": None,
        "Published": False,
        "Open": False,
        "_DPMetaData": RELATED,
        **fields,
    }


def reply(body: object, status: int = 200) -> Mock:
    response = Mock(ok=200 <= status < 300, status=status)
    response.content = body if isinstance(body, bytes) else json.dumps(body).encode()
    return response


def refusal(message: str, status: int = 400, *reasons: str) -> Mock:
    violations = [{"field": "SHIFT_VALIDATION", "description": r} for r in reasons]
    details = [{"type": "BAD_REQUEST", "badRequest": {"fieldViolations": violations}}]
    error = {"code": status, "message": message, "details": details}
    return reply({"success": False, "error": error}, status)


class FakeDeputy:
    """Answers each "METHOD /path" with its queued replies, in order; the last
    one repeats. Locations, areas and one employee are there from the start."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.sleep = AsyncMock()
        self._replies: dict[str, list[Any]] = {}
        self.on(COMPANIES, [HARBOUR, MAIN_STREET])
        self.on(AREAS, [COUNTER, KITCHEN, HARBOUR_KITCHEN])
        self.on(EMPLOYEES, [LINDA])
        self.on("GET /v1/time/1", {"timezone": "America/Chicago"})

    def on(self, route: str, *replies: Any) -> None:
        self._replies[route] = list(replies)

    def sent(self, route: str) -> list[dict[str, Any]]:
        return [call for name, call in self.calls if name == route]

    def searched(self, route: str) -> list[tuple[str, str, Any]]:
        """What the last query of a resource was limited to."""
        clauses = self.sent(route)[-1]["json"].get("search", {}).values()
        return [(clause["field"], clause["type"], clause["data"]) for clause in clauses]

    async def request(self, method: str, url: str, **kwargs: Any) -> Mock:
        host, _, path = url.partition("/api/")
        assert host == "https://mock-cafe.na.deputy.com"
        route = f"{method} /{path}"
        self.calls.append((route, kwargs))
        assert route in self._replies, f"unexpected call: {route}"
        queue = self._replies[route]
        answer = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(answer, Exception):
            raise answer
        return answer if isinstance(answer, Mock) else reply(answer)


@contextmanager
def fake_deputy() -> Iterator[FakeDeputy]:
    fake = FakeDeputy()
    client = Mock(return_value=Mock(request=fake.request))
    with (
        patch("backend.blocks.deputy._api.Requests", client),
        patch("backend.blocks.deputy._api.sleep", fake.sleep),
        patch("backend.blocks.deputy.publish_shifts.sleep", fake.sleep),
    ):
        yield fake


async def run(block: Block, **inputs: Any) -> dict[str, Any]:
    """The block's outputs as JSON, by way of `execute`, which checks its inputs."""
    return {
        name: to_jsonable_python(value)
        async for name, value in block.execute(
            {"credentials": TEST_CREDENTIALS_INPUT, **inputs},
            credentials=TEST_CREDENTIALS,
            node_exec_id="run-1",
            execution_context=ExecutionContext(),
        )
    }
