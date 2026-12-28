"""Runs one tool to its end, and keeps track of what it cost."""

import asyncio
from asyncio import sleep
from typing import Any
from urllib.parse import quote

from pydantic import BaseModel, Field, TypeAdapter

from backend.sdk import APIKeyCredentials

from ._api import AimlToolsError, ApiError, call

# How long AI/ML API holds the first request open before it answers "queued".
WAIT_MS = 30_000
# Ends inside the five minutes Otto gives one call, so what the run cost is
# still recorded and the person is told why there is no result.
RUN_LIMIT_SECONDS = 240
DEFAULT_POLL_MS = 2_000
MIN_POLL_MS = 500
MAX_POLL_MS = 30_000

FINAL_STATUSES = frozenset({"completed", "failed", "stopped", "timed_out"})
MAY_HAVE_CHARGED = (
    "It may still have run and charged your AI/ML API account; check your usage "
    "there before running it again."
)


class RunCost(BaseModel):
    quoted_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    actual_usd: float | None = Field(default=None, ge=0, allow_inf_nan=False)


class ToolRun(BaseModel):
    """A run as AI/ML API reports it. Its ``credits`` figure is AI/ML API's own
    unit, not AutoGPT's, so it is left out."""

    id: str = ""
    status: str
    is_error: bool | None = None
    error: ApiError | None = None
    output: Any = None
    cost: RunCost | None = None
    next_poll_hint_ms: float | None = None

    @property
    def finished(self) -> bool:
        return self.status in FINAL_STATUSES

    @property
    def succeeded(self) -> bool:
        return self.status == "completed" and not self.is_error


class ToolRunRequest(BaseModel):
    tool: str
    input: dict[str, Any]
    max_cost_usd: float
    wait_ms: int = WAIT_MS
    idempotency_key: str


class RunCharge(BaseModel):
    """What a run cost, as far as is known at any moment, so it can be recorded
    even when the run is cut off."""

    ceiling_usd: float
    quoted_usd: float | None = None
    actual_usd: float | None = None
    refused: bool = False

    def learn(self, run: ToolRun) -> None:
        if run.cost is None:
            return
        if run.cost.quoted_usd is not None:
            self.quoted_usd = run.cost.quoted_usd
        # A run still going may report 0 so far.
        if run.finished:
            self.actual_usd = run.cost.actual_usd

    @property
    def usd(self) -> float:
        if self.refused:
            return 0.0
        if self.actual_usd is not None:
            return self.actual_usd
        return self.ceiling_usd if self.quoted_usd is None else self.quoted_usd


async def run_to_end(
    credentials: APIKeyCredentials, request: ToolRunRequest, charge: RunCharge
) -> ToolRun:
    """Start the run and poll it until it ends, keeping ``charge`` up to date."""
    try:
        async with asyncio.timeout(RUN_LIMIT_SECONDS):
            run = await _start(credentials, request, charge)
            path = f"runs/{quote(run.id, safe='')}"
            while not run.finished:
                await sleep(_poll_seconds(run))
                run = await call(credentials, "GET", path, _TOOL_RUN)
                charge.learn(run)
            return run
    except TimeoutError:
        raise AimlToolsError(
            f"{request.tool} did not finish within {RUN_LIMIT_SECONDS // 60} "
            f"minutes. {MAY_HAVE_CHARGED}"
        ) from None
    except AimlToolsError as error:
        if charge.refused:
            raise
        raise AimlToolsError(f"{error} {MAY_HAVE_CHARGED}") from error


async def _start(
    credentials: APIKeyCredentials, request: ToolRunRequest, charge: RunCharge
) -> ToolRun:
    try:
        run = await call(credentials, "POST", "run", _TOOL_RUN, request.model_dump())
    except AimlToolsError as error:
        charge.refused = not error.may_have_run
        raise
    charge.learn(run)
    if not run.finished and not run.id:
        raise AimlToolsError(
            f"AI/ML API queued {request.tool} without saying how to follow it."
        )
    return run


def _poll_seconds(run: ToolRun) -> float:
    hint = run.next_poll_hint_ms or DEFAULT_POLL_MS
    return min(max(hint, MIN_POLL_MS), MAX_POLL_MS) / 1000


_TOOL_RUN = TypeAdapter(ToolRun)
