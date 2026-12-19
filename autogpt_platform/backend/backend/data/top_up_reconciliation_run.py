"""How a run of `reconcile_paid_top_ups` keeps to its time budget, and where
the next run starts when one ran out of it.

The budget is checked before every customer after the run's first, every page
of a customer's payments after its first, and every candidate but the run's
very first, so a run always does some work, even on a budget of 0. A run cut
short records the customer the next run starts with (`save_resume_position`);
the next run takes the customers in the same order, newest first, from there,
and wraps around.

`backend.data.credit` and `backend.data.top_up_payment` may import this
module, so it imports neither.
"""

import logging
from datetime import timedelta
from time import monotonic

from pydantic import BaseModel

from backend.data.redis_client import get_redis_async

logger = logging.getLogger(__name__)

RESUME_KEY = "top_up_reconciliation:resume"


class OutOfTime(Exception):
    """The run's budget ended inside a customer's work, after *checked* of its
    candidates."""

    def __init__(self, message: str, checked: int = 0):
        super().__init__(message)
        self.checked = checked


class RunDeadline:
    """A run's time budget, from when it was made."""

    def __init__(self, budget_seconds: float):
        self._ends_at = monotonic() + budget_seconds

    def passed(self) -> bool:
        return monotonic() >= self._ends_at


class RunPosition(BaseModel):
    """A customer's place in a run's order: its newest candidate's creation
    time, as text that sorts as the time does, then its id."""

    newest: str
    user_id: str


def resumed(
    customers: list[RunPosition], position: RunPosition | None
) -> list[RunPosition]:
    """*customers*, newest first, started at *position*: at the first customer
    at or after it in that order, the ones before it moved to the end. From
    the top without a position, or when none is at or after it."""
    if position is None:
        return customers
    mark = (position.newest, position.user_id)
    start = next(
        (i for i, c in enumerate(customers) if (c.newest, c.user_id) <= mark), 0
    )
    return customers[start:] + customers[:start]


async def resume_position() -> RunPosition | None:
    """Where the previous run stopped, if it was cut short."""
    try:
        stored = await (await get_redis_async()).get(RESUME_KEY)
        return RunPosition.model_validate_json(stored) if stored else None
    except Exception:
        logger.warning("reconcile_paid_top_ups: resume position unread", exc_info=True)
        return None


async def save_resume_position(position: RunPosition, kept_for: timedelta) -> bool:
    """Whether the position was written for the next run."""
    try:
        await (await get_redis_async()).set(
            RESUME_KEY, position.model_dump_json(), ex=kept_for
        )
        return True
    except Exception:
        logger.warning("reconcile_paid_top_ups: resume position unsaved", exc_info=True)
        return False


async def clear_resume_position() -> None:
    try:
        await (await get_redis_async()).delete(RESUME_KEY)
    except Exception:
        logger.warning(
            "reconcile_paid_top_ups: resume position not cleared", exc_info=True
        )
