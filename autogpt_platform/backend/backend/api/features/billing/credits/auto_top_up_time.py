from collections.abc import Callable
from contextlib import AbstractContextManager
from time import monotonic

from backend.data.stripe_client import CallDeadline, stripe_calls_end_by
from backend.util.settings import Settings

settings = Settings()

# Of the whole: kept for looking for payments the balance doesn't show, and for
# the charge. Each is a few Stripe calls, which answer in a second or two; of
# the 25 s a save has, they get 6 and 8.
_SETTLE_SHARE = 0.24
_CHARGE_SHARE = 0.32
# The least time a Stripe call is started with: 3 s of the 25.
_LEAST_CALL_SHARE = 0.12


class SaveTime:
    """How long one auto top-up save has, from when it came in: waiting for
    another save, finding earlier payments and charging all fit in
    `auto_top_up_save_seconds` together, whichever of them is slow."""

    def __init__(self, clock: Callable[[], float] = monotonic) -> None:
        total = settings.config.auto_top_up_save_seconds
        self._clock = clock
        self._ends_at = clock() + total
        self._charge_from = self._ends_at - total * _CHARGE_SHARE
        self._least_call = total * _LEAST_CALL_SHARE
        self.lock_wait_seconds = total * (1 - _SETTLE_SHARE - _CHARGE_SHARE)

    def settling(self) -> AbstractContextManager[None]:
        """Stripe calls made inside leave the charge its time."""
        return self._calls_end_by(self._charge_from)

    def charging(self) -> AbstractContextManager[None]:
        return self._calls_end_by(self._ends_at)

    def can_charge(self) -> bool:
        return self._clock() < self._charge_from

    def _calls_end_by(self, ends_at: float) -> AbstractContextManager[None]:
        return stripe_calls_end_by(CallDeadline(ends_at, self._least_call, self._clock))
