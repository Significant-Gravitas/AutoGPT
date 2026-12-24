from time import monotonic

from backend.util.settings import Settings

settings = Settings()

# Kept for looking for payments the balance doesn't show, and for the charge:
# a few Stripe calls each, which answer in a second or two.
_SETTLE_SECONDS = 6
_CHARGE_SECONDS = 8


class SaveTime:
    """How long one auto top-up save has, from when it came in: waiting for
    another save, finding earlier payments and charging all fit in
    `auto_top_up_save_seconds` together, whichever of them is slow."""

    def __init__(self) -> None:
        total = settings.config.auto_top_up_save_seconds
        self.ends_at = monotonic() + total
        self.lock_wait_seconds = total - _SETTLE_SECONDS - _CHARGE_SECONDS

    @property
    def settle_by(self) -> float:
        """Leaves the charge its time."""
        return self.ends_at - _CHARGE_SECONDS

    def can_charge(self) -> bool:
        return monotonic() < self.settle_by
