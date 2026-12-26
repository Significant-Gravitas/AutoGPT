"""Keep a turn's final write and its post-save signal together."""

import logging
from collections.abc import Awaitable, Callable

from backend.util.background import spawn_background_task

logger = logging.getLogger(__name__)

TurnSaved = Callable[[], Awaitable[None]]


class TurnSaveTracker:
    """Only the last SDK continuation can confirm the entire turn."""

    def __init__(self, notify: TurnSaved) -> None:
        self._notify = notify
        self._saved = False
        self._next: TurnSaveTracker | None = None

    def continuation(self) -> "TurnSaveTracker":
        self._next = TurnSaveTracker(self._notify)
        return self._next

    @property
    def saved(self) -> bool:
        return self._next.saved if self._next is not None else self._saved

    def record_save(self) -> None:
        self._saved = True

    async def __call__(self) -> None:
        self.record_save()
        if self._next is None:
            await self._notify()


async def save_final_turn(
    write: Awaitable[object],
    on_turn_saved: TurnSaved | None,
    *,
    backfill: Callable[[], Awaitable[None]] | None = None,
) -> None:
    # Keep the database write in the caller's cancellation scope. In
    # particular a cancelled baseline save must not outlive a later turn.
    await write
    try:
        if backfill is not None:
            await backfill()
    finally:
        # A cancelled repair must not hide the append that already committed.
        # Do not hold up the cache write on a slow notification.
        if isinstance(on_turn_saved, TurnSaveTracker):
            # Completion can snapshot the flag before another task runs.
            on_turn_saved.record_save()
        if on_turn_saved is not None:
            spawn_background_task(_notify(on_turn_saved), name="notify-saved-turn")


async def _notify(on_turn_saved: TurnSaved) -> None:
    try:
        await on_turn_saved()
    except Exception:
        logger.warning("Failed to notify readers of a saved turn", exc_info=True)
