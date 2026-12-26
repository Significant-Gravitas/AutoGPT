"""Keep a turn's database write and its post-save signal together."""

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


class StoppedTurnRefresh:
    """Tell readers once that a stopped turn's rows are saved, when its
    completion could not say so itself.

    The completion carries ``turn_saved`` when the save landed first. A save
    that lands after the completion read the flag sends a refresh instead,
    and the refresh only goes out once the turn is marked failed, so the
    processor asks again after it writes the completion.
    """

    def __init__(self, publish: Callable[[], Awaitable[bool]]) -> None:
        self._publish = publish
        self._reported = False
        self._sent = False
        self._held = False
        self._owed = False

    def hold(self) -> None:
        """Defer refreshes while another write to the turn is still owed.

        The executor adds its stopped marker after the engine's save. A
        refresh sent between the two lets a reader take the transcript
        without the marker, and nothing tells it to read again.
        """
        self._held = True

    async def release(self) -> None:
        """Send the refresh a save asked for while held."""
        self._held = False
        if self._owed and not self._reported:
            await self._send()

    def report(self, saved: bool) -> bool:
        """Record what the completion says, as it reads the flag."""
        self._reported = saved
        return saved

    async def on_saved(self) -> None:
        if self._reported:
            return
        if self._held:
            self._owed = True
            return
        await self._send()

    async def after_completion(self, saved: bool) -> None:
        # The save may have landed while the turn still read as running.
        if saved and not self._reported:
            await self._send()

    async def _send(self) -> None:
        # A duplicate is a harmless read hint; this only skips the obvious one.
        if not self._sent:
            self._sent = await self._publish()


async def write_then_notify(
    write: Awaitable[object],
    on_saved: TurnSaveTracker | None,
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
        if on_saved is not None:
            # Completion can snapshot the flag before another task runs.
            on_saved.record_save()
            spawn_background_task(_notify(on_saved), name="notify-saved-turn")


async def _notify(on_saved: TurnSaved) -> None:
    try:
        await on_saved()
    except Exception:
        logger.warning("Failed to notify readers of a saved turn", exc_info=True)
