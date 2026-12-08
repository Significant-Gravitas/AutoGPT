"""Hand one compaction's re-sent context to its hook callbacks, a part each.

The CLI starts every ``SessionStart`` callback of a matcher at the same time
and joins their ``additionalContext`` in the order the answers come back,
not the order the callbacks were registered.  So the callbacks cannot count
on which of them runs first, and the order the model reads the parts in is
the order the callbacks return.  ``after_compaction_cli_test.py`` checks
this against the pinned CLI.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from time import monotonic
from typing import cast

from claude_agent_sdk.types import (
    HookCallback,
    HookContext,
    HookInput,
    HookMatcher,
    SyncHookJSONOutput,
)

from .after_compaction import AFTER_COMPACTION_MAX_PARTS

logger = logging.getLogger(__name__)

# How long a part waits for the part before it to answer.  They all wake on
# the same rebuild, so this runs out only when the CLI never called that
# callback or the event loop stalls for that long; the part then goes out
# of order rather than not at all.
_ORDER_WAIT_S = 2.0
# The CLI waits on these callbacks before it carries on after the summary, so
# they are bounded; a timeout only costs the re-sent context, never the turn.
_HOOK_TIMEOUT_S = 30.0
# How much of a sub-agent's id and type the log keeps.
_LOGGED_ID_CHARS = 100


def after_compaction_matcher(
    context_after_compaction: Callable[[], Awaitable[list[str]]],
    user_id: str | None,
) -> HookMatcher:
    """The ``SessionStart`` (``compact``) callbacks that hand the model back
    what the compaction summary dropped, one callback per part: the CLI caps
    each callback's context on its own (``after_compaction.py``)."""

    async def rebuild() -> list[str]:
        try:
            return await context_after_compaction()
        except Exception:
            logger.exception(
                "[SDK] Could not rebuild the context to re-send after compaction"
                " (user=%s)",
                user_id,
            )
            return []

    handout = AfterCompactionHandout(rebuild, order_wait_s=_ORDER_WAIT_S)

    def part_hook(part: int) -> HookCallback:
        async def hook(
            input_data: HookInput,
            tool_use_id: str | None,
            context: HookContext,
        ) -> SyncHookJSONOutput:
            """Hand the model back part of what the compaction dropped.

            The first-turn blocks (skills index, workflows, follow-ups,
            working dir, user context) live in the session's first user
            message, which compaction replaces with a summary. The CLI starts
            these callbacks together and puts their ``additionalContext``
            right after the summary in the order they answer; ``handout``
            rebuilds the context once per compaction and lets the parts
            answer in order.

            A sub-agent's compaction (``agent_id`` set) gets nothing back:
            these blocks are the chat's, not the sub-agent's.
            """
            _ = context, tool_use_id
            if input_data.get("source") != "compact":
                return cast(SyncHookJSONOutput, {})
            agent_id = input_data.get("agent_id")
            if agent_id:
                if part == 0:
                    # ``%r`` escapes control and invisible characters.
                    logger.info(
                        "[SDK] Not re-sending context after a sub-agent's"
                        " compaction: agent_id=%r, type=%r, user=%s",
                        str(agent_id)[:_LOGGED_ID_CHARS],
                        str(input_data.get("agent_type", "?"))[:_LOGGED_ID_CHARS],
                        user_id,
                    )
                return cast(SyncHookJSONOutput, {})
            text = await handout.part(part)
            if not text:
                return cast(SyncHookJSONOutput, {})
            return cast(
                SyncHookJSONOutput,
                {
                    "hookSpecificOutput": {
                        "hookEventName": "SessionStart",
                        "additionalContext": text,
                    }
                },
            )

        return hook

    return HookMatcher(
        matcher="compact",
        hooks=[part_hook(part) for part in range(AFTER_COMPACTION_MAX_PARTS)],
        timeout=_HOOK_TIMEOUT_S,
    )


class AfterCompactionHandout:
    """Gives each of a compaction's callbacks its part of one rebuild.

    A compaction calls every callback once.  Whichever arrives first starts
    the rebuild and the rest share it; a callback that arrives again belongs
    to the next compaction and starts a new one.  Part ``n`` answers only
    after part ``n - 1`` has, which keeps the parts in order for the model.
    A rebuild no callback waits on any more (the turn was stopped, or the
    CLI's hook timeout cancelled the callbacks) is cancelled rather than left
    running.
    """

    def __init__(
        self,
        rebuild: Callable[[], Awaitable[list[str]]],
        *,
        max_parts: int = AFTER_COMPACTION_MAX_PARTS,
        order_wait_s: float = _ORDER_WAIT_S,
    ) -> None:
        self._rebuild = rebuild
        self._max_parts = max_parts
        self._order_wait_s = order_wait_s
        self._round: _Round | None = None

    async def part(self, index: int) -> str:
        """Part ``index`` of this compaction's context; ``""`` when the
        rebuild has fewer parts."""
        current = self._join(index)
        current.waiting += 1
        try:
            # Shielded: the CLI cancelling one callback must not cancel the
            # rebuild the others are waiting on.
            parts = await asyncio.shield(current.parts)
            if index > 0:
                await self._wait_for(current.answered[index - 1], index)
            return parts[index] if index < len(parts) else ""
        finally:
            current.waiting -= 1
            if not current.waiting and not current.parts.done():
                # Every callback of this compaction is gone (the turn was
                # stopped), so nothing will read the rebuild: stop it. The
                # task only reports cancelled once it has run again, so drop
                # the round now; a callback that comes later starts afresh.
                current.parts.cancel()
                # A hook timeout (the CLI cancels the callbacks) or a stopped
                # turn shows up only here.
                logger.warning(
                    "[SDK] Re-sent context: rebuild abandoned after %.1fs, with"
                    " no callback of its compaction left waiting (the CLI's"
                    " hook timeout, or a stopped turn)",
                    monotonic() - current.started,
                )
                if self._round is current:
                    self._round = None
            # Set right before returning: the SDK takes its write lock for
            # this answer without yielding first, so the next part, which
            # wakes after that, queues its own answer behind this one.
            current.answered[index].set()

    def _join(self, index: int) -> "_Round":
        current = self._round
        if current is None or index in current.joined:
            current = _Round(
                asyncio.ensure_future(self._rebuild()),
                [asyncio.Event() for _ in range(self._max_parts)],
            )
            self._round = current
        current.joined.add(index)
        return current

    async def _wait_for(self, answered: asyncio.Event, index: int) -> None:
        try:
            await asyncio.wait_for(answered.wait(), self._order_wait_s)
        except asyncio.TimeoutError:
            logger.warning(
                "[SDK] Re-sent context part %d went out without part %d: the CLI"
                " did not call that callback within %.1fs",
                index,
                index - 1,
                self._order_wait_s,
            )


class _Round:
    """One compaction's rebuild and which of its parts have gone out."""

    def __init__(
        self, parts: asyncio.Future[list[str]], answered: list[asyncio.Event]
    ) -> None:
        self.parts = parts
        self.answered = answered
        self.joined: set[int] = set()
        # Callbacks still waiting on ``parts``.
        self.waiting = 0
        self.started = monotonic()
