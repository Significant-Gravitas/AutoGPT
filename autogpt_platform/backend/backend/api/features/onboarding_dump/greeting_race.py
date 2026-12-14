"""Which model writes the greeting: Sonnet, backed by a fast Haiku answer.

The greeting writes the plan's tasks, and the plan step waits about 30 s for
them before it settles on the role's starter tasks instead. Sonnet writes the
better copy, but a long take can keep it past that wait, and a deploy where
its call fails would give everyone the role's tasks rather than ones written
from what they said. So Sonnet goes first and the backup, which the team job
already calls the same way, joins it: at once when Sonnet fails, or alongside
it once Sonnet has run ``hedge_after`` seconds. The first full answer wins and
the other call is cancelled.
"""

import asyncio
import logging
import time
from collections.abc import Callable, Coroutine
from typing import Any

from pydantic import BaseModel

from backend.api.features.onboarding_dump.models import SuggestedPrompt

logger = logging.getLogger(__name__)


class IntroReply(BaseModel):
    """One model's answer: a greeting and its tasks, a greeting whose tasks
    were too few to use, or nothing."""

    greeting: str | None = None
    prompts: list[SuggestedPrompt] = []

    @property
    def full(self) -> bool:
        return bool(self.greeting) and bool(self.prompts)


class Attempt(BaseModel):
    model: str
    timeout: float
    # Ask for the answer without thinking first (``structured.NO_REASONING``).
    reasoning_off: bool = False


Generate = Callable[[Attempt], Coroutine[Any, Any, IntroReply]]


async def race(
    primary: Attempt,
    backup: Attempt,
    generate: Generate,
    *,
    hedge_after: float | None,
) -> IntroReply:
    """The first full reply from ``primary`` or ``backup``; failing that, the
    first reply with a greeting; failing that, an empty one.

    ``hedge_after`` None starts the backup only once the primary has come back
    without a full reply, never alongside it.

    ``generate`` should not raise; if it does, that attempt is an empty
    reply and the other still gets its turn.
    """
    started = time.monotonic()
    running = {asyncio.create_task(generate(primary)): primary}
    backup_started = False
    fallback = IntroReply()
    try:
        done, _ = await asyncio.wait(running, timeout=hedge_after)
        while True:
            # Sonnet first when both finished in the same pass: its copy is the
            # one we prefer.
            for task in sorted(done, key=lambda t: running[t] is not primary):
                attempt = running.pop(task)
                reply = _reply_of(task, attempt)
                if reply.full:
                    logger.info(
                        "Brain dump greeting from %s in %.1f s",
                        attempt.model,
                        time.monotonic() - started,
                    )
                    return reply
                if reply.greeting and not fallback.greeting:
                    fallback = reply
            if not backup_started:
                backup_started = True
                task = asyncio.create_task(generate(backup))
                running[task] = backup
            if not running:
                return fallback
            done, _ = await asyncio.wait(running, return_when=asyncio.FIRST_COMPLETED)
    finally:
        for task in running:
            task.cancel()
        # Let the losing call finish cancelling, so nothing outlives the race.
        await asyncio.gather(*running, return_exceptions=True)


def _reply_of(task: "asyncio.Task[IntroReply]", attempt: Attempt) -> IntroReply:
    """``task``'s reply, or an empty one when it raised."""
    error = task.exception()
    if error is None:
        return task.result()
    logger.warning(
        "Brain dump greeting from %s raised: %s: %s",
        attempt.model,
        type(error).__name__,
        error,
    )
    return IntroReply()
