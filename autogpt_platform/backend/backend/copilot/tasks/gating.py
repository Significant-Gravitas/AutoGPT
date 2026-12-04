"""The one switch for tasks and the new Home.

Tasks are on for a user when the ``expert-tasks`` flag is on for them
(``FORCE_FLAG_EXPERT_TASKS=true`` turns it on locally), or when their stored
``expert-tasks-test`` arm is "on". Every task hook asks here first and returns
before any task query when the answer is no, so with tasks off the product is
what it was. An answer is kept for a minute per user; any failure reads as off.

The arm is read only while PostHog may define the test group's flag: with no
such flag, or no PostHog key at all, nobody can be enrolled, so no query is
spent, and deleting the flag ends the test group. A read that takes longer than a second and a half reads as
off and is asked again next time, so a slow database never holds a turn.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import TypeVar

from backend.data.db_accessors import experiments_db
from backend.data.experiments import EXPERT_TASKS_ON_ARM, Experiment
from backend.util.cache import cached
from backend.util.feature_flag import (
    Flag,
    defined_flag_keys,
    flags_configured,
    is_feature_enabled,
    is_forced_on,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")

_KEEP_ANSWER_SECONDS = 60
# The arm read rides on turns and page loads: past this it reads as off.
_ARM_READ_TIMEOUT_S = 1.5


async def tasks_enabled(user_id: str | None) -> bool:
    """Whether tasks are on for this user. Never raises: an error reads as off."""
    if not user_id:
        return False
    try:
        return await _read_tasks_enabled(user_id) is True
    except Exception:
        logger.warning("Could not tell whether tasks are on; off", exc_info=True)
        return False


async def run_task_hook(
    user_id: str | None, hook: Callable[[], Awaitable[T]], *, default: T
) -> T:
    """Run a task hook only when tasks are on for the user, else *default*.

    The hook starts only after the switch says yes, so with tasks off nothing
    about tasks is read or written. A hook that fails answers *default* and is
    logged: a task hook never breaks the turn or request it rides on.
    """
    if not await tasks_enabled(user_id):
        return default
    try:
        return await hook()
    except Exception:
        logger.exception("A task hook failed; carrying on without it")
        return default


async def on_tasks_test_arm(user_id: str | None) -> bool:
    """Whether the user's stored ``expert-tasks-test`` arm is "on", without
    reading the flag. Never raises: an error reads as off."""
    if not user_id:
        return False
    try:
        return await _read_on_arm(user_id) is True
    except Exception:
        logger.warning("Could not read the tasks test arm; off", exc_info=True)
        return False


def tasks_may_be_on() -> bool:
    """Whether tasks can be on for anyone at all: the flag forced on here, or
    either flag possibly defined in PostHog. With no PostHog key neither can
    be, as on a self-hosted or local stack. A job over every account asks
    this first and, on False, spends no query. Never raises: with a key, an
    error or definitions not loaded yet read as "may be on", so a job never
    skips work it owes."""
    if is_forced_on(Flag.EXPERT_TASKS):
        return True
    return _flag_may_exist(Flag.EXPERT_TASKS.value) or _test_flag_may_exist()


def clear_tasks_enabled_cache() -> None:
    """Forget every kept answer, so the next read asks again."""
    _read_tasks_enabled.cache_clear()
    _read_on_arm.cache_clear()


# None is never kept: the arm could not be read, so the next call asks again.
@cached(maxsize=10_000, ttl_seconds=_KEEP_ANSWER_SECONDS, cache_none=False)
async def _read_tasks_enabled(user_id: str) -> bool | None:
    if await is_feature_enabled(Flag.EXPERT_TASKS, user_id, default=False):
        return True
    return await _read_on_arm(user_id)


# The limit is inside the kept read, so a caller giving up never cancels a read
# another caller shares.
@cached(maxsize=10_000, ttl_seconds=_KEEP_ANSWER_SECONDS, cache_none=False)
async def _read_on_arm(user_id: str) -> bool | None:
    if not _test_flag_may_exist():
        return False
    try:
        async with asyncio.timeout(_ARM_READ_TIMEOUT_S):
            assignment = await experiments_db().get_experiment_assignment(
                user_id, Experiment.EXPERT_TASKS
            )
    except TimeoutError:
        logger.warning(
            f"The tasks test arm took over {_ARM_READ_TIMEOUT_S}s to read; off"
        )
        return None
    except Exception:
        logger.warning("Could not read the tasks test arm; off", exc_info=True)
        return None
    return assignment is not None and assignment.variant == EXPERT_TASKS_ON_ARM


def _test_flag_may_exist() -> bool:
    """False only when PostHog's loaded definitions hold no test-group flag."""
    return _flag_may_exist(Experiment.EXPERT_TASKS.value)


def _flag_may_exist(key: str) -> bool:
    """False when PostHog has no key, or its loaded definitions hold no flag
    *key*."""
    try:
        if not flags_configured():
            return False
        defined = defined_flag_keys()
    except Exception:
        logger.warning("Could not list the defined flags", exc_info=True)
        return True
    return defined is None or key in defined
