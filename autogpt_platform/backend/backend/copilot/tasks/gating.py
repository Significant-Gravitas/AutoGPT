"""The one switch for tasks and the new Home.

Tasks are on for a user when the ``expert-tasks`` flag is on for them
(``FORCE_FLAG_EXPERT_TASKS=true`` turns it on locally), or when their stored
``expert-tasks-test`` arm is "on". Every task hook asks here first and returns
before any task query when the answer is no, so with tasks off the product is
what it was. An answer is kept for a minute per user; any failure reads as off.

The first time anything asks for an account whose flag is off, the account
is put in the test group (``experiments.assign``: PostHog's bucket for it,
stored for good; its release conditions say who may be bucketed), the way
backend-decided experiments assign at their decision point. An account the
flag already turns on is never bucketed. The arm is read only while PostHog
may define the test group's flag: with no such flag, or no PostHog key at
all, nobody can be enrolled, so no query is spent, and deleting the flag ends
the test group. A test stack with no PostHog key that lists ``expert-tasks``
in ``TEST_ACCOUNT_FLAGS`` (``util/feature_flag/account_arms.py``) reads a
stored arm too, and enrols nobody: a test turns tasks on for its own account
by storing "on". A read that takes longer than a second and a half reads as
off and is asked again next time, so a slow database never holds a turn.

``tasks_group`` says which way tasks are on for an account, for analytics:
every task event is sent only for an account in a group, and names it.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Literal, TypeVar

from backend.data.db_accessors import experiments_db
from backend.data.experiments import (
    EXPERT_TASKS_ON_ARM,
    Experiment,
    ExperimentAssignment,
)
from backend.util.cache import cached
from backend.util.feature_flag import (
    Flag,
    defined_flag_keys,
    flags_configured,
    is_feature_enabled,
    is_forced_on,
)
from backend.util.feature_flag.account_arms import arm_may_turn_on

logger = logging.getLogger(__name__)

T = TypeVar("T")

# How tasks are on for an account: its stored test arm is "on", or the flag.
TasksGroup = Literal["on", "flag"]
_GROUPS: tuple[TasksGroup, ...] = ("on", "flag")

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


async def tasks_group(user_id: str | None) -> TasksGroup | None:
    """How tasks are on for this user: "on" when their stored
    ``expert-tasks-test`` arm is "on" (also when the flag is on for them too:
    an account enrolled before the flag reached it is still in the test),
    "flag" when only the flag turns them on, None when tasks are off. For an
    account the flag leaves off, the first read enrols it, as
    ``tasks_enabled`` does. Never raises: an error reads as None, so nothing
    is sent."""
    if not user_id:
        return None
    try:
        group = await _read_group(user_id)
    except Exception:
        logger.warning("Could not tell the tasks group; none", exc_info=True)
        return None
    return next((g for g in _GROUPS if g == group), None)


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
    """Whether the user's ``expert-tasks-test`` arm is "on", enrolling them on
    the first read (``experiments.assign`` stores PostHog's arm for good),
    without reading the flag. Ask only for an account the flag leaves off: an
    account the flag turns on must never be bucketed. Never raises: an error
    reads as off."""
    if not user_id:
        return False
    try:
        return await _read_on_arm(user_id) is True
    except Exception:
        logger.warning("Could not read the tasks test arm; off", exc_info=True)
        return False


def tasks_may_be_on() -> bool:
    """Whether tasks can be on for anyone at all: the flag forced on here,
    either flag possibly defined in PostHog, or a test account's stored arm
    on a test stack. With no PostHog key neither flag can be, as on a
    self-hosted or local stack. A job over every account asks this first
    and, on False, spends no query. Never raises: with a key, an error or
    definitions not loaded yet read as "may be on", so a job never skips
    work it owes."""
    if is_forced_on(Flag.EXPERT_TASKS):
        return True
    return _flag_may_exist(Flag.EXPERT_TASKS.value) or _test_flag_may_exist()


def clear_tasks_enabled_cache() -> None:
    """Forget every kept answer, so the next read asks again."""
    _read_tasks_enabled.cache_clear()
    _read_on_arm.cache_clear()
    _read_group.cache_clear()


# None is never kept: the arm could not be read, so the next call asks again.
@cached(maxsize=10_000, ttl_seconds=_KEEP_ANSWER_SECONDS, cache_none=False)
async def _read_tasks_enabled(user_id: str) -> bool | None:
    if await _flag_on(user_id):
        return True
    return await _read_on_arm(user_id)


# "off" is kept; None could not be read, so the next call asks again.
@cached(maxsize=10_000, ttl_seconds=_KEEP_ANSWER_SECONDS, cache_none=False)
async def _read_group(user_id: str) -> TasksGroup | Literal["off"] | None:
    if await _flag_on(user_id):
        # Read only: an account the flag turns on is never enrolled.
        return "on" if await _stored_on_arm(user_id) else "flag"
    on = await _read_on_arm(user_id)
    if on is None:
        return None
    return "on" if on else "off"


# The limit is inside the kept read, so a caller giving up never cancels a read
# another caller shares.
@cached(maxsize=10_000, ttl_seconds=_KEEP_ANSWER_SECONDS, cache_none=False)
async def _read_on_arm(user_id: str) -> bool | None:
    """Whether the user's arm is "on", enrolling them on the first read."""
    if not _test_flag_may_exist():
        return False
    store = experiments_db()
    # With no PostHog key nobody can be enrolled: a test account's arm is read.
    read = store.assign if flags_configured() else store.get_experiment_assignment
    return await _arm_is_on(read, user_id)


async def _stored_on_arm(user_id: str) -> bool:
    """Whether a stored arm is "on", never enrolling; False on any failure."""
    if not _test_flag_may_exist():
        return False
    read = experiments_db().get_experiment_assignment
    return await _arm_is_on(read, user_id) is True


async def _arm_is_on(
    read: Callable[[str, Experiment], Awaitable[ExperimentAssignment | None]],
    user_id: str,
) -> bool | None:
    try:
        async with asyncio.timeout(_ARM_READ_TIMEOUT_S):
            assignment = await read(user_id, Experiment.EXPERT_TASKS)
    except TimeoutError:
        logger.warning(
            f"The tasks test arm took over {_ARM_READ_TIMEOUT_S}s to read; off"
        )
        return None
    except Exception:
        logger.warning("Could not read the tasks test arm; off", exc_info=True)
        return None
    return assignment is not None and assignment.variant == EXPERT_TASKS_ON_ARM


async def _flag_on(user_id: str) -> bool:
    """The ``expert-tasks`` flag for *user_id*. While PostHog's loaded
    definitions show the flag does not exist, it is off with no read: a flag
    the definitions lack is asked of PostHog's server, which would put a
    round trip on a turn every few minutes in each process until someone
    creates the flag."""
    if not is_forced_on(Flag.EXPERT_TASKS) and _flag_known_absent(
        Flag.EXPERT_TASKS.value
    ):
        return False
    return await is_feature_enabled(Flag.EXPERT_TASKS, user_id, default=False)


def _flag_known_absent(key: str) -> bool:
    """True only when PostHog has a key and its loaded definitions hold no
    flag *key*. Without a key, before the definitions load, or on any error
    it is False, so the flag is read as before."""
    try:
        if not flags_configured():
            return False
        defined = defined_flag_keys()
    except Exception:
        logger.warning("Could not list the defined flags", exc_info=True)
        return False
    return defined is not None and key not in defined


def _test_flag_may_exist() -> bool:
    """Whether an arm may be stored: PostHog's loaded definitions may hold the
    test group's flag, or, on a stack with no PostHog key, test accounts may
    turn tasks on for themselves (``TEST_ACCOUNT_FLAGS``)."""
    if arm_may_turn_on(Flag.EXPERT_TASKS.value):
        return True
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
