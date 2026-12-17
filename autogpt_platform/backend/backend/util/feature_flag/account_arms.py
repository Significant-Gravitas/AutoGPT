"""Flags a test account turns on for itself, on a stack with no PostHog.

With no PostHog key every flag is off for everyone, and ``FORCE_FLAG_<NAME>``
turns one on for every account at once. A test stack where most tests must
see today's product and a few must see a flag (the journeys stack) lists those
flags in ``TEST_ACCOUNT_FLAGS``: a listed flag is on for an account whose
stored ``<flag>-test`` experiment arm (``ExperimentAssignment``) is "on", so a
test turns a flag on for its own account by writing that row.

The list is read only while PostHog is not configured, so it can never act
where PostHog serves the flags. ``expert-tasks-test`` is also the tasks test
group's arm, which ``copilot.tasks.gating`` reads the same way on such a stack.

A read has the tasks arm read's limits: past a second and a half it reads as
off and is asked again next time, and an answer is kept a minute per account.
"""

import asyncio
import logging

from backend.util.cache import cached
from backend.util.settings import Settings

from . import posthog

logger = logging.getLogger(__name__)
settings = Settings()

ON_ARM = "on"
ARM_READ_TIMEOUT_S = 1.5
_KEEP_ANSWER_SECONDS = 60


def arm_key(flag_key: str) -> str:
    """The experiment key of the arm that turns *flag_key* on."""
    return f"{flag_key}-test"


def arm_may_turn_on(flag_key: str) -> bool:
    """Whether an account's stored arm may turn *flag_key* on here: the flag
    is listed in ``TEST_ACCOUNT_FLAGS`` and PostHog is not configured."""
    return flag_key in settings.config.test_account_flags and not (
        posthog.is_configured()
    )


async def turned_on_by_arm(flag_key: str, user_id: str) -> bool:
    """Whether this account turned *flag_key* on with its stored arm. Never
    raises: an arm that cannot be read in time reads as off."""
    if not arm_may_turn_on(flag_key):
        return False
    return await _read_arm(flag_key, user_id) is True


def clear_cache() -> None:
    """Forget every kept answer, so the next read asks again."""
    _read_arm.cache_clear()


# None could not be read in time, so it is not kept and the next call asks again.
@cached(maxsize=10_000, ttl_seconds=_KEEP_ANSWER_SECONDS, cache_none=False)
async def _read_arm(flag_key: str, user_id: str) -> bool | None:
    # Local import: the data layer reads flags, so this module cannot import it.
    from backend.data.db_accessors import experiments_db

    try:
        async with asyncio.timeout(ARM_READ_TIMEOUT_S):
            arm = await experiments_db().get_stored_arm(user_id, arm_key(flag_key))
    except TimeoutError:
        logger.warning(
            f"The {flag_key} test arm took over {ARM_READ_TIMEOUT_S}s to read; off"
        )
        return None
    except Exception:
        logger.warning(f"Could not read the {flag_key} test arm; off", exc_info=True)
        return None
    return arm == ON_ARM
