"""What day it is where the person lives, for a judge to hold "tonight" or "on Friday"
against: nothing else in what it reads says so.
"""

import asyncio
import logging
from datetime import UTC, datetime
from zoneinfo import ZoneInfo

from backend.data.db_accessors import user_db

from .subject import Subject

logger = logging.getLogger(__name__)

# The call waits for this.
_WAIT_S = 0.5


async def day_for(user_id: str, subject: Subject | None) -> str:
    """Empty but for an outward call: every other is judged by the words as measured."""
    if subject is None or subject.told is None:
        return ""
    zone = await _zone_of(user_id)
    now = datetime.now(zone or UTC)
    day = f"Today is {now:%A}, {now.day} {now:%B} {now.year}"
    if zone is None:
        return f"{day}, in UTC. Where the user is, it can be the day before or after."
    return f"{day}, where the user is."


async def _zone_of(user_id: str) -> ZoneInfo | None:
    """None where it is not known: never set, or not read in time."""
    try:
        async with asyncio.timeout(_WAIT_S):
            user = await user_db().get_user_by_id(user_id)
        return ZoneInfo(user.timezone)
    except Exception as error:
        logger.debug("Gate knows no time zone: %s", type(error).__name__)
        return None
