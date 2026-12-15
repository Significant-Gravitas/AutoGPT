"""The owner's time zone, which their times are read, shown and counted in."""

from backend.data.user import get_user_by_id
from backend.util.timezone_utils import get_user_timezone_or_utc


async def owner_zone(user_id: str) -> str:
    """The owner's time zone; UTC while theirs is unset or unknown."""
    return get_user_timezone_or_utc((await get_user_by_id(user_id)).timezone)
