"""Times and time zones for the Outlook blocks.

Graph is asked for UTC and the conversion happens here, because it only knows
some of the zones a profile can name. Interval arithmetic is done in UTC: two
times in one zone subtract by the clock on the wall, which is an hour out
across a clock change.

Zones Graph accepts: https://learn.microsoft.com/graph/api/resources/datetimetimezone
"""

from datetime import datetime, timedelta, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

UTC_TIMES = 'outlook.timezone="UTC"'

_GRAPH_ZONES = """
Pacific/Honolulu America/Anchorage America/Los_Angeles America/Phoenix
America/Chihuahua America/Denver America/Guatemala America/Chicago
America/Mexico_City America/Regina America/Bogota America/New_York
America/Indiana/Indianapolis America/Caracas America/Asuncion America/Halifax
America/Cuiaba America/La_Paz America/Santiago America/St_Johns
America/Sao_Paulo America/Argentina/Buenos_Aires America/Cayenne
America/Godthab America/Montevideo America/Bahia Atlantic/Azores
Atlantic/Cape_Verde Africa/Casablanca Europe/London Atlantic/Reykjavik
Europe/Berlin Europe/Budapest Europe/Paris Europe/Warsaw Africa/Lagos
Africa/Windhoek Europe/Bucharest Asia/Beirut Africa/Cairo Asia/Damascus
Africa/Johannesburg Europe/Istanbul Asia/Jerusalem Asia/Amman Asia/Baghdad
Europe/Kaliningrad Asia/Riyadh Africa/Nairobi Asia/Tehran Asia/Dubai Asia/Baku
Europe/Moscow Indian/Mauritius Asia/Tbilisi Asia/Yerevan Asia/Kabul
Asia/Karachi Asia/Kolkata Asia/Colombo Asia/Kathmandu Asia/Dhaka
Asia/Yekaterinburg Asia/Bangkok Asia/Novosibirsk Asia/Shanghai
Asia/Krasnoyarsk Asia/Singapore Australia/Perth Asia/Taipei Asia/Ulaanbaatar
Asia/Irkutsk Asia/Tokyo Asia/Seoul Australia/Adelaide Australia/Darwin
Australia/Brisbane Australia/Sydney Pacific/Port_Moresby Australia/Hobart
Asia/Yakutsk Pacific/Guadalcanal Asia/Vladivostok Pacific/Auckland
Pacific/Fiji Asia/Magadan Pacific/Tongatapu Pacific/Apia Pacific/Kiritimati
""".split()


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def chosen_zone(name: str, profile_zone: str) -> ZoneInfo:
    """The zone an input names, else the user's profile zone, else UTC."""
    if name.strip():
        try:
            return ZoneInfo(name.strip())
        except (ZoneInfoNotFoundError, ValueError, OSError):
            raise ValueError(
                f'"{name.strip()}" is not a time zone. Use a name such as '
                "America/New_York or Europe/London."
            ) from None
    try:
        return ZoneInfo(profile_zone or "UTC")
    except (ZoneInfoNotFoundError, ValueError, OSError):
        return ZoneInfo("UTC")


def in_zone(moment: datetime, zone: ZoneInfo) -> datetime:
    """The moment in `zone`; one without a UTC offset is already local to it."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=zone)
    return moment.astimezone(zone)


def in_utc(moment: datetime) -> datetime:
    return moment.astimezone(timezone.utc)


def after_minutes(moment: datetime, minutes: int) -> datetime:
    """That many real minutes later, whatever the clocks do in between."""
    return (in_utc(moment) + timedelta(minutes=minutes)).astimezone(moment.tzinfo)


def utc_text(moment: datetime) -> str:
    return f"{in_utc(moment):%Y-%m-%dT%H:%M:%SZ}"


def graph_time(moment: datetime, zone: ZoneInfo) -> dict[str, str]:
    """A start or end for Graph, in the user's own zone where it can be, so
    invitations show guests a familiar zone rather than UTC. A time that comes
    twice as clocks go back is sent in UTC, since Graph takes no offset that
    would say which of the two is meant."""
    name = graph_zone(zone, moment.year)
    local = moment.astimezone(ZoneInfo(name))
    if local.replace(fold=0).utcoffset() != local.replace(fold=1).utcoffset():
        name, local = "UTC", in_utc(moment)
    return {"dateTime": f"{local:%Y-%m-%dT%H:%M:%S}", "timeZone": name}


@lru_cache(maxsize=256)
def graph_zone(zone: ZoneInfo, year: int) -> str:
    """The zone's own name if Graph knows it, else one that keeps the same
    time all that year (America/New_York for America/Toronto), else UTC."""
    if zone.key in _GRAPH_ZONES:
        return zone.key
    days = [
        datetime(year, 1, 1, 12, tzinfo=timezone.utc) + timedelta(days=day)
        for day in range(365)
    ]
    offsets = [day.astimezone(zone).utcoffset() for day in days]
    for name in _GRAPH_ZONES:
        other = ZoneInfo(name)
        if all(
            day.astimezone(other).utcoffset() == offset
            for day, offset in zip(days, offsets)
        ):
            return name
    return "UTC"


def from_graph(value: str) -> datetime:
    """A time Graph sent in UTC, e.g. 2026-10-05T13:00:00.0000000."""
    return datetime.fromisoformat(value[:19]).replace(tzinfo=timezone.utc)


def local_midnight(date_text: str, zone: ZoneInfo) -> datetime:
    """The start of the day an all-day event names. Graph writes these as
    midnight on that date whatever zone it is asked for, so only the date
    means anything."""
    return datetime.fromisoformat(date_text[:10]).replace(tzinfo=zone)


def graph_window(start: datetime, end: datetime) -> tuple[datetime, datetime]:
    """The range to ask Graph for so that no event between `start` and `end`
    is missed. Graph places an all-day event on its date in UTC, hours away
    from that day where the user is, so the range is stretched to reach the
    all-day events of its first and last days."""
    first_day = datetime.combine(start.date(), datetime.min.time(), timezone.utc)
    last_moment = (in_utc(end) - timedelta(seconds=1)).astimezone(end.tzinfo)
    last_day = datetime.combine(last_moment.date(), datetime.min.time(), timezone.utc)
    return (
        min(in_utc(start), first_day + timedelta(days=1, seconds=-1)),
        max(in_utc(end), last_day + timedelta(seconds=1)),
    )


def quoted_times(zone: ZoneInfo) -> str:
    """Has the original quoted in a reply show when it was sent in this zone."""
    return f'outlook.timezone="{graph_zone(zone, now_utc().year)}"'
