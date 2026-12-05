"""The words on the button of a next step that repeats.

A click on a next step's button does what the button says, so the server
writes a repeat's button from its cron rather than taking the model's words
for it: the model may have read a page nobody saw it read, and "Yes, just
this once" must never set up a daily routine. The cron is in the person's
time zone (``offer_next_step``), so the time reads as theirs. A cron these
words cannot name still says that it repeats.
"""

from backend.util.cron import spell_out_cron_day_of_week

MAX_BUTTON_CHARS = 40
_YES = "Yes, "
_UNNAMED = "repeat on a schedule"
# Unix cron's day numbers: 0 is Sunday.
_DAY_NAMES = (
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
)
_WEEKDAYS = frozenset(range(1, 6))
_WEEKEND = frozenset({0, 6})


def repeat_button(cron: str) -> str:
    """'Yes, ' and when *cron* repeats, in words that fit on the button."""
    when = _when(cron)
    if when is None or len(_YES + when) > MAX_BUTTON_CHARS:
        when = _UNNAMED
    return _YES + when


def _when(cron: str) -> str | None:
    """When *cron* fires, for the shapes a next step takes: hourly, daily,
    on days of the week, or on a day of each month, at one time. None for
    any other."""
    try:
        fields = spell_out_cron_day_of_week(cron).split()
    except ValueError:
        return None
    if len(fields) != 5:
        return None
    minute, hour, day, month, weekdays = fields
    every_day_of_week = weekdays in ("*", "?")
    if not _number(minute) or month != "*":
        return None
    if hour == "*":
        return "every hour" if day == "*" and every_day_of_week else None
    if not _number(hour):
        return None
    at = f"at {int(hour)}:{int(minute):02d}"
    if day == "*":
        days = "every day" if every_day_of_week else _days(weekdays)
        return f"{days} {at}"
    if _number(day) and every_day_of_week:
        return f"on day {int(day)} of each month {at}"
    return None


def _days(field: str) -> str:
    """The days of a day-of-week field spelled out as Unix day numbers,
    Monday first."""
    days = sorted({int(day) for day in field.split(",")}, key=lambda d: (d - 1) % 7)
    if len(days) == 7:
        return "every day"
    if set(days) == _WEEKDAYS:
        return "every weekday"
    if set(days) == _WEEKEND:
        return "on weekends"
    if len(days) <= 2:
        return "every " + " and ".join(_DAY_NAMES[day] for day in days)
    short = [_DAY_NAMES[day][:3] for day in days]
    return f"every {', '.join(short[:-1])} and {short[-1]}"


def _number(text: str) -> bool:
    return text.isascii() and text.isdigit()
