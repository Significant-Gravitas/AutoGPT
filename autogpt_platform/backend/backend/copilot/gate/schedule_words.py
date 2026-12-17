"""A schedule on a card in words: a cron as when it repeats ("every Monday at
8:00 AM"), a number of seconds as how long ("2 hours"), as the schema's
``format`` names them. A value these words cannot name is left off the card,
never shown raw."""

from typing import Any

from backend.copilot.tasks.cadence import cron_words

SCHEDULE_FORMATS = frozenset({"cron", "seconds"})
# The two largest units are said, the smaller one rounded, as the web card does.
_UNITS = (("day", 86_400), ("hour", 3_600), ("minute", 60), ("second", 1))


def schedule_words(schema_format: str | None, value: Any) -> str | None:
    """*value* in words for its schema format; None when it has none."""
    if schema_format == "seconds":
        is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
        return duration_words(value) if is_number and value >= 0 else None
    if schema_format != "cron":
        return None
    crons = value if isinstance(value, list) else [value]
    words = [cron_words(cron) if isinstance(cron, str) else None for cron in crons]
    if not words or any(word is None for word in words):
        return None
    return ", ".join(word for word in words if word)


def duration_words(seconds: float) -> str:
    """ "2 days 3 hours": the two largest units, the smaller one rounded."""
    big = next((i for i, (_, size) in enumerate(_UNITS) if seconds >= size), None)
    if big is None or big == len(_UNITS) - 1:
        return _count(round(seconds), "second")
    (name, size), (small_name, small_size) = _UNITS[big], _UNITS[big + 1]
    total = round(seconds / small_size)
    head = _count(total // (size // small_size), name)
    rest = total % (size // small_size)
    return f"{head} {_count(rest, small_name)}" if rest else head


def _count(n: int, unit: str) -> str:
    return f"{n} {unit}{'' if n == 1 else 's'}"
