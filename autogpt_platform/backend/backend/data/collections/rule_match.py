"""Whether a row change is the event a rule waits for: the dispatcher asks it of
each change, and a rule's estimate of the changes the collection had lately."""

from typing import Any

from prisma.models import CollectionRowChange

from .model import IMPORTED


def event_matches(
    event: str, field: str | None, value: Any, change: CollectionRowChange
) -> bool:
    """*field* is the rule's field as the collection now names it. An import's
    change runs nothing."""
    if change.writer == IMPORTED:
        return False
    if event == "row_added":
        return change.kind == "created"
    if change.kind not in ("changed", "accepted") or field is None:
        return False
    changes = change.changes if isinstance(change.changes, dict) else {}
    changed = changes.get(field)
    if not isinstance(changed, dict):
        return False
    return event == "field_changed" or _now_has(changed, value)


def _now_has(changed: dict[str, Any], value: Any) -> bool:
    new, old = changed.get("new"), changed.get("old")
    if isinstance(new, list):
        was = old if isinstance(old, list) else []
        return any(_same(v, value) for v in new) and not any(
            _same(v, value) for v in was
        )
    return _same(new, value)


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().casefold() == b.strip().casefold()
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    return False
