"""What a scenario records, and the check against what dev's route answered.

Ids and times differ on every run, so a record names each by what it is
(``<you>``, ``<chat>``, ``<id 1>``, ``<time>``) and sorts every key; two runs
of a scenario then record the same text.
"""

import json
import re
from pathlib import Path
from typing import Any

from pytest_snapshot.plugin import Snapshot

# What dev's chat route answered, one file per scenario.
DEV_ANSWERS = Path(__file__).parent / "dev_answers"

# Headers that differ on every response and say nothing about the answer.
UNRECORDED_HEADERS = frozenset({"content-length", "date", "server"})

_ID = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
    r"|\b[0-9a-f]{32,64}\b"
)
_STREAM_ID = re.compile(r"\b\d{13}-\d+\b")
_TIME = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:?\d{2})?"
)
# "Resets in 19h 38m." counts down to the usage window's end.
_TIME_LEFT = re.compile(r"(?<=Resets in )[^.\"]+")
_TIME_FIELDS = frozenset(
    {
        "created_at",
        "enqueued_at",
        "request_arrival_at",
        "resetsAt",
        "started_at",
        "timestamp",
        "updated_at",
    }
)
# Sentry's trace ids differ on every request and say nothing about the chat.
_UNRECORDED_FIELDS = frozenset({"trace_headers"})


def assert_answered_as_dev_did(
    snapshot: Snapshot, scenario: str, observed: dict[str, Any]
) -> None:
    """``observed`` is what dev's route answered in ``scenario``, recorded in
    ``DEV_ANSWERS`` by running this sweep on dev with ``--snapshot-update``."""
    snapshot.snapshot_dir = DEV_ANSWERS
    snapshot.assert_match(
        json.dumps(observed, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        f"{scenario}.json",
    )


def recorded(value: Any, names: dict[str, str]) -> Any:
    """``value`` with each id in ``names`` replaced by its label, every other
    id, time and countdown named by what it is, and keys sorted."""
    unnamed: dict[str, str] = {}

    def text(value: str) -> str:
        for real, label in names.items():
            value = value.replace(real, label)
        value = _ID.sub(
            lambda m: unnamed.setdefault(m.group(), f"<id {len(unnamed) + 1}>"),
            value,
        )
        value = _TIME_LEFT.sub("<time left>", value)
        return _TIME.sub("<time>", _STREAM_ID.sub("<stream id>", value))

    def walk(value: Any, field: str | None = None) -> Any:
        if field in _UNRECORDED_FIELDS:
            return "<not recorded>"
        if field in _TIME_FIELDS and value is not None:
            return "<time>"
        if field == "duration_ms" and value is not None:
            return "<duration>"
        if isinstance(value, dict):
            return {key: walk(value[key], key) for key in sorted(value)}
        if isinstance(value, list):
            return [walk(item) for item in value]
        if isinstance(value, str):
            return text(value)
        return value

    return walk(value)
