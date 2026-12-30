"""truncate, which caps the size of what the platform publishes and shows:
execution events, AutoPilot tool output and run summaries.

Properties, for any limit and any JSON value or string:
- truncate leaves the value it's given unchanged;
- a value that already fits the limit, nested no deeper than the executor
  stores, comes back as it is;
- a string comes back no longer than the limit;
- from a limit of 8 characters up, the result fits the limit, or is no larger
  than truncate's smallest form of the value, its result at limit 8;
- from a limit of 64 characters up, a dict's result fits the limit: entries
  that don't fit are left out behind a marker.

Sizes are the length of the string form, as truncate measures them.

Input: bytes 0 and 1 give the limit (up to 4,095), the rest is JSON, or a
string when it isn't JSON.
"""

import json

from fuzz.harness import fuzz, target_imports, text

with target_imports(__name__, "backend.util.truncate"):
    from backend.util.truncate import truncate

# The largest limit an input picks.
MAX_LIMIT = 4095
# truncate cuts strings to no fewer than 8 characters, so from this limit up
# its smallest form of a value stays the same.
SMALLEST_LIMIT = 8
# Room for the marker that replaces a dict's entries.
DICT_MARKER_LIMIT = 64
# Copied from backend/executor/input_depth.py rather than imported, as in
# fuzz_json_util.py; corpus_test.py checks the two agree.
MAX_STORED_JSON_DEPTH = 127


def test_one_input(data: bytes) -> None:
    if len(data) < 2:
        return
    limit = int.from_bytes(data[:2], "big") % (MAX_LIMIT + 1)
    value: object = text(data[2:])
    try:
        value = json.loads(value)
    except (ValueError, RecursionError):
        pass
    before = json.dumps(value)

    result = truncate(value, limit)

    if json.dumps(value) != before:
        raise AssertionError(f"truncate changed its input from {before}")
    if _depth(value) <= MAX_STORED_JSON_DEPTH and _size(value) <= limit:
        if json.dumps(result) != before:
            raise AssertionError(f"{before} fits limit {limit}, but came back cut")
        return
    size = _size(result)
    if isinstance(value, str) and size > limit:
        raise AssertionError(f"A string came back {size} long for limit {limit}")
    if isinstance(value, dict) and limit >= DICT_MARKER_LIMIT and size > limit:
        raise AssertionError(f"A dict came back {size} long for limit {limit}")
    if limit >= SMALLEST_LIMIT and size > limit:
        smallest = _size(truncate(value, SMALLEST_LIMIT))
        if size > smallest:
            raise AssertionError(
                f"Came back {size} long for limit {limit}, though truncate's "
                f"smallest form is {smallest}"
            )


def _size(value: object) -> int:
    return len(str(value))


def _depth(value: object) -> int:
    """How many levels of lists and dicts ``value`` has, counted without
    recursion."""
    deepest = 0
    pending = [(value, 0)]
    while pending:
        current, depth = pending.pop()
        if isinstance(current, (list, dict)):
            deepest = max(deepest, depth + 1)
            children = current.values() if isinstance(current, dict) else current
            pending.extend((child, depth + 1) for child in children)
    return deepest


if __name__ == "__main__":
    fuzz(test_one_input)
