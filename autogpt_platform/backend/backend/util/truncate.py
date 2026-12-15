import sys
from bisect import bisect_right
from collections.abc import Callable, Iterator
from itertools import accumulate, chain
from typing import Any

LIST_MAX = 2**12
# MAX_STORED_JSON_DEPTH in backend/executor/input_depth.py, which a test checks;
# importing it here would pull the executor's database models into util.
_MAX_DEPTH = 127
# A list's "… (omitted N items)…" item: 19 characters plus N's digits, quotes and ", ".
_LIST_MARKER_COST = 23

DICT_OMISSION_MARKER = "… (omitted {count} keys)"
DEPTH_MARKER = "… (nested too deeply)…"

# ---------------------------------------------------------------------------
#  String helpers
# ---------------------------------------------------------------------------


def _truncate_string_middle(value: str, limit: int) -> str:
    """Shorten *value* to *limit* chars by removing the **middle** portion."""

    if len(value) <= limit:
        return value

    if limit == 0:
        return ""

    omitted = len(value)
    marker = f"… (omitted {omitted} chars)…"
    while len(marker) <= limit:
        retained = limit - len(marker)
        if retained < 2:
            break
        actual_omitted = len(value) - retained
        if actual_omitted == omitted:
            head_len = (retained + 1) // 2
            tail_len = retained - head_len
            tail = value[-tail_len:] if tail_len else ""
            return f"{value[:head_len]}{marker}{tail}"
        omitted = actual_omitted
        marker = f"… (omitted {omitted} chars)…"

    retained = limit - 1
    head_len = (retained + 1) // 2
    tail_len = retained - head_len
    tail = value[-tail_len:] if tail_len else ""
    return f"{value[:head_len]}…{tail}"


# ---------------------------------------------------------------------------
#  List helpers
# ---------------------------------------------------------------------------


def _truncate_list_middle(lst: list[Any], str_lim: int, list_lim: int) -> list[Any]:
    """Return *lst* truncated to *list_lim* items, removing from the middle.

    Each retained element is itself recursively truncated via
    :func:`_truncate_value` so we don’t blow the budget with long strings nested
    inside.
    """

    if len(lst) <= list_lim:
        return [_truncate_value(v, str_lim, list_lim) for v in lst]

    # Head and tail both grow with the limit, so a larger limit keeps every item a
    # smaller one kept; `_price` relies on that.
    head_len = max(1, list_lim // 2)
    tail_len = list_lim - head_len

    head = [_truncate_value(v, str_lim, list_lim) for v in lst[:head_len]]
    tail = [_truncate_value(v, str_lim, list_lim) for v in lst[len(lst) - tail_len :]]

    omitted = len(lst) - list_lim
    sentinel = f"… (omitted {omitted} items)…"
    return head + [sentinel] + tail


# ---------------------------------------------------------------------------
#  Recursive truncation
# ---------------------------------------------------------------------------


def _truncate_value(value: Any, str_limit: int, list_limit: int) -> Any:
    """Recursively truncate *value* using the current per‑type limits."""

    if isinstance(value, str):
        return _truncate_string_middle(value, str_limit)

    if isinstance(value, list):
        return _truncate_list_middle(value, str_limit, list_limit)

    if isinstance(value, dict):
        return {k: _truncate_value(v, str_limit, list_limit) for k, v in value.items()}

    return value


def _trim_dict_entries(value: Any, limit: int, measure: Callable[[Any], int]) -> Any:
    """Compact nested dicts to their smallest form, then restore entries from
    the outside in with the remaining budget. Keep the longest fitting prefix
    of each dict so earlier fields take precedence over later, smaller ones.
    """
    if measure(value) <= limit:
        return value

    # Summaries stay alive in the result or in a parent's saved entries.
    omitted: dict[int, tuple[dict, Any]] = {}

    def omission(entries: dict, count: int, empty_value: Any) -> dict:
        key = base = DICT_OMISSION_MARKER.format(count=count)
        suffix = 1
        while key in entries:
            key = f"{base} #{suffix}"
            suffix += 1
        return {key: count if empty_value is None else empty_value}

    def compact(node: Any) -> Any:
        if isinstance(node, list):
            return [compact(child) for child in node]
        if not isinstance(node, dict) or not node:
            return node

        entries = {k: compact(v) for k, v in node.items()}
        empty_value = None
        for kind in (list, dict, str):
            if all(isinstance(v, kind) for v in entries.values()):
                empty_value = kind()
                break
        summary = omission(entries, len(entries), empty_value)
        if measure(entries) <= measure(summary):
            return entries
        omitted[id(summary)] = entries, empty_value
        return summary

    result = compact(value)
    remaining = limit - measure(result)

    def restore(node: Any) -> None:
        nonlocal remaining
        if remaining <= 0:
            return
        if isinstance(node, list):
            for child in node:
                restore(child)
        if not isinstance(node, dict):
            return

        if id(node) in omitted:
            entries, empty_value = omitted[id(node)]
            budget = remaining + measure(node)
            size = measure(entries)
            kept = entries.copy()
            if size > budget:
                # A singleton's braces cost as much as an entry separator.
                while kept:
                    key, child = kept.popitem()
                    size -= measure({key: child})
                    marker = omission(entries, len(entries) - len(kept), empty_value)
                    if size + measure(marker) <= budget:
                        kept.update(marker)
                        break
            node.clear()
            node.update(kept)
            remaining = budget - measure(node)
        for child in node.values():
            restore(child)

    restore(result)
    return result


def truncate(value: Any, size_limit: int) -> Any:
    """
    Truncate the given value (recursively) so that its string representation
    does not exceed size_limit characters, keeping as many list items as fit
    and then the longest strings that fit. As a last resort, omit dict
    entries. If the remaining structure and omission markers still exceed
    the budget, return that minimum representation (keeping a dict intact
    when its marker would be at least as large).
    Replace lists and dicts beyond 127 levels with a marker before size truncation.
    """

    if size_limit < 0:
        raise ValueError("size_limit must be non-negative")

    # Fast path: plain strings don't need the limits search.
    if isinstance(value, str):
        return _truncate_string_middle(value, size_limit)

    if _exceeds_depth_limit(value):
        value = _cut_depth(value, _MAX_DEPTH)

    def measure(val):
        try:
            return len(str(val))
        except Exception:
            return sys.getsizeof(val)

    # Most payloads fit with the maximal limits; this still caps lists at LIST_MAX,
    # which returning `value` would not.
    maximal = _truncate_value(value, size_limit, LIST_MAX)
    if measure(maximal) <= size_limit:
        return maximal

    if not isinstance(value, (list, dict)):
        return value

    return _truncate_to_fit(value, size_limit, measure)


def _exceeds_depth_limit(value: Any) -> bool:
    pending: list[Iterator[Any]] = [iter((value,))]
    while pending:
        for node in pending[-1]:
            if isinstance(node, (list, dict)):
                if len(pending) > _MAX_DEPTH:
                    return True
                if isinstance(node, dict):
                    pending.append(iter(node.values()))
                else:
                    head, tail = _kept_bounds(len(node))
                    pending.append(chain(node[:head], node[tail:]))
                break
        else:
            pending.pop()
    return False


def _cut_depth(value: Any, remaining: int) -> Any:
    if isinstance(value, (list, dict)) and remaining == 0:
        return DEPTH_MARKER
    if isinstance(value, list):
        # Truncation keeps no item between head and tail, so those stay as they
        # are, still counted by the omission marker.
        head, tail = _kept_bounds(len(value))
        return (
            [_cut_depth(child, remaining - 1) for child in value[:head]]
            + value[head:tail]
            + [_cut_depth(child, remaining - 1) for child in value[tail:]]
        )
    if isinstance(value, dict):
        return {key: _cut_depth(child, remaining - 1) for key, child in value.items()}
    return value


def _truncate_to_fit(
    value: list | dict, size_limit: int, measure: Callable[[Any], int]
) -> Any:
    """Keep as many list items as fit with strings cut to their minimum, then
    the longest strings that fit, as a search over both limits would, but
    with one walk of *value* and a few builds instead of one build per probe.
    """
    str_min = min(8, size_limit)
    added, strings = _price(value, str_min)
    sizes = list(accumulate(added))  # sizes[n]: size with lists cut to n items
    fitting = [n for n in range(1, LIST_MAX + 1) if sizes[n] <= size_limit]
    if not fitting:
        smallest = min(range(1, LIST_MAX + 1), key=lambda n: (sizes[n], -n))
        return _trim_dict_entries(
            _truncate_value(value, str_min, smallest), size_limit, measure
        )
    list_limit = fitting[-1]

    kept = sorted((m, r, cut) for at, m, r, cut in strings if at <= list_limit)
    lengths = [m for m, _, _ in kept]
    rest = sizes[list_limit] - sum(cut for _, _, cut in kept)
    whole = list(accumulate((r for _, r, _ in kept), initial=0))
    density = list(accumulate(((r - m - 2) / m for m, r, _ in kept), initial=0.0))

    def estimate(str_limit: int) -> float:
        i = bisect_right(lengths, str_limit)
        cut = len(kept) - i
        escapes = str_limit * (density[-1] - density[i])
        return rest + whole[i] + cut * (str_limit + 2) + escapes

    lo, hi = str_min, size_limit
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if estimate(mid) <= size_limit:
            lo = mid
        else:
            hi = mid - 1

    # The estimate spreads each string's escapes evenly, so measure: step along the
    # line through the last two sizes, between the longest fit and the shortest miss.
    best, fit, miss = None, str_min, lengths[-1] + 1 if lengths else str_min
    last, last_size, str_limit = str_min, sizes[list_limit], min(lo, miss - 1)
    for _ in range(3):
        if not fit < str_limit < miss:
            break
        result = _truncate_value(value, str_limit, list_limit)
        size = measure(result)
        if size <= size_limit:
            best, fit = result, str_limit
        else:
            miss = str_limit
        step = str_limit
        if size != last_size:
            step += (str_limit - last) * (size_limit - size) // (size - last_size)
        if size <= size_limit and step <= str_limit:
            break
        last, last_size = str_limit, size
        str_limit = step if fit < step < miss else (fit + miss) // 2
    return best if best is not None else _truncate_value(value, str_min, list_limit)


def _price(
    value: list | dict, str_min: int
) -> tuple[list[int], list[tuple[int, int, int, int]]]:
    """Return what *value*'s size grows by at each list limit with strings cut to
    *str_min*, and each string that can be cut as (the list limit that keeps it,
    length, repr size, cut repr size).
    """
    added = [0] * (LIST_MAX + 1)
    strings: list[tuple[int, int, int, int]] = []

    def leaf(node: Any, kept_from: int) -> int:
        if not isinstance(node, str):
            return _repr_len(node)
        size = len(repr(node))
        if len(node) <= str_min:
            return size
        cut = len(repr(_truncate_string_middle(node, str_min)))
        strings.append((kept_from, len(node), size, cut))
        return cut

    def walk(node: list | dict, kept_from: int) -> None:
        if isinstance(node, dict):
            size = 2 + 2 * max(len(node) - 1, 0)  # braces and ", " separators
            for key, child in node.items():
                size += _repr_len(key) + 2
                if isinstance(child, (list, dict)):
                    walk(child, kept_from)
                else:
                    size += leaf(child, kept_from)
            added[kept_from] += size
            return

        n = len(node)
        added[kept_from] += 2
        # The marker shows while the limit is under n, and narrows by a character
        # each time the count of omitted items loses a digit.
        at = kept_from
        while at < min(n, LIST_MAX + 1):
            digits = len(str(n - at))
            added[at] += _LIST_MARKER_COST + digits
            narrower = n - 10 ** (digits - 1) + 1  # with one digit fewer, or none at n
            if narrower <= LIST_MAX:
                added[narrower] -= _LIST_MARKER_COST + digits
            at = narrower
        for i in _indices_ever_kept(n):
            # Kept once its head or tail slot exists, or the whole list fits.
            from_head = 1 if i == 0 else 2 * i + 2
            from_tail = max(2, 2 * (n - 1 - i) + 1)
            at = max(kept_from, min(n, from_head, from_tail))
            child = node[i]
            if isinstance(child, (list, dict)):
                added[at] += 2 if i else 0
                walk(child, at)
            else:
                added[at] += (2 if i else 0) + leaf(child, at)

    walk(value, 1)
    return added, strings


def _indices_ever_kept(n: int) -> range | list[int]:
    head, tail = _kept_bounds(n)
    if head == tail:
        return range(n)
    return [*range(head), *range(tail, n)]


def _kept_bounds(n: int) -> tuple[int, int]:
    """Where the items a list of *n* never keeps start and end: at any list
    limit, truncation keeps items only from before the first and from the
    second on."""
    if n <= LIST_MAX:
        return n, n
    half = LIST_MAX // 2
    return half, n - (LIST_MAX - half)


def _repr_len(value: Any) -> int:
    try:
        return len(repr(value))
    except Exception:
        return sys.getsizeof(value)
