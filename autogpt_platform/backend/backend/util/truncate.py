import sys
from collections.abc import Callable
from typing import Any

DICT_OMISSION_MARKER = "… (omitted {count} keys)"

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

    # If the limit is very small (<3) fall back to head‑only + sentinel to avoid
    # degenerate splits.
    if list_lim < 3:
        kept = [_truncate_value(v, str_lim, list_lim) for v in lst[:list_lim]]
        kept.append(f"… (omitted {len(lst) - list_lim} items)…")
        return kept

    head_len = list_lim // 2
    tail_len = list_lim - head_len

    head = [_truncate_value(v, str_lim, list_lim) for v in lst[:head_len]]
    tail = [_truncate_value(v, str_lim, list_lim) for v in lst[-tail_len:]]

    omitted = len(lst) - (head_len + tail_len)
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
    does not exceed size_limit characters. Uses binary search to find the
    largest str_limit and list_limit that fit. As a last resort, omit dict
    entries. If the remaining structure and omission markers still exceed
    the budget, return that minimum representation (keeping a dict intact
    when its marker would be at least as large).
    """

    if size_limit < 0:
        raise ValueError("size_limit must be non-negative")

    # Fast path: plain strings don't need the binary search machinery.
    if isinstance(value, str):
        return _truncate_string_middle(value, size_limit)

    def measure(val):
        try:
            return len(str(val))
        except Exception:
            return sys.getsizeof(val)

    # Reasonable bounds for string and list limits
    STR_MIN, STR_MAX = min(8, size_limit), size_limit
    LIST_MIN, LIST_MAX = 1, 2**12

    # The search below converges on the maximal limits whenever they fit, so try them
    # first; this still caps lists at LIST_MAX, which returning `value` would not.
    maximal = _truncate_value(value, STR_MAX, LIST_MAX)
    if measure(maximal) <= size_limit:
        return maximal

    # Binary search for the largest str_limit and list_limit that fit
    best = None

    # We'll search str_limit first, then list_limit, but can do both together
    # For practical purposes, do a grid search with binary search on str_limit for each list_limit
    # (since lists are usually the main source of bloat)
    # We'll do binary search on list_limit, and for each, binary search on str_limit

    # Outer binary search on list_limit
    l_lo, l_hi = LIST_MIN, LIST_MAX
    while l_lo <= l_hi:
        l_mid = (l_lo + l_hi) // 2

        # Inner binary search on str_limit
        s_lo, s_hi = STR_MIN, STR_MAX
        local_best = None
        while s_lo <= s_hi:
            s_mid = (s_lo + s_hi) // 2
            truncated = _truncate_value(value, s_mid, l_mid)
            size = measure(truncated)
            if size <= size_limit:
                local_best = truncated
                s_lo = s_mid + 1  # try to increase str_limit
            else:
                s_hi = s_mid - 1  # decrease str_limit

        if local_best is not None:
            best = local_best
            l_lo = l_mid + 1  # try to increase list_limit
        else:
            l_hi = l_mid - 1  # decrease list_limit

    # If nothing fits, fall back to the most aggressive truncation
    if best is None:
        best = _trim_dict_entries(
            _truncate_value(value, STR_MIN, LIST_MIN), size_limit, measure
        )

    return best
